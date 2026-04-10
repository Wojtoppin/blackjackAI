from enum import Enum
from typing import Optional

from .card import Card
from .hand import Hand


class Action(Enum):
    HIT = "Hit"
    STAND = "Stand"
    DOUBLE_DOWN = "Double Down"
    SPLIT = "Split"
    SURRENDER = "Surrender"


# Basic strategy tables — 8-deck, dealer stands on soft 17, DAS allowed
# Dealer upcard: 2–9 face value, 10 for {10,J,Q,K}, 11 for Ace

_D = Action.DOUBLE_DOWN
_H = Action.HIT
_S = Action.STAND
_P = Action.SPLIT
_R = Action.SURRENDER

_ALL_DEALER = list(range(2, 12))


def _row(default: Action, overrides: dict[int, Action]) -> dict[int, Action]:
    return {d: overrides.get(d, default) for d in _ALL_DEALER}


HARD_STRATEGY: dict[int, dict[int, Action]] = {
    **{t: _row(_H, {}) for t in range(4, 9)},
    9:  _row(_H,  {3: _D, 4: _D, 5: _D, 6: _D}),
    10: _row(_D,  {10: _H, 11: _H}),
    11: _row(_D,  {}),
    12: _row(_H,  {4: _S, 5: _S, 6: _S}),
    13: _row(_S,  {7: _H, 8: _H, 9: _H, 10: _H, 11: _H}),
    14: _row(_S,  {7: _H, 8: _H, 9: _H, 10: _H, 11: _H}),
    15: _row(_S,  {7: _H, 8: _H, 9: _H, 10: _R, 11: _R}),
    16: _row(_S,  {7: _H, 8: _H, 9: _R, 10: _R, 11: _R}),
    **{t: _row(_S, {}) for t in range(17, 22)},
}

SOFT_STRATEGY: dict[int, dict[int, Action]] = {
    13: _row(_H,  {5: _D, 6: _D}),
    14: _row(_H,  {5: _D, 6: _D}),
    15: _row(_H,  {4: _D, 5: _D, 6: _D}),
    16: _row(_H,  {4: _D, 5: _D, 6: _D}),
    17: _row(_H,  {3: _D, 4: _D, 5: _D, 6: _D}),
    18: _row(_S,  {3: _D, 4: _D, 5: _D, 6: _D, 9: _H, 10: _H, 11: _H}),
    **{t: _row(_S, {}) for t in range(19, 22)},
}

PAIR_STRATEGY: dict[str, dict[int, Action]] = {
    'A':  _row(_P,  {}),
    '2':  _row(_P,  {8: _H, 9: _H, 10: _H, 11: _H}),
    '3':  _row(_P,  {8: _H, 9: _H, 10: _H, 11: _H}),
    '4':  _row(_H,  {5: _P, 6: _P}),
    '5':  _row(_D,  {10: _H, 11: _H}),
    '6':  _row(_P,  {7: _H, 8: _H, 9: _H, 10: _H, 11: _H}),
    '7':  _row(_P,  {8: _H, 9: _H, 10: _H, 11: _H}),
    '8':  _row(_P,  {}),
    '9':  _row(_P,  {7: _S, 10: _S, 11: _S}),
    '10': _row(_S,  {}),
    'J':  _row(_S,  {}),
    'Q':  _row(_S,  {}),
    'K':  _row(_S,  {}),
}


class StrategyAdvisor:
    """Stateless basic-strategy advisor (8-deck, dealer stands on soft 17)."""

    def recommend(self, player_hand: Hand, dealer_upcard: Card, shoe=None) -> Action:
        action = self._basic_strategy(player_hand, dealer_upcard)
        if action in (Action.DOUBLE_DOWN, Action.SPLIT, Action.SURRENDER):
            return Action.HIT
        return action

    def _basic_strategy(self, player_hand: Hand, dealer_upcard: Card) -> Action:
        dealer_val = min(dealer_upcard.value, 11)

        if player_hand.is_pair:
            rank  = player_hand.cards[0].rank
            table = PAIR_STRATEGY.get(rank)
            if table:
                return table.get(dealer_val, _H)

        if player_hand.is_soft:
            total = player_hand.value
            table = SOFT_STRATEGY.get(total)
            if table:
                return table.get(dealer_val, _S)

        total = player_hand.value
        if total >= 21:
            return _S
        table = HARD_STRATEGY.get(total)
        if table:
            action = table.get(dealer_val, _H)
            if action == Action.SURRENDER and len(player_hand) > 2:
                return _H
            return action

        return _H

    def action_color(self, action: Optional[Action]) -> tuple[int, int, int]:
        colors = {
            Action.HIT:         (0,   200, 50),
            Action.STAND:       (0,   100, 255),
            Action.DOUBLE_DOWN: (255, 200, 0),
            Action.SPLIT:       (255, 0,   200),
            Action.SURRENDER:   (0,   0,   200),
        }
        return colors.get(action, (200, 200, 200))


class CountingAdvisor(StrategyAdvisor):
    """
    Hi-Lo card counting with Illustrious 18 index plays.
    Positive true count = shoe rich in high cards = player advantage.
    """

    def recommend(self, player_hand: Hand, dealer_upcard: Card, shoe=None) -> Action:
        tc     = shoe.true_count if shoe is not None else 0.0
        action = self._count_adjusted(player_hand, dealer_upcard, tc)
        if action in (Action.DOUBLE_DOWN, Action.SPLIT, Action.SURRENDER):
            return Action.HIT
        return action

    def _count_adjusted(self, player_hand: Hand, dealer_upcard: Card, tc: float) -> Action:
        dealer_val = min(dealer_upcard.value, 11)
        total      = player_hand.value

        if not player_hand.is_soft and not player_hand.is_pair:
            if total == 16:
                if dealer_val == 10 and tc >= 0:  return _S
                if dealer_val ==  9 and tc >= 5:  return _S
            elif total == 15:
                if dealer_val == 10 and tc >= 4:  return _S
            elif total == 13:
                if dealer_val ==  2 and tc >= -1: return _S
                if dealer_val ==  3 and tc >= -2: return _S
            elif total == 12:
                if dealer_val ==  2 and tc >= 3:  return _S
                if dealer_val ==  3 and tc >= 2:  return _S
                if dealer_val ==  4 and tc >= 0:  return _S
                if dealer_val ==  5 and tc >= -2: return _S
                if dealer_val ==  6 and tc >= -1: return _S
            elif total == 11:
                if dealer_val == 11 and tc >= 1:  return _D
            elif total == 10:
                if dealer_val == 10 and tc >= 4:  return _D
                if dealer_val == 11 and tc >= 4:  return _D
            elif total == 9:
                if dealer_val ==  2 and tc >= 1:  return _D
                if dealer_val ==  7 and tc >= 3:  return _D

        if player_hand.is_soft:
            if total == 19 and dealer_val == 6 and tc >= 1: return _D
            if total == 18 and dealer_val == 2 and tc >= 1: return _D

        return self._basic_strategy(player_hand, dealer_upcard)
