from enum import Enum
from typing import Optional

from .card import Card
from .hand import Hand
from .shoe import Shoe
from .strategy import Action, StrategyAdvisor


class GameState(Enum):
    IDLE        = "idle"
    DEALING     = "dealing"
    PLAYER_TURN = "player_turn"
    DEALER_TURN = "dealer_turn"
    GAME_OVER   = "game_over"


class GameResult(Enum):
    PLAYER_BLACKJACK = "Blackjack!  Player wins!"
    PLAYER_WINS      = "Player wins!"
    DEALER_WINS      = "Dealer wins"
    PUSH             = "Push  (tie)"
    PLAYER_BUST      = "Player busts!"
    DEALER_BUST      = "Dealer busts — player wins!"


class BlackjackGame:
    def __init__(self, num_decks: int = 8, advisor: Optional[StrategyAdvisor] = None):
        self.shoe         = Shoe(num_decks)
        self.advisor      = advisor or StrategyAdvisor()
        self.player_hand  = Hand()
        self.dealer_hand  = Hand()
        self.state        = GameState.IDLE
        self.result: Optional[GameResult] = None
        self._dealer_upcard: Optional[Card] = None

    def new_game(self) -> None:
        self.player_hand.clear()
        self.dealer_hand.clear()
        self.state  = GameState.DEALING
        self.result = None
        self._dealer_upcard = None

    def reset_shoe(self) -> None:
        self.shoe.reset()

    def add_dealer_card(self, card: Card) -> bool:
        if self.state not in (GameState.DEALING, GameState.DEALER_TURN):
            return False
        self.dealer_hand.add_card(card)
        self.shoe.record(card.label)
        if self._dealer_upcard is None:
            self._dealer_upcard = card
        self._check_dealing_complete()
        return True

    def add_player_card(self, card: Card) -> bool:
        if self.state not in (GameState.DEALING, GameState.PLAYER_TURN):
            return False
        self.player_hand.add_card(card)
        self.shoe.record(card.label)
        self._check_dealing_complete()
        if self.state == GameState.PLAYER_TURN:
            self._check_player_bust()
        return True

    def player_stand(self) -> bool:
        if self.state != GameState.PLAYER_TURN:
            return False
        self.state = GameState.DEALER_TURN
        return True

    def resolve(self) -> Optional[GameResult]:
        if self.state != GameState.DEALER_TURN:
            return None
        p = self.player_hand.value
        d = self.dealer_hand.value
        if self.dealer_hand.is_bust:
            self.result = GameResult.DEALER_BUST
        elif p > d:
            self.result = GameResult.PLAYER_WINS
        elif d > p:
            self.result = GameResult.DEALER_WINS
        else:
            self.result = GameResult.PUSH
        self.state = GameState.GAME_OVER
        return self.result

    def recommendation(self) -> Optional[Action]:
        if (self.state == GameState.PLAYER_TURN
                and self._dealer_upcard is not None
                and len(self.player_hand) >= 2):
            return self.advisor.recommend(self.player_hand, self._dealer_upcard, self.shoe)
        return None

    @property
    def dealer_upcard(self) -> Optional[Card]:
        return self._dealer_upcard

    def _check_dealing_complete(self) -> None:
        if (self.state == GameState.DEALING
                and len(self.player_hand) >= 2
                and len(self.dealer_hand) >= 1):
            self.state = GameState.PLAYER_TURN
            if self.player_hand.is_blackjack:
                self.result = GameResult.PLAYER_BLACKJACK
                self.state  = GameState.GAME_OVER

    def _check_player_bust(self) -> None:
        if self.player_hand.is_bust:
            self.result = GameResult.PLAYER_BUST
            self.state  = GameState.GAME_OVER
