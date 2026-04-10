import sys
import os
import math
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from blackjack_algorithm.card import Card
from blackjack_algorithm.game import BlackjackGame, GameState, GameResult
from blackjack_algorithm.detector import CardDetector
from blackjack_algorithm.strategy import Action, CountingAdvisor


FONT  = cv2.FONT_HERSHEY_SIMPLEX
FONTB = cv2.FONT_HERSHEY_DUPLEX

BLACK  = (0,   0,   0)
WHITE  = (255, 255, 255)
GREEN  = (40,  210, 40)
RED    = (40,  40,  220)
ORANGE = (0,   150, 255)
YELLOW = (0,   220, 220)
GREY   = (160, 160, 160)
DARK   = (18,  18,  18)

ACTION_BG: dict[Action, tuple[int, int, int]] = {
    Action.HIT:   (20,  130, 20),
    Action.STAND: (10,  90,  180),
}
ACTION_FG: dict[Action, tuple[int, int, int]] = {
    Action.HIT:   (120, 255, 120),
    Action.STAND: (120, 180, 255),
}


def _instruction(game: BlackjackGame, pending: "Card | None",
                 hit_intent: bool = False, seconds_left: "int | None" = None) -> str:
    state = game.state
    nd  = len(game.dealer_hand)
    np_ = len(game.player_hand)

    if state == GameState.IDLE:
        return "Press  SPACE  to start a new game"

    if state == GameState.DEALING:
        if nd == 0:
            if pending:
                return "X = reject" + (f"   ({seconds_left}s)" if seconds_left else "")
            return "Show the DEALER face-up card to the camera"
        if np_ < 2:
            needed = 2 - np_
            if pending:
                return "X = reject" + (f"   ({seconds_left}s)" if seconds_left else "")
            return f"Show your card{'s' if needed > 1 else ''}  ({needed} more needed)"

    if state == GameState.PLAYER_TURN:
        if pending and hit_intent:
            return "X = wrong card" + (f"   ({seconds_left}s)" if seconds_left else "")
        if hit_intent:
            return "Show your next card to the camera"
        return "S = stand   |   SPACE = hit"

    if state == GameState.DEALER_TURN:
        dval = game.dealer_hand.value
        if pending:
            return "X = reject" + (f"   ({seconds_left}s)" if seconds_left else "")
        if dval < 17:
            return f"Dealer has {dval} — must draw  |  Show card to camera"
        return f"Dealer has {dval} — standing..."

    if state == GameState.GAME_OVER:
        return "Press  SPACE  for a new hand"

    return ""


def _alpha_rect(
    img: np.ndarray,
    x: int, y: int, w: int, h: int,
    color: tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _text(
    img: np.ndarray,
    text: str,
    x: int, y: int,
    scale: float = 0.7,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
    font=None,
) -> None:
    f = font or FONT
    cv2.putText(img, text, (x + 1, y + 1), f, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), f, scale, color, thickness, cv2.LINE_AA)


def _centered_text(
    img: np.ndarray,
    text: str,
    cy: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 2,
    font=None,
) -> None:
    f = font or FONTB
    tw = cv2.getTextSize(text, f, scale, thickness)[0][0]
    x  = (img.shape[1] - tw) // 2
    cv2.putText(img, text, (x + 2, cy + 2), f, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, cy), f, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    game: BlackjackGame,
    pending: "Card | None",
    counting_rec: "Action | None" = None,
    hit_intent: bool = False,
    seconds_left: "int | None" = None,
    session_stats: "dict | None" = None,
) -> None:
    h, w = frame.shape[:2]
    rec  = game.recommendation()

    panel_h = 160
    _alpha_rect(frame, 0, 0, w, panel_h, (0, 0, 0), 0.75)
    cv2.line(frame, (0, panel_h), (w, panel_h), (80, 80, 80), 1)

    dealer_cards = "  ".join(str(c) for c in game.dealer_hand.cards) or "--"
    player_cards = "  ".join(str(c) for c in game.player_hand.cards) or "--"
    dval = game.dealer_hand.value if game.dealer_hand.cards else 0
    pval = game.player_hand.value if game.player_hand.cards else 0
    soft = " (soft)" if game.player_hand.is_soft else ""

    cv2.line(frame, (0, 84), (w // 2, 84), (55, 55, 55), 1)

    _text(frame, "DEALER", 16, 28, 0.6, (180, 180, 180), thickness=1)
    _text(frame, f"{dealer_cards}   {dval}", 16, 68, 1.0, WHITE, thickness=2)

    _text(frame, "YOU", 16, 106, 0.6, (180, 180, 180), thickness=1)
    _text(frame, f"{player_cards}   {pval}{soft}", 16, 148, 1.0, WHITE, thickness=2)

    shoe_txt = f"{game.shoe.cards_remaining} cards left   {game.shoe.penetration:.0%} dealt"
    stw = cv2.getTextSize(shoe_txt, FONT, 0.65, 2)[0][0]
    _text(frame, shoe_txt, w - stw - 16, 28, 0.65, WHITE, thickness=1)

    if session_stats:
        segments = [
            ("W", session_stats["won"],  (60, 230, 60)),
            ("L", session_stats["lost"], (60, 60, 230)),
            ("P", session_stats["push"], (0,  170, 255)),
        ]
        sx = w - 16
        sy = 80
        for label, val, col in reversed(segments):
            seg = f"{label} {val}"
            sw = cv2.getTextSize(seg, FONT, 0.7, 2)[0][0]
            sx -= sw
            _text(frame, seg, sx, sy, 0.7, col, thickness=2)
            sx -= 20

    rc = game.shoe.running_count
    tc = game.shoe.true_count
    rc_sign   = "+" if rc >= 0 else ""
    tc_sign   = "+" if tc >= 0 else ""
    count_col = (60, 220, 60) if tc > 1 else (60, 60, 220) if tc < -1 else WHITE
    count_txt = f"RC {rc_sign}{rc}   TC {tc_sign}{tc:.1f}"
    ctw = cv2.getTextSize(count_txt, FONT, 0.7, 2)[0][0]
    _text(frame, count_txt, w - ctw - 16, 130, 0.7, count_col, thickness=2)

    if game.state == GameState.PLAYER_TURN:
        box_h = 84
        box_w = (w - 30) // 2
        by    = panel_h + 10

        def _draw_advisor_box(bx, title, label, bg, fg, border):
            cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), bg, -1)
            cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), border, 2)
            _text(frame, title, bx + 8, by + 18, 0.45, fg, 1)
            cv2.line(frame, (bx + 4, by + 26), (bx + box_w - 4, by + 26), border, 1)
            lsz = cv2.getTextSize(label, FONTB, 1.3, 3)[0]
            lx  = bx + (box_w - lsz[0]) // 2
            ly  = by + 26 + (box_h - 26 + lsz[1]) // 2
            cv2.putText(frame, label, (lx + 1, ly + 1), FONTB, 1.3, BLACK, 5, cv2.LINE_AA)
            cv2.putText(frame, label, (lx,     ly),      FONTB, 1.3, fg,    2, cv2.LINE_AA)

        strat_label = rec.value.upper() if rec else "--"
        strat_bg    = ACTION_BG.get(rec, DARK)
        strat_fg    = ACTION_FG.get(rec, WHITE)
        _draw_advisor_box(10, "BASIC STRATEGY", strat_label, strat_bg, strat_fg, strat_fg)

        count_label  = counting_rec.value.upper() if counting_rec else "--"
        count_bg     = ACTION_BG.get(counting_rec, DARK) if counting_rec else DARK
        count_fg     = ACTION_FG.get(counting_rec, WHITE) if counting_rec else GREY
        count_border = count_fg if counting_rec else (90, 90, 90)
        _draw_advisor_box(10 + box_w + 10, "COUNTING (Hi-Lo)", count_label,
                          count_bg, count_fg, count_border)

    if game.state == GameState.GAME_OVER and game.result is not None:
        result_fg = {
            GameResult.PLAYER_BLACKJACK: YELLOW,
            GameResult.PLAYER_WINS:      (80, 255, 80),
            GameResult.DEALER_BUST:      (80, 255, 80),
            GameResult.PUSH:             ORANGE,
            GameResult.PLAYER_BUST:      (80,  80, 255),
            GameResult.DEALER_WINS:      (80,  80, 255),
        }
        result_bg = {
            GameResult.PLAYER_BLACKJACK: (100, 80,  0),
            GameResult.PLAYER_WINS:      (0,   80,  0),
            GameResult.DEALER_BUST:      (0,   80,  0),
            GameResult.PUSH:             (0,   70,  130),
            GameResult.PLAYER_BUST:      (80,  0,   0),
            GameResult.DEALER_WINS:      (80,  0,   0),
        }
        fg  = result_fg.get(game.result, WHITE)
        bg  = result_bg.get(game.result, DARK)
        txt = game.result.value
        tw, th = cv2.getTextSize(txt, FONTB, 1.5, 3)[0]
        bx  = (w - tw - 60) // 2
        by  = h // 2 - 55
        cv2.rectangle(frame, (bx, by), (bx + tw + 60, by + th + 36), bg, -1)
        cv2.rectangle(frame, (bx, by), (bx + tw + 60, by + th + 36), fg, 3)
        cv2.putText(frame, txt, (bx + 32, by + th + 16), FONTB, 1.5, BLACK, 6, cv2.LINE_AA)
        cv2.putText(frame, txt, (bx + 30, by + th + 14), FONTB, 1.5, fg,    3, cv2.LINE_AA)

    if pending is not None:
        if seconds_left is not None:
            ptxt = f"  {pending}   {seconds_left}s   X = reject  "
        else:
            ptxt = f"  Detected:  {pending}  "
        ptw, pth = cv2.getTextSize(ptxt, FONTB, 0.9, 2)[0]
        px = (w - ptw) // 2
        py = h - 110
        bg_col = (0, 80, 80) if seconds_left is not None else (0, 130, 130)
        cv2.rectangle(frame, (px - 10, py - pth - 10), (px + ptw + 10, py + 10), bg_col, -1)
        cv2.rectangle(frame, (px - 10, py - pth - 10), (px + ptw + 10, py + 10), YELLOW, 2)
        cv2.putText(frame, ptxt, (px, py), FONTB, 0.9, YELLOW, 2, cv2.LINE_AA)

    instr = _instruction(game, pending, hit_intent, seconds_left)
    bar_h = 54
    _alpha_rect(frame, 0, h - bar_h, w, bar_h, DARK, 0.88)
    cv2.line(frame, (0, h - bar_h), (w, h - bar_h), (60, 60, 60), 1)

    itw = cv2.getTextSize(instr, FONTB, 0.75, 2)[0][0]
    ix  = (w - itw) // 2
    iy  = h - bar_h + 36
    cv2.putText(frame, instr, (ix + 1, iy + 1), FONTB, 0.75, BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, instr, (ix, iy),          FONTB, 0.75, WHITE, 2, cv2.LINE_AA)


def main() -> None:
    model_path       = os.path.join(os.path.dirname(__file__), "..", "best.pt")
    detector         = CardDetector(model_path=model_path)
    game             = BlackjackGame(num_decks=8)
    counting_advisor = CountingAdvisor()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    hit_intent     = False
    pending_since  = None
    session_stats  = {"won": 0, "lost": 0, "push": 0}
    result_counted = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from webcam.")
            break

        if game.state != GameState.PLAYER_TURN:
            hit_intent = False

        if game.state == GameState.GAME_OVER and game.result is not None and not result_counted:
            result_counted = True
            if game.result in (GameResult.PLAYER_BLACKJACK, GameResult.PLAYER_WINS, GameResult.DEALER_BUST):
                session_stats["won"] += 1
            elif game.result in (GameResult.PLAYER_BUST, GameResult.DEALER_WINS):
                session_stats["lost"] += 1
            else:
                session_stats["push"] += 1

        if game.state in (GameState.IDLE, GameState.GAME_OVER):
            detecting = False
        elif game.state == GameState.PLAYER_TURN:
            detecting = hit_intent
        else:
            detecting = True
        annotated = detector.process_frame(frame, detect=detecting)

        AUTO_ACCEPT_DELAY = 5.0
        seconds_left = None
        if detecting and detector.pending_card is not None:
            if pending_since is None:
                pending_since = time.time()
            elapsed      = time.time() - pending_since
            seconds_left = max(1, math.ceil(AUTO_ACCEPT_DELAY - elapsed))
            if elapsed >= AUTO_ACCEPT_DELAY:
                card = detector.confirm_pending()
                if card is not None:
                    pending_since = None
                    seconds_left  = None
                    _state = game.state
                    _nd    = len(game.dealer_hand)
                    if _state == GameState.DEALING and _nd == 0:
                        game.add_dealer_card(card)
                    elif _state in (GameState.DEALING, GameState.PLAYER_TURN):
                        hit_intent = False
                        game.add_player_card(card)
                    elif _state == GameState.DEALER_TURN:
                        game.add_dealer_card(card)
                        if game.state == GameState.DEALER_TURN and game.dealer_hand.value >= 17:
                            game.resolve()
        else:
            pending_since = None

        count_rec = None
        if (game.state == GameState.PLAYER_TURN
                and game.dealer_upcard is not None
                and len(game.player_hand) >= 2):
            count_rec = counting_advisor.recommend(
                game.player_hand, game.dealer_upcard, game.shoe
            )

        draw_overlay(annotated, game, detector.pending_card,
                     counting_rec=count_rec,
                     hit_intent=hit_intent, seconds_left=seconds_left,
                     session_stats=session_stats)
        cv2.imshow("Blackjack", annotated)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord(' '):
            if game.state in (GameState.IDLE, GameState.GAME_OVER):
                game.new_game()
                detector.reset_hand()
                hit_intent     = False
                pending_since  = None
                result_counted = False
                continue

            card = detector.confirm_pending()
            if card is not None:
                hit_intent    = False
                pending_since = None
                state = game.state
                nd    = len(game.dealer_hand)
                if state == GameState.DEALING and nd == 0:
                    game.add_dealer_card(card)
                elif state in (GameState.DEALING, GameState.PLAYER_TURN):
                    game.add_player_card(card)
                elif state == GameState.DEALER_TURN:
                    game.add_dealer_card(card)
                    if game.state == GameState.DEALER_TURN and game.dealer_hand.value >= 17:
                        game.resolve()
            else:
                if game.state == GameState.PLAYER_TURN:
                    hit_intent = True

        elif key == ord('s'):
            hit_intent    = False
            pending_since = None
            game.player_stand()

        elif key == 13:
            game.resolve()

        elif key == ord('x'):
            detector.dismiss_pending()
            pending_since = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
