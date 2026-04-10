# Blackjack AI

Real-time blackjack assistant that uses a webcam and a YOLO card-detection model to read playing cards, track the game state, and display strategy advice based on basic strategy and Hi-Lo card counting.

## Features

- Automatic card detection via webcam (YOLOv8)
- 5-second auto-accept window with countdown — cards are confirmed hands-free, or rejected with `X`
- Basic strategy advisor (8-deck, dealer stands on soft 17)
- Hi-Lo card counting with Illustrious 18 index plays shown in a second advice box
- Dealer drawing rules enforced automatically (hits below 17, resolves at 17+)
- Session win/loss/push tracker
- Running count and true count displayed live

## Requirements

- Python 3.10+
- Webcam

Install dependencies:

```bash
pip install ultralytics opencv-python numpy
```

## Running

```bash
python blackjack.py
```

The `best.pt` model file must be in the project root.

## Controls

| Key | Action |
|-----|--------|
| `Space` | Start game / confirm detected card / new hand |
| `S` | Stand |
| `X` | Reject detected card |
| `Q` | Quit |

## How it works

### Card detection

Each webcam frame is run through a YOLOv8 model trained on playing cards. Detections are accumulated in a rolling buffer and a card is only accepted as stable when its rank appears in at least 60% of the last 5 frames or 33% of the last 15 frames. This filters out flickering without requiring the card to be held perfectly still.

Once a card stabilises it is shown on screen with a 5-second countdown. It is auto-confirmed when the timer runs out, or can be rejected immediately with `X`.

### Strategy

Two advice boxes are shown during the player's turn:

**Basic Strategy** — stateless lookup table covering all hard totals, soft totals, and pairs for an 8-deck game with standard Las Vegas rules.

**Counting (Hi-Lo)** — same table but overridden by the Illustrious 18 index plays when the true count justifies it. For example, standing on hard 16 vs a dealer 10 becomes correct when the true count is 0 or higher, rather than the default hit/surrender.

### Card counting

The shoe tracks every seen card and computes:

- **Running count (RC)** — sum of Hi-Lo values for all dealt cards (+1 for 2–6, 0 for 7–9, −1 for 10–A)
- **True count (TC)** — running count divided by decks remaining

A positive TC means the remaining shoe is rich in high cards, which favours the player. The counting advice box turns green when TC > +1 and red when TC < −1.

## Project structure

```
blackjack.py                  entry point
best.pt                       trained YOLO weights
blackjack_algorithm/
    card.py                   Card dataclass
    hand.py                   Hand with soft/bust/blackjack logic
    shoe.py                   Shoe tracking dealt cards and Hi-Lo count
    game.py                   Game state machine
    strategy.py               StrategyAdvisor + CountingAdvisor
    detector.py               CardDetector wrapping the YOLO model
    main.py                   OpenCV main loop and overlay rendering
```
