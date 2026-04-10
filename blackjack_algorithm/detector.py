import numpy as np
from collections import Counter
from typing import Optional

from ultralytics import YOLO

from .card import Card

# A rank is stable when it appears in >= 60% of the last 5 frames
# OR >= 33% of the last 15 frames (tolerates brief occlusion).
SHORT_WINDOW     = 5
SHORT_THRESHOLD  = 3
LONG_WINDOW      = 15
LONG_THRESHOLD   = 5
CONFIDENCE_THRESHOLD = 0.45


def _rank_from_label(label: str) -> str:
    return label[:2] if label.startswith('10') else label[0]


def _suit_from_label(label: str) -> str:
    return label[2] if label.startswith('10') else label[1]


class CardDetector:
    def __init__(self, model_path: str = "best.pt"):
        self.model = YOLO(model_path)
        self._buffer: list[list[tuple[str, str]]] = []
        self._confirmed: dict[str, int] = {}
        self._pending: Optional[Card] = None
        self._cooldown: int = 0

    @property
    def pending_card(self) -> Optional[Card]:
        return self._pending

    def process_frame(self, frame: np.ndarray, detect: bool = True) -> np.ndarray:
        results   = self.model(frame, verbose=False)
        annotated: np.ndarray = results[0].plot()

        if not detect:
            self._buffer.clear()
            return annotated

        detected: list[tuple[str, str]] = []
        boxes = results[0].boxes
        if boxes is not None:
            for box in boxes:
                if float(box.conf[0]) >= CONFIDENCE_THRESHOLD:
                    label = self.model.names[int(box.cls[0])]
                    detected.append((_rank_from_label(label), _suit_from_label(label)))

        if self._cooldown > 0:
            self._cooldown -= 1
        else:
            self._buffer.append(detected)
            if len(self._buffer) > LONG_WINDOW:
                self._buffer.pop(0)

            if self._pending is None and len(self._buffer) >= SHORT_WINDOW:
                candidate = self._stable_candidate()
                if candidate is not None:
                    self._pending = candidate

        return annotated

    def confirm_pending(self) -> Optional[Card]:
        card = self._pending
        if card is not None:
            self._confirmed[card.rank] = self._confirmed.get(card.rank, 0) + 1
            self._pending  = None
            self._cooldown = SHORT_WINDOW
            self._buffer.clear()
        return card

    def dismiss_pending(self) -> None:
        self._pending = None
        self._buffer.clear()

    def reset_hand(self) -> None:
        self._buffer.clear()
        self._confirmed.clear()
        self._pending  = None
        self._cooldown = 0

    def _stable_candidate(self) -> Optional[Card]:
        def _count(frames) -> tuple[Counter, dict]:
            fc: Counter[str] = Counter()
            sv: dict[str, Counter[str]] = {}
            for frame in frames:
                seen: set[str] = set()
                for rank, suit in frame:
                    if rank not in seen:
                        fc[rank] += 1
                        seen.add(rank)
                    sv.setdefault(rank, Counter())[suit] += 1
            return fc, sv

        short_frames = self._buffer[-SHORT_WINDOW:]
        short_count, _         = _count(short_frames)
        long_count,  suit_votes = _count(self._buffer)

        all_ranks = set(short_count) | set(long_count)
        for rank in sorted(all_ranks,
                           key=lambda r: max(short_count.get(r, 0) / SHORT_WINDOW,
                                             long_count.get(r, 0)  / LONG_WINDOW),
                           reverse=True):
            stable = (short_count.get(rank, 0) >= SHORT_THRESHOLD or
                      long_count.get(rank, 0)  >= LONG_THRESHOLD)
            if stable and self._confirmed.get(rank, 0) < 4:
                best_suit = suit_votes[rank].most_common(1)[0][0]
                return Card(rank=rank, suit=best_suit)

        return None
