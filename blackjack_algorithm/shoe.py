class Shoe:
    _HILO: dict[str, int] = {
        '2': +1, '3': +1, '4': +1, '5': +1, '6': +1,
        '7':  0, '8':  0, '9':  0,
        '10': -1, 'J': -1, 'Q': -1, 'K': -1, 'A': -1,
    }

    def __init__(self, num_decks: int = 8):
        self.num_decks   = num_decks
        self.total_cards = num_decks * 52
        self._dealt: dict[str, int] = {}

    def record(self, label: str) -> None:
        self._dealt[label] = self._dealt.get(label, 0) + 1

    @property
    def cards_dealt(self) -> int:
        return sum(self._dealt.values())

    @property
    def cards_remaining(self) -> int:
        return self.total_cards - self.cards_dealt

    @property
    def penetration(self) -> float:
        return self.cards_dealt / self.total_cards

    @property
    def running_count(self) -> int:
        rc = 0
        for label, times in self._dealt.items():
            rank = label[:2] if label.startswith('10') else label[0]
            rc  += self._HILO.get(rank, 0) * times
        return rc

    @property
    def decks_remaining(self) -> float:
        return max(self.cards_remaining / 52, 0.5)

    @property
    def true_count(self) -> float:
        return self.running_count / self.decks_remaining

    def count_dealt(self, label: str) -> int:
        return self._dealt.get(label, 0)

    def dealt_snapshot(self) -> dict[str, int]:
        return dict(self._dealt)

    def reset(self) -> None:
        self._dealt.clear()

    def __str__(self) -> str:
        return (f"Shoe: {self.cards_remaining}/{self.total_cards} remaining "
                f"({self.penetration:.1%} penetration)")
