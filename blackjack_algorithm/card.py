from dataclasses import dataclass

RANK_VALUES: dict[str, int] = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6,
    '7': 7, '8': 8, '9': 9, '10': 10,
    'J': 10, 'Q': 10, 'K': 10, 'A': 11,
}

SUIT_SYMBOLS: dict[str, str] = {
    'c': '♣', 'd': '♦', 'h': '♥', 's': '♠'
}


@dataclass(frozen=True)
class Card:
    rank: str  # '2'-'10', 'J', 'Q', 'K', 'A'
    suit: str  # 'c', 'd', 'h', 's'

    @classmethod
    def from_label(cls, label: str) -> 'Card':
        if label.startswith('10'):
            rank, suit = '10', label[2]
        else:
            rank, suit = label[0], label[1]
        return cls(rank=rank, suit=suit)

    @property
    def value(self) -> int:
        return RANK_VALUES[self.rank]

    @property
    def label(self) -> str:
        return f"{self.rank}{self.suit}"

    @property
    def is_red(self) -> bool:
        return self.suit in ('d', 'h')

    def __str__(self) -> str:
        return f"{self.rank}{SUIT_SYMBOLS[self.suit]}"
