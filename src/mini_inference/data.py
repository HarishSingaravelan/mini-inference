"""Tiny Shakespeare at the character level (1.1 MB download)."""

import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"


class CharTokenizer:
    def __init__(self, chars: str):
        self.chars = chars
        self._to_id = {c: i for i, c in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls("".join(sorted(set(text))))

    def encode(self, s: str) -> torch.Tensor:
        return torch.tensor([self._to_id[c] for c in s], dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        return "".join(self.chars[i] for i in ids.tolist())


def load_text() -> str:
    if not PATH.exists():
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=30) as r:
            PATH.write_bytes(r.read())
    return PATH.read_text(encoding="utf-8")


def get_batch(data: torch.Tensor, batch: int, length: int, device) -> tuple:
    """Random windows; the target is the input shifted by one character."""
    starts = torch.randint(len(data) - length - 1, (batch,)).tolist()
    x = torch.stack([data[s : s + length] for s in starts])
    y = torch.stack([data[s + 1 : s + 1 + length] for s in starts])
    return x.to(device), y.to(device)
