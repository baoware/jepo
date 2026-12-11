"""64-bit dHash and an exact (no false negatives) Hamming-threshold blocklist."""
from __future__ import annotations

import hashlib

import numpy as np

try:                                          # Pillow >= 9.1
    from PIL import Image
    _LANCZOS = Image.Resampling.LANCZOS
except (ImportError, AttributeError):         # older Pillow
    from PIL import Image
    _LANCZOS = Image.LANCZOS

HASH_BITS = 64
_HASH_SIZE = 8                                # -> (9 x 8) grid -> 64 bits


def dhash(img) -> int:
    """64-bit difference hash of a PIL image (mode-agnostic)."""
    g = img.convert("L").resize((_HASH_SIZE + 1, _HASH_SIZE), _LANCZOS)
    a = np.asarray(g, dtype=np.int16)         # shape (8, 9)
    diff = a[:, 1:] > a[:, :-1]               # (8, 8) bool, row-major
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _band_specs(nbands: int):
    """(shift, mask) for nbands contiguous bit-bands covering HASH_BITS, sizes differing by <=1."""
    base, extra = divmod(HASH_BITS, nbands)
    specs, shift = [], 0
    for i in range(nbands):
        width = base + (1 if i < extra else 0)
        specs.append((shift, (1 << width) - 1))
        shift += width
    return specs


class Blocklist:
    """Set of dHashes with an exact <=`threshold`-Hamming membership test."""

    def __init__(self, threshold: int = 5):
        self.threshold = int(threshold)
        self._all: set[int] = set()
        self._nbands = max(1, self.threshold + 1)     # k+1 bands: a hash within k bits matches >=1 band exactly
        self._specs = _band_specs(self._nbands)
        self._index: dict[tuple[int, int], list[int]] = {}

    def add(self, h: int) -> None:
        h = int(h)
        if h in self._all:
            return
        self._all.add(h)
        for bi, (shift, mask) in enumerate(self._specs):
            self._index.setdefault((bi, (h >> shift) & mask), []).append(h)

    def __len__(self) -> int:
        return len(self._all)

    def __contains__(self, h: int) -> bool:
        return int(h) in self._all

    def collides(self, h: int) -> bool:
        """True iff some stored hash is within `threshold` Hamming of `h`."""
        h = int(h)
        k = self.threshold
        if k <= 0:
            return h in self._all
        seen: set[int] = set()
        for bi, (shift, mask) in enumerate(self._specs):
            for c in self._index.get((bi, (h >> shift) & mask), ()):
                if c in seen:
                    continue
                seen.add(c)
                if (h ^ c).bit_count() <= k:
                    return True
        return False

    def to_lines(self) -> list[str]:
        return [f"{h:016x}" for h in sorted(self._all)]

    def save(self, path: str) -> None:
        import os
        tmp = path + ".part"
        with open(tmp, "w") as f:
            f.write("\n".join(self.to_lines()) + ("\n" if self._all else ""))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, threshold: int = 5) -> "Blocklist":
        bl = cls(threshold=threshold)
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    bl.add(int(ln, 16))
        return bl

    def signature(self) -> str:
        """Fingerprint of contents + threshold; used as a disk-cache key."""
        m = hashlib.sha256(f"t{self.threshold}".encode())
        for h in sorted(self._all):
            m.update(h.to_bytes(8, "big"))
        return f"{len(self._all)}_{m.hexdigest()[:12]}"
