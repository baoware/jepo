"""Image hashing, used to drop training images that also appear in the eval sets."""
from __future__ import annotations

import hashlib

import numpy as np

from PIL import Image

HASH_BITS = 64
_HASH_SIZE = 8


# shrink to 9x8 grayscale, one bit per pixel: is it darker than its right neighbor
def dhash(img) -> int:
    g = img.convert("L").resize((_HASH_SIZE + 1, _HASH_SIZE), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)  # [8, 9]
    diff = a[:, 1:] > a[:, :-1]  # [8, 8]
    # pack into one integer
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


# cut the 64 bits into nbands chunks
def _band_specs(nbands: int):
    base, extra = divmod(HASH_BITS, nbands)
    specs, shift = [], 0
    for i in range(nbands):
        width = base + (1 if i < extra else 0)
        specs.append((shift, (1 << width) - 1))
        shift += width
    return specs


# set of eval image hashes
class Blocklist:
    def __init__(self, threshold: int = 5):
        self.threshold = int(threshold)
        self._all: set[int] = set()
        # with k+1 chunks, two hashes that differ in k bits share at least one chunk
        self._nbands = max(1, self.threshold + 1)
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

    # is any stored hash within threshold bits of h
    def collides(self, h: int) -> bool:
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
                if (h ^ c).bit_count() <= k:  # number of bits that differ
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

    # short id of the list, used in cache file names
    def signature(self) -> str:
        m = hashlib.sha256(f"t{self.threshold}".encode())
        for h in sorted(self._all):
            m.update(h.to_bytes(8, "big"))
        return f"{len(self._all)}_{m.hexdigest()[:12]}"
