"""Medicine lexicon: loading, normalisation, identity and candidate lookup.

Normalisation policy (documented in README):
    * Unicode NFKC
    * case-fold
    * strip leading/trailing whitespace, collapse internal whitespace runs to one space
Nothing else is removed. Hyphens, digits and dosage strengths are part of the
identity ("Napa 500" and "Napa Extend" are different products).

`loose_key` (alphanumerics only) is used ONLY to generate candidates and to
detect names that would collide under aggressive normalisation. It is never
used to decide that two names are the same medicine.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def normalize_name(text: str | None) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).casefold()
    return _WS.sub(" ", t).strip()


def loose_key(text: str | None) -> str:
    return _NON_ALNUM.sub("", normalize_name(text))


def levenshtein(a: str, b: str) -> int:
    """Plain Levenshtein distance (insert/delete/substitute = 1)."""
    try:  # fast path
        from rapidfuzz.distance import Levenshtein as _L

        return int(_L.distance(a, b))
    except ImportError:  # pragma: no cover - exercised only without rapidfuzz
        pass
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass
class Lexicon:
    """A set of valid medicine names keyed by normalised form."""

    canonical: dict[str, str] = field(default_factory=dict)  # norm -> display form
    variants: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    # ------------------------------------------------------------------ build
    @classmethod
    def from_names(cls, names) -> "Lexicon":
        lex = cls()
        for raw in names:
            if raw is None:
                continue
            raw = str(raw)
            n = normalize_name(raw)
            if not n:
                continue
            lex.variants[n].add(_WS.sub(" ", raw).strip())
            lex.canonical.setdefault(n, _WS.sub(" ", raw).strip())
        return lex

    @classmethod
    def from_file(cls, path: str | Path) -> "Lexicon":
        """Load a lexicon from .txt (one name per line) or .csv.

        For CSV, the column is chosen in this order: one named like
        name/medicine/text/label, otherwise the last column.
        """
        path = Path(path)
        if path.suffix.lower() == ".csv":
            with open(path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.reader(f))
            if not rows:
                return cls()
            header = [h.strip().lower() for h in rows[0]]
            col = None
            for key in ("medicine_name", "medicine", "name", "text", "label"):
                if key in header:
                    col = header.index(key)
                    break
            if col is None:
                col = len(header) - 1
                body = rows  # no recognised header -> treat all rows as data
            else:
                body = rows[1:]
            return cls.from_names(r[col] for r in body if len(r) > col)
        with open(path, encoding="utf-8-sig") as f:
            return cls.from_names(line.rstrip("\r\n") for line in f)

    def save_txt(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for n in sorted(self.canonical):
                f.write(self.canonical[n] + "\n")

    # ---------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.canonical)

    def __contains__(self, text: str) -> bool:
        return normalize_name(text) in self.canonical

    @property
    def norms(self) -> list[str]:
        return list(self.canonical)

    @property
    def loose_keys(self) -> set[str]:
        cached = getattr(self, "_loose_cache", None)
        if cached is None or cached[0] != len(self.canonical):
            cached = (len(self.canonical), {loose_key(n) for n in self.canonical})
            self._loose_cache = cached
        return cached[1]

    def display(self, text: str) -> str:
        """Canonical display form for a name in the lexicon (else input unchanged)."""
        return self.canonical.get(normalize_name(text), text)

    def loose_collisions(self) -> dict[str, list[str]]:
        """Distinct normalised names that share an alphanumeric-only key."""
        groups: dict[str, list[str]] = defaultdict(list)
        for n in self.canonical:
            groups[loose_key(n)].append(n)
        return {k: sorted(v) for k, v in groups.items() if len(v) > 1}

    def nearest(self, text: str, k: int = 5) -> list[tuple[str, int]]:
        """k nearest lexicon entries by Levenshtein distance on normalised text.

        Returns (normalised_name, distance) sorted by distance then name.
        """
        q = normalize_name(text)
        scored = [(n, levenshtein(q, n)) for n in self.canonical]
        scored.sort(key=lambda t: (t[1], t[0]))
        return scored[:k]

    def confusable_pairs(self, max_dist: int = 2) -> list[tuple[str, str, int]]:
        """Pairs of valid names within `max_dist` edits - high-risk substitutions."""
        names = sorted(self.canonical)
        out = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if abs(len(a) - len(b)) > max_dist:
                    continue
                d = levenshtein(a, b)
                if d <= max_dist:
                    out.append((a, b, d))
        return out
