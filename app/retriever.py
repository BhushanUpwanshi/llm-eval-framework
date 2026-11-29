"""Keyword retriever (BM25) over the markdown knowledge base.

Pure Python on purpose: no embedding API calls, so retrieval costs nothing
against the free-tier quota and gives the same result every run.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_BASE_DIR = Path(__file__).parent / "knowledge_base"

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its my of on or "
    "the to was what when where which who will with you your me we our this that".split()
)


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str

    def render(self) -> str:
        return f"[{self.source} > {self.heading}]\n{self.text}"


# Longest first. A light suffix stemmer, enough for "ship/ships/shipping" and
# "international/internationally" to meet. Applied the same way to queries and
# documents, so over-stemming ("order" -> "ord") is harmless.
_SUFFIXES = ("ingly", "edly", "ally", "ings", "ies", "ing", "ers", "ied", "al", "ed", "er", "es", "ly", "s", "y")
_DOUBLE_CONSONANT = re.compile(r"([bdfgklmnprt])\1$")


def stem(token: str) -> str:
    for _ in range(2):  # two passes: "deliveries" -> "deliver" -> "deliv"
        for suffix in _SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                token = token[: -len(suffix)]
                if suffix in ("ing", "ings", "ed", "er", "ers"):
                    token = _DOUBLE_CONSONANT.sub(r"\1", token)  # "shipp" -> "ship"
                break
        else:
            break
    return token


def tokenize(text: str) -> list[str]:
    return [stem(token) for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in _STOPWORDS]


def load_chunks(directory: Path = KNOWLEDGE_BASE_DIR) -> list[Chunk]:
    """Split every markdown file into one chunk per '## ' section."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        heading = None
        lines: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if heading and lines:
                    chunks.append(Chunk(path.name, heading, "\n".join(lines).strip()))
                heading, lines = line[3:].strip(), []
            elif heading and not line.startswith("# "):
                lines.append(line)
        if heading and lines:
            chunks.append(Chunk(path.name, heading, "\n".join(lines).strip()))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks if chunks is not None else load_chunks()
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(f"{c.heading} {c.text}")) for c in self.chunks]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._avg_length = sum(self._lengths) / max(len(self._lengths), 1)
        doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            doc_freq.update(doc.keys())
        n = len(self._docs)
        self._idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    def score(self, query: str) -> list[tuple[float, Chunk]]:
        terms = tokenize(query)
        results = []
        for doc, length, chunk in zip(self._docs, self._lengths, self.chunks, strict=True):
            total = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if not tf:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * length / self._avg_length)
                total += self._idf[term] * tf * (self.k1 + 1) / norm
            if total > 0:
                results.append((total, chunk))
        results.sort(key=lambda pair: pair[0], reverse=True)
        return results

    def retrieve(self, query: str, top_k: int = 3, min_relative_score: float = 0.4) -> list[Chunk]:
        """Top chunks, dropping any that score below min_relative_score x the best match.

        Without the cutoff a clear single-policy question still gets two weak,
        off-topic chunks, which hurts contextual relevancy and wastes prompt tokens.
        """
        scored = self.score(query)[:top_k]
        if not scored:
            return []
        floor = scored[0][0] * min_relative_score
        return [chunk for score, chunk in scored if score >= floor]
