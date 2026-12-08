"""Find the chunks most related to a question with BM25, the classic ranking formula used by search engines."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Tuple

from .ingest import Chunk

# Very common Italian words carry no meaning for the search.
STOPWORDS = set("""a ad al alla alle allo agli ai anche che chi ci come con cosa così cui da dal dalla dalle dei del della delle
dello degli di dove e ed è era gli ha hanno ho i il in io la le lo ma mi ne nel nella nelle nello nei negli non o per più quale quali
quando quanti quanto quante se si sono su sul sulla sulle sui suoi sua suo ti tra fra tu un una uno vi va""".split())
STEM_LENGTH = 6  # shortcut: keep the first 6 letters, so "trasferta" and "trasferte" match; a real stemmer would be better


def tokenize(text: str, stem: bool = True) -> List[str]:
    words = [w for w in re.findall(r"[a-zàèéìòù0-9]+", text.lower()) if w not in STOPWORDS]
    return [w[:STEM_LENGTH] for w in words] if stem else words


class BM25:
    def __init__(self, chunks: List[Chunk], stem: bool = True, k1: float = 1.5, b: float = 0.75):
        self.chunks, self.stem, self.k1, self.b = chunks, stem, k1, b
        self.docs = [Counter(tokenize(c.text, stem)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        containing = Counter(term for d in self.docs for term in d)  # in how many chunks each term appears
        n = len(chunks)
        # A rare word says more than a common one: this is its weight.
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in containing.items()}

    def search(self, question: str, k: int = 3) -> List[Tuple[Chunk, float]]:
        """The k best chunks with their score, best first. Chunks without any word in common are never returned."""
        terms = tokenize(question, self.stem)
        scored = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.average))
            if score > 0:
                scored.append((chunk, score))
        return sorted(scored, key=lambda pair: -pair[1])[:k]
