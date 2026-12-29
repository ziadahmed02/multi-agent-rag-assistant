"""Retrieval over a small document corpus.

Production used a managed vector index. This clean-room version uses TF-IDF
cosine similarity in pure Python so the repo runs anywhere with no API keys,
while keeping the same interface: ``search(query, k) -> list[Citation]``.
Swap ``TfidfIndex`` for an embeddings-backed index without touching agents.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from .state import Citation

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "do", "does", "i", "my", "to", "of",
         "for", "and", "or", "in", "on", "what", "how", "can", "me"}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Document:
    def __init__(self, doc_id: str, title: str, body: str):
        self.doc_id, self.title, self.body = doc_id, title, body


class TfidfIndex:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self._tf = [Counter(_tokens(d.title + " " + d.body)) for d in documents]
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = max(len(documents), 1)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def _vec(self, tf: Counter) -> dict[str, float]:
        return {t: (1 + math.log(c)) * self._idf.get(t, 1.0) for t, c in tf.items()}

    def search(self, query: str, k: int = 3) -> list[Citation]:
        q = self._vec(Counter(_tokens(query)))
        if not q:
            return []
        qnorm = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scored = []
        for doc, tf in zip(self.documents, self._tf):
            d = self._vec(tf)
            dnorm = math.sqrt(sum(v * v for v in d.values())) or 1.0
            score = sum(q[t] * d.get(t, 0.0) for t in q) / (qnorm * dnorm)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda s: -s[0])
        def snippet(doc: Document) -> str:
            lines = [ln.strip() for ln in doc.body.splitlines()
                     if ln.strip() and not ln.startswith("#")]
            return (lines[0] if lines else doc.title)[:200]

        return [
            Citation(doc_id=doc.doc_id, title=doc.title,
                     snippet=snippet(doc), score=round(score, 4))
            for score, doc in scored[:k]
        ]


def load_sample_corpus(directory: str | Path) -> TfidfIndex:
    docs = []
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text()
        title = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
        docs.append(Document(path.stem, title, text))
    return TfidfIndex(docs)
