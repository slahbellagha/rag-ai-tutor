"""Hybrid retrieval: BM25 (keywords) + dense vectors (meaning), fused with Reciprocal Rank Fusion.

BM25 catches exact terms (definitions, acronyms, formulas); embeddings catch paraphrases.
RRF merges the two rankings without needing their scores to be on the same scale.
"""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .config import settings
from .courses import load_chunks, vector_store

RRF_K = 60

_STOPWORDS = set(
    """a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me même mes moi mon ne
    nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l
    à m n s t y été est sont être avoir fait comme plus cette cet quel quelle quels quelles the of and to in is""".split()
)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in _STOPWORDS and len(t) > 1]


@dataclass
class Hit:
    text: str
    page: int
    chunk_id: str
    score: float  # fused RRF score
    dense_rank: int | None
    bm25_rank: int | None


@lru_cache(maxsize=32)
def _bm25_index(course_id: str):
    chunks = load_chunks(course_id)
    return chunks, BM25Okapi([tokenize(c.page_content) for c in chunks]) if chunks else None


def retrieve(course_id: str, query: str, k: int | None = None) -> list[Hit]:
    k = k or settings.top_k
    n = settings.candidates_per_retriever
    chunks, bm25 = _bm25_index(course_id)
    if not chunks:
        return []
    by_id = {c.metadata["chunk_id"]: c for c in chunks}

    # Keyword ranking
    bm25_rank: dict[str, int] = {}
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    for rank, i in enumerate(o for o in order[:n] if scores[o] > 0):
        bm25_rank[chunks[i].metadata["chunk_id"]] = rank

    # Semantic ranking
    dense_rank: dict[str, int] = {}
    for rank, doc in enumerate(vector_store(course_id).similarity_search(query, k=n)):
        dense_rank[doc.metadata["chunk_id"]] = rank

    fused: dict[str, float] = {}
    for ranking in (bm25_rank, dense_rank):
        for cid, rank in ranking.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [
        Hit(
            text=by_id[cid].page_content,
            page=by_id[cid].metadata["page"],
            chunk_id=cid,
            score=round(fused[cid], 5),
            dense_rank=dense_rank.get(cid),
            bm25_rank=bm25_rank.get(cid),
        )
        for cid in best
        if cid in by_id
    ]


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[Source {i + 1} | page {h.page}]\n{h.text}" for i, h in enumerate(hits))
