"""Search the paper chunks: dense (embeddings), keyword (BM25), hybrid, and a reranker.

Two vector collections are built, to measure one improvement in the evaluation:
- "plain":  the chunk text alone is embedded
- "header": each chunk is embedded with a short header in front, "Paper title > Section name". A chunk
            from the middle of a paper often never says what the paper is about; the header adds it back.

Build the index once with:  uv run python -m src.retrieval     (about 2 minutes on a GPU)
"""

import json
import re
from dataclasses import asdict

import numpy as np
import torch
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.papers import DATA, Chunk

EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
RERANKER = "BAAI/bge-reranker-v2-m3"
CHUNKS_FILE = DATA / "chunks.jsonl"
QDRANT_PATH = DATA / "qdrant"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# very common words that say nothing about the topic; BM25 ignores them
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does", "for", "from", "had", "has",
    "have", "how", "i", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "these",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with",
    "would", "you", "your", "paper", "papers",
}  # fmt: skip


def words(text):
    """Lowercase words for BM25, without stopwords. "What is RAG?" -> ["rag"]."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def header(chunk):
    """The text embedded in the "header" collection: where the chunk comes from, then the chunk."""
    return f"{chunk.title} > {chunk.section}\n{chunk.text}"


def reciprocal_rank_fusion(rankings, k=60):
    """Merge ranked lists of chunk ids: each list gives 1 / (k + rank) points, points are added."""
    points = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(points, key=points.get, reverse=True)


def load_chunks():
    return [Chunk(**json.loads(line)) for line in CHUNKS_FILE.read_text(encoding="utf-8").splitlines()]


def load_embedder():
    """The Qwen3 embedding model in half precision on the GPU."""
    model = SentenceTransformer(
        EMBEDDER,
        device=DEVICE,
        model_kwargs={"torch_dtype": torch.float16 if DEVICE == "cuda" else torch.float32},
        processor_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = 600
    return model


def build_index():
    """Embed every chunk twice (plain and with header) and store both collections in data/qdrant."""
    chunks = load_chunks()
    embedder = load_embedder()
    client = QdrantClient(path=str(QDRANT_PATH))
    for collection, texts in [("plain", [c.text for c in chunks]), ("header", [header(c) for c in chunks])]:
        vectors = embedder.encode_document(
            texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True
        )
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection,
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        # the point id is the chunk's line number; the paper id is stored too, to search inside one paper
        client.upload_points(collection, [
            models.PointStruct(id=i, vector=v.tolist(), payload={"paper": chunks[i].paper})
            for i, v in enumerate(vectors)
        ])  # fmt: skip
        print(f"{collection}: {len(chunks)} chunks indexed")
    client.close()


class Retriever:
    """Loads the index once and answers search requests."""

    def __init__(self, reranker=True):
        self.chunks = load_chunks()
        self.bm25 = BM25Okapi([words(header(c)) for c in self.chunks])
        self.client = QdrantClient(path=str(QDRANT_PATH))  # only one program may open this folder at a time
        self.embedder = load_embedder()
        self.reranker = None
        if reranker:
            self.reranker = CrossEncoder(RERANKER, device=DEVICE, max_length=1024)
            if DEVICE == "cuda":
                self.reranker.model.half()

    def dense(self, question, n=20, papers=None, collection="header"):
        """Chunk ids ranked by embedding similarity, optionally only inside some papers."""
        vector = self.embedder.encode_query([question], normalize_embeddings=True)[0]
        only = None
        if papers:
            only = models.Filter(
                must=[models.FieldCondition(key="paper", match=models.MatchAny(any=list(papers)))]
            )
        hits = self.client.query_points(collection, query=vector.tolist(), limit=n, query_filter=only).points
        return [h.id for h in hits]

    def keyword(self, question, n=20, papers=None):
        """Chunk ids ranked by BM25 (shared words, rare words count more)."""
        scores = self.bm25.get_scores(words(question))
        if papers:
            scores = np.where([c.paper in papers for c in self.chunks], scores, -1.0)
        return [int(i) for i in np.argsort(scores)[::-1][:n] if scores[i] > 0]

    def search(self, question, k=5, mode="hybrid+rerank", collection="header", papers=None, candidates=20):
        """The k best chunks as (Chunk, score) pairs.

        mode: "dense", "hybrid" (dense + BM25 merged), or either + "+rerank" (reorder the top candidates
        with the cross-encoder, which reads question and chunk together). papers: only search these papers.
        """
        dense = self.dense(question, candidates, papers, collection)
        ids = (
            dense
            if mode.startswith("dense")
            else reciprocal_rank_fusion([dense, self.keyword(question, candidates, papers)])
        )
        ids = ids[:candidates]
        if mode.endswith("+rerank") and ids:
            scores = self.reranker.predict([(question, header(self.chunks[i])) for i in ids], batch_size=10)
            ranked = sorted(zip(ids, scores.tolist(), strict=True), key=lambda pair: pair[1], reverse=True)
            return [(self.chunks[i], s) for i, s in ranked[:k]]
        return [(self.chunks[i], None) for i in ids[:k]]

    def close(self):
        self.client.close()


if __name__ == "__main__":
    build_index()
    print(json.dumps(asdict(load_chunks()[0]))[:300])
