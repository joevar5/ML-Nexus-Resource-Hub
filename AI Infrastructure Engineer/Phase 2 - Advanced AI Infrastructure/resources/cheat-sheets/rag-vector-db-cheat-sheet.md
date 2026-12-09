---
deck: infra/p2-rag.deck.json
read: 6
---

# RAG & Vector Databases Cheat Sheet

Quick reference for retrieval-augmented generation: chunking, embeddings, vector indexes, hybrid search, reranking, Qdrant and evaluation. Covers Module 10, Lessons 03 and 04.

## Mental Model

- **Index time:** documents → chunks → embeddings → vector DB (with metadata).
- **Query time:** question → embedding → search → rerank → prompt with sources → answer.
- If the right chunk isn't retrieved, **no model can fix it**. Measure retrieval first.
- RAG adds **knowledge**. Fine-tuning changes **behaviour**.

## Pipeline

| Stage | Default to start with | Tune with |
|---|---|---|
| Chunk | ~512 tokens, 50–100 overlap, split on headings | recall@k |
| Embed | `bge-small-en-v1.5` / `e5` / `gte` (normalized) | recall@k on your data |
| Index | HNSW, cosine | recall vs flat search, latency |
| Retrieve | Hybrid (BM25 + vector), top 50 | recall@50 |
| Rerank | Cross-encoder → top 5 | MRR, nDCG |
| Generate | "Answer only from the sources; cite them" | faithfulness |

## Chunking

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)   # characters
chunks = splitter.split_text(doc_text)
records = [{"text": c, "source": path, "section": h, "tenant": tenant} for c in chunks]
```

| Strategy | Use when |
|---|---|
| Fixed size + overlap | Plain text, quick start |
| Recursive (paragraph → sentence) | General docs |
| Structure-aware (headings, HTML, code) | Docs with clear sections |
| Parent-child | Need precise search *and* wide context |
| Semantic (split on topic change) | Long, unstructured text |

Always keep **metadata**: source, section, page, date, tenant.

## Embeddings

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
doc_vecs = model.encode(chunks, batch_size=64, normalize_embeddings=True)
q_vec = model.encode("How do I rotate API keys?", normalize_embeddings=True)
```

| Fact | Why it matters |
|---|---|
| Same model for docs and queries | Different models = meaningless distances |
| Changing model = re-embed all | Plan for it; version your collections |
| Normalized → dot product = cosine | Faster scoring |
| Memory ≈ vectors × dims × 4 B | 1M × 768 ≈ 3 GB (before index overhead) |

## Vector Indexes

| Index | How | Pros | Cons |
|---|---|---|---|
| Flat | Compare to everything | Exact | Slow above ~100k |
| HNSW | Graph of neighbours | Fast, high recall | RAM-heavy |
| IVF | Search nearest clusters | Scales | Needs training, `nprobe` tuning |
| PQ / SQ / binary | Compress vectors | 4–32× less memory | Lower recall → rescore |
| DiskANN | Graph on SSD | Billions of vectors | More latency |

HNSW knobs: `m` (links per node), `ef_construct` (build quality), `ef` / `hnsw_ef` (search quality). Raise `ef` for recall, lower it for speed.

## Choosing a Vector DB

| Option | Choose when |
|---|---|
| pgvector | Already on Postgres, < ~10M vectors |
| Qdrant | Open source, strong filtering, self-host or cloud |
| Weaviate / Milvus | Large scale, built-in hybrid / GPU indexes |
| Pinecone | Fully managed, serverless |
| FAISS | A library, not a DB; in-process experiments |

## Qdrant in Practice

```bash
docker run -p 6333:6333 -p 6334:6334 -v $PWD/qdrant_storage:/qdrant/storage qdrant/qdrant
```

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue

client = QdrantClient("localhost", port=6333)
client.create_collection("docs", vectors_config=VectorParams(size=384, distance=Distance.COSINE))
client.create_payload_index("docs", field_name="tenant", field_schema="keyword")

client.upsert("docs", points=[
    PointStruct(id=i, vector=v.tolist(), payload=r) for i, (v, r) in enumerate(zip(doc_vecs, records))
])

hits = client.query_points(
    "docs", query=q_vec.tolist(), limit=50,
    query_filter=Filter(must=[FieldCondition(key="tenant", match=MatchValue(value="acme"))]),
).points
```

## Hybrid Search & Reranking

```python
def rrf(*rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

fused = rrf(bm25_ids, vector_ids)[:50]

from sentence_transformers import CrossEncoder
reranker = CrossEncoder("BAAI/bge-reranker-base")
scores = reranker.predict([(question, texts[i]) for i in fused])
top5 = [fused[i] for i in scores.argsort()[::-1][:5]]
```

## Prompt

```text
Answer the question using only the sources below.
If the answer is not in the sources, say "I don't know".
Cite sources as [1], [2].

Sources:
[1] {chunk_1}  (source: {source_1})
[2] {chunk_2}  (source: {source_2})

Question: {question}
```

## Evaluation

| Metric | Measures | Fix if low |
|---|---|---|
| recall@k | Right chunk in top k | Chunking, embedding model, hybrid |
| MRR / nDCG | Right chunk ranks high | Reranker |
| Faithfulness | Answer supported by context | Prompt, smaller context, better chunks |
| Answer relevance | Answer addresses the question | Prompt, query rewriting |
| Latency p95 | Search + rerank + generate | Index params, rerank fewer, cache |

Build a **golden set** of 50–200 real questions with their source chunks. Re-run it on every change.

## Production Checklist

- **Tenant filter on every query** in multi-tenant systems.
- **Incremental indexing:** upsert changed docs, delete removed ones.
- **Version collections** when you change chunking or embedding model.
- **Cache** query embeddings and frequent answers.
- **Monitor:** search latency, empty-result rate, reranker scores, "I don't know" rate.

## Common Gotchas

- **Embedding dimension mismatch** with the collection.
- **Mixing embedding models** between index and query.
- **Too many chunks in the prompt** dilute the answer and cost tokens.
- **Vectors miss exact IDs and names.** Add BM25.
- **No metadata filter** means one tenant sees another's data.

## See Also

- Lessons: [RAG systems](../../lessons/mod-10-llm-infrastructure/03-rag-systems.md) · [Vector databases](../../lessons/mod-10-llm-infrastructure/04-vector-databases.md)
- Qdrant docs: https://qdrant.tech/documentation/
- MTEB leaderboard: https://huggingface.co/spaces/mteb/leaderboard
