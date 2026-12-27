# Project 103: RAG and Vector Search Service

Build retrieval that finds the right documents or tables, and measure how good it is.

**What's new vs Phase 1:** Embeddings, hybrid search, reranking, retrieval evaluation
**Prep:** Lessons 03 and 04 of mod-10

## What you bring in

**Final Project · Stage 1 of 4.** Index the **schemas of the database from [Project 102](../../project-102-text-to-sql-finetuning/arena.md)**, not random documents: Stage 3 uses this retriever to pick the right tables for each question. Embeddings can run on the cluster from [Project 105](../../project-105-gpu-cluster-autoscaling/arena.md).

**Next:** [Stage 2 · Project 104 Gateway](../../project-104-llm-gateway-multitenant/brief/README.md)

## Lessons that prepare you

- [Lesson 03: RAG Systems](../../../lessons/mod-10-llm-infrastructure/03-rag-systems.md)
- [Lesson 04: Vector Databases](../../../lessons/mod-10-llm-infrastructure/04-vector-databases.md)
- [Exercise 14: Hybrid Retrieval and Reranking](../../../lessons/mod-10-llm-infrastructure/exercises/exercise-14-hybrid-retrieval-reranking/README.md)

## Steps

- [ ] Chunk and embed a document set
- [ ] Index it in a vector database
- [ ] Add keyword + vector hybrid search and a reranker
- [ ] Build a labeled query set and measure recall@k
- [ ] Wrap it in an API

## Result

recall@k and MRR with and without reranking. *(fill in when done)*

## Links

| What | Link |
| :--- | :--- |
| Kaggle notebook | *(add)* |
| Hugging Face model or dataset | *(add)* |
| W&B project | *(add)* |

Put Kaggle notebooks in `notebooks/` and keep real code in `src/`, with tests in `tests/`, as the earlier projects do.
