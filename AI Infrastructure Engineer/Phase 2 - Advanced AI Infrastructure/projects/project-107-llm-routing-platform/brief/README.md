# Project 107: Final Capstone, Multi-Tenant LLM Routing Platform

One OpenAI-compatible endpoint that many teams share. A router reads each request and sends it to the cheapest expert that can answer it well: the fine-tuned SQL model, RAG, a small chat model, or an agent on the big model.

**What's new vs Projects 101 to 106:** A learned router in front of several experts, cost and quality measured per route, and the whole stack deployed as one platform
**Prep:** Projects 101 to 106

## The idea

A fictional e-commerce company has an orders database, policy docs and a support team. Every team calls the same gateway with its own API key.

| Route | Example request | Expert | Built in |
|---|---|---|---|
| `sql` | "How many refunds last week by region?" | Fine-tuned text-to-SQL model, run on the DB | 102, 106 |
| `rag` | "What is the return window for electronics?" | Hybrid search, reranker, then answer with citations | 103 |
| `chat` | "Make this reply to a customer friendlier" | Small, cheap general model on vLLM | 101 |
| `agent` | "Why did refunds spike, and does policy explain it?" | Agent with SQL and RAG as tools, on the big model | Lesson 08 |

If the router is not confident, it sends the request to `agent`. A wrong cheap answer costs more than an expensive right one.

## Where every Phase 2 module shows up

| Module | Used for |
|---|---|
| mod-02 Cloud, mod-09 Terraform | The whole platform is created and destroyed with one `terraform apply` |
| mod-03 Containers, mod-04 Kubernetes | One deployment per expert, GPU nodes only for the model servers |
| mod-05 Data pipelines | Builds and versions the labeled routing set and the doc index |
| mod-06 MLOps | Router and SQL model versioned in a registry, promoted only if they pass evals |
| mod-07 GPU computing | Sizing: which experts share a GPU, which need their own |
| mod-08 Observability | Dashboard per route and tenant: traffic mix, latency, cost, error rate |
| mod-10 LLM infrastructure | Serving (02, 06), RAG (03, 04), fine-tuning and DPO (05, 12), gateway (07, 09), agents (08), text-to-SQL (10), KEDA autoscaling (11) |

## Lessons that prepare you

- [Project 104: LLM Gateway and Multi-Tenant Platform](../../project-104-llm-gateway-multitenant/brief/README.md)
- [Project 106: Text-to-SQL Platform](../../project-106-text-to-sql-platform/brief/README.md)
- [Exercise 08: LLM Cost Routing](../../../lessons/mod-10-llm-infrastructure/exercises/exercise-08-llm-cost-routing/README.md)
- [Exercise 13: Semantic Caching](../../../lessons/mod-10-llm-infrastructure/exercises/exercise-13-semantic-caching/README.md)
- [Exercise 11: LLM Guardrails](../../../lessons/mod-10-llm-infrastructure/exercises/exercise-11-llm-guardrails/README.md)
- [Exercise 12: LLM Evaluation Harness](../../../lessons/mod-10-llm-infrastructure/exercises/exercise-12-llm-evaluation-harness/README.md)
- [Lesson 08: LLM Infrastructure for Agents](../../../lessons/mod-10-llm-infrastructure/08-llm-infrastructure-for-agents.md)
- [Lesson 11: Autoscaling on Queue Depth with KEDA](../../../lessons/mod-10-llm-infrastructure/11-autoscaling-on-queue-depth-keda.md)

## Steps

- [ ] Label about 300 requests with a route (`sql`, `rag`, `chat`, `agent`) and split train/test
- [ ] Train the router: embeddings plus a linear classifier, with a confidence threshold that falls back to `agent`
- [ ] Plug in the experts: SQL from 106, RAG from 103, chat model from 101, agent with both as tools
- [ ] Put the router inside the 104 gateway: tenant keys, rate limits, semantic cache, guardrails before routing
- [ ] Add per-route and per-tenant metrics and one Grafana dashboard
- [ ] Autoscale each expert on its own queue depth with KEDA, deployed with Terraform
- [ ] CI gate: fail if router accuracy or any expert's quality drops
- [ ] Load test with a mixed workload and compare against "send everything to the big model"
- [ ] Write a decision record: when routing pays off, and when it does not

## Result

Router accuracy, quality per route, p95 latency, and cost per 1,000 requests, routed vs all-big-model. *(fill in when done)*

## Links

| What | Link |
| :--- | :--- |
| Kaggle notebook | *(add)* |
| Hugging Face model or dataset | *(add)* |
| W&B project | *(add)* |

Put Kaggle notebooks in `notebooks/` and keep real code in `src/`, with tests in `tests/`, as the earlier projects do.
