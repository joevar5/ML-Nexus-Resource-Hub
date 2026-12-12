---
level: Intermediate
read: 2
scenes: system-design/genai-sd-overview.scenes.json
knows:
  - how an LLM generates text from a prompt
  - text embeddings and cosine similarity
  - Transformers at a high level
---

# GenAI System Design (GenAI SD)

**Why this track.** A classic model returns a score you can threshold. An LLM returns **text**, and text can be made up, slow to generate or unsafe. Each case study here adds the parts that catch those failures: retrieval to ground the answer, triggering to save latency, filters to keep output safe.

**By the end you can:**

- Choose between RAG, finetuning and prompting for a product
- Size a retrieval index from the corpus (5M pages → ~40M chunks)
- Fit generation into a tight latency budget
- Evaluate generated text for faithfulness, relevance and safety

---

## 1. Start here

<ol class="step-list">
  <li><a href="0.%20Foundations/GenAI%20System%20Design%20Framework.md"><b>GenAI System Design Framework</b><span>Seven steps for LLM systems: the approach ladder, data, evals, latency, cost and guardrails.</span></a></li>
</ol>

---

## 2. Case studies

Each page ends with a **Design it** game: grow the system from a demo to full scale and pick the part that fixes each break.

<ol class="step-list">
  <li><a href="Retrieval-Augmented%20Generation.md"><b>Retrieval-Augmented Generation (RAG) System Design</b><span>A company ChatPDF over 5M pages: parsing, chunking, CLIP embeddings, IVF + PQ, faithfulness.</span><em>Design it</em></a></li>
  <li><a href="Gmail%20Smart%20Compose.md"><b>Gmail Smart Compose System Design</b><span>Sentence completion for 1.8B users in ~100 ms: triggering, beam search, bias and NSFW filtering.</span><em>Design it</em></a></li>
</ol>

---

## Coming next

More GenAI designs are in progress and will be listed here when they're finished.

New to system design? Read the **[GenAI System Design Framework](0.%20Foundations/GenAI%20System%20Design%20Framework.md)** first. It adapts the seven steps of the **[ML System Design Framework](../MLSD/0.%20Foundations/ML%20System%20Design%20Framework.md)** to LLM systems.
