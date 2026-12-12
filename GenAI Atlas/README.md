---
level: Beginner
read: 3
eyebrow: Start here
hook: Every GenAI product is one LLM plus the parts that make its answers right.
highlight: make its answers right
art: pipeline
scenes: genai/genai-atlas.scenes.json
knows:
  - roughly what an LLM is: text in, text out
  - how to call an API from Python
---

# GenAI Atlas

**What this is.** A map of generative AI engineering, split into seven tracks. You don't read an atlas front to back: you open it at the region you're building in. Each track covers one part of a GenAI system and shows where it meets the others.

**How to read this page.** Watch the animation above: one customer question goes through all seven tracks. Then pick the track for the part you're building.

---

## 1. One system, seven tracks

Everything starts with a base LLM that predicts the next token. Each track adds one part around it:

| Track | It changes | Example: "Can I return order #4821?" |
|---|---|---|
| **1 · LLM Foundations** | how the model reads and writes | 15 tokens in, a fluent guess out |
| **2 · Fine-Tuning & Alignment** | what it does by default | on-brand tone, but still no facts |
| **3 · Agents** | what it can *do* | calls `get_order(4821)`: bought 40 days ago |
| **4 · RAG & Retrieval** | what facts it sees | pulls the 30-day returns policy |
| **5 · Prompt Engineering** | what you ask in one turn | rules, examples, JSON output |
| **6 · Model Landscape** | which model answers | small model for FAQs, large for disputes |
| **7 · Evals & Observability** | whether any of it worked | 188 of 200 test questions right |

---

## 2. The tracks

<div class="course-map">
  <a class="course-phase" href="Agents/README.md">
    <span class="cp-num">Track 3 · Live</span>
    <strong>Agents</strong>
    <span class="cp-desc">Tool calling, memory, planning and multi-agent systems, as a 30-day interview prep path.</span>
    <span class="cp-tags">Agent loop · Tool schemas · Retries · RAG · Memory · Evals · Production</span>
    <span class="cp-foot">30 days · ~45 min/day <em>Start here →</em></span>
  </a>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 1 · Locked</span>
    <strong>LLM Foundations</strong>
    <span class="cp-desc">How an LLM turns text into tokens, attends over them and writes the next one.</span>
    <span class="cp-tags">Architecture · Attention · Tokenization · Context windows</span>
    <span class="cp-foot">Coming soon</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 2 · Locked</span>
    <strong>Fine-Tuning &amp; Alignment</strong>
    <span class="cp-desc">Change a model's default behaviour, and know when prompting is enough.</span>
    <span class="cp-tags">LoRA · QLoRA · RLHF · DPO · Fine-tune vs. prompt</span>
    <span class="cp-foot">Coming soon</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 4 · Locked</span>
    <strong>RAG &amp; Retrieval</strong>
    <span class="cp-desc">Give the model your own documents and make it answer from them.</span>
    <span class="cp-tags">Chunking · Embeddings · Vector DBs · Reranking · Retrieval evals</span>
    <span class="cp-foot">Coming soon</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 5 · Locked</span>
    <strong>Prompt Engineering</strong>
    <span class="cp-desc">Write prompts that give the same, well-formed answer every time.</span>
    <span class="cp-tags">Few-shot · Chain of thought · Structured output · Prompt injection</span>
    <span class="cp-foot">Coming soon</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 6 · Locked</span>
    <strong>Model Landscape</strong>
    <span class="cp-desc">A living comparison of today's models, and when to use which.</span>
    <span class="cp-tags">GPT · Claude · Gemini · Llama · DeepSeek · Cost vs. quality</span>
    <span class="cp-foot">Coming soon</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 7 · Locked</span>
    <strong>Evals &amp; Observability</strong>
    <span class="cp-desc">Prove a GenAI app works, and see why it fails when it doesn't.</span>
    <span class="cp-tags">LLM-as-judge · Benchmarks · Tracing · Logging</span>
    <span class="cp-foot">Coming soon</span>
  </div>
</div>

---

## 3. Where to start

- **Building tool-calling loops or prepping for agent interviews?** Start the [Agents track](Agents/README.md). It's live now, and its RAG, memory and evals lessons cover the basics of tracks 4 and 7.
- **Designing a whole GenAI product?** Pair it with [GenAI system design](../ML%20and%20GenAI%20System%20Design/GENAI%20SD/README.md), where you build RAG and Smart Compose architectures yourself.
- **Want the other tracks?** They unlock over time. Check back.
