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

**What this is.** A map of generative AI engineering, split into five tracks. Each track covers one part of a GenAI product and ends with its own capstone, so you finish every track with something that works.

**How to read this page.** Watch the animation above: one customer question goes through all five tracks. Then pick the track for the part you're building.

---

## 1. One product, five tracks

Everything starts with a base LLM that predicts the next token. Each track adds one part around it, and answers one product question:

| Track | It changes | Example: "Can I return order #4821?" | Product question |
|---|---|---|---|
| **1 · LLM Foundations & Prompting** | how the model reads and replies | says "unsure" instead of guessing | Does this problem need an LLM, and which one? |
| **2 · RAG & Context Engineering** | what facts it sees | pulls the 30-day returns policy | Can users trust the answer? |
| **3 · Agents** | what it can *do* | calls `get_order(4821)`: bought 40 days ago | What may it do alone, and when must it ask? |
| **4 · Evals** | whether you know it works | 188 of 200 test questions right | What does "good" mean to the user? |
| **5 · Production & Security** | whether it's safe to ship | blocks a refund requested by hidden text in a receipt | What does it cost, and what happens when it fails? |

---

## 2. The tracks

<div class="course-map">
  <div class="course-phase is-locked">
    <span class="cp-num">Track 1 · Locked</span>
    <strong>LLM Foundations &amp; Prompting</strong>
    <span class="cp-desc">How an LLM turns text into an answer, and how to ask so the answer is reliable.</span>
    <span class="cp-tags">Tokens · Attention · Context windows · Prompting · Choosing a model · Fine-tune or not</span>
    <span class="cp-foot">Capstone: an assistant that follows its rules</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 2 · Locked</span>
    <strong>RAG &amp; Context Engineering</strong>
    <span class="cp-desc">Give the model the right facts, and only those, at the moment it answers.</span>
    <span class="cp-tags">Chunking · Embeddings · Reranking · Text-to-SQL · Context budgets</span>
    <span class="cp-foot">Capstone: answers with checked sources</span>
  </div>
  <a class="course-phase" href="Agents/README.md">
    <span class="cp-num">Track 3 · Live</span>
    <strong>Agents</strong>
    <span class="cp-desc">Tool calling, memory, planning and multi-agent systems, as a 34-day interview prep path.</span>
    <span class="cp-tags">Agent loop · Tools · Memory · Evals · Harness engineering · MCP</span>
    <span class="cp-foot">34 days · capstone on Day 33 <em>Start here →</em></span>
  </a>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 4 · Locked</span>
    <strong>Evals</strong>
    <span class="cp-desc">Prove the product works, find why it fails, and stop it getting worse.</span>
    <span class="cp-tags">Test sets · Error analysis · LLM-as-judge · Regression tests · User feedback</span>
    <span class="cp-foot">Capstone: a test suite that catches a bad release</span>
  </div>
  <div class="course-phase is-locked">
    <span class="cp-num">Track 5 · Locked</span>
    <strong>Production &amp; Security</strong>
    <span class="cp-desc">Ship it safely, watch it run, and keep cost and speed under control.</span>
    <span class="cp-tags">Prompt injection · Permissions · Tracing · Cost · Latency · Rollout</span>
    <span class="cp-foot">Capstone: an assistant that survives an attack</span>
  </div>
</div>

---

## 3. Where to start

- **Building tool-calling loops or prepping for agent interviews?** Start the [Agents track](Agents/README.md). It's live now, and its RAG, evals, guardrails and tracing lessons cover the basics of tracks 2, 4 and 5.
- **Need retrieval today?** Read [RAG systems](../AI%20Infrastructure%20Engineer/Phase%202%20-%20Advanced%20AI%20Infrastructure/lessons/mod-10-llm-infrastructure/03-rag-systems.md) and [vector databases](../AI%20Infrastructure%20Engineer/Phase%202%20-%20Advanced%20AI%20Infrastructure/lessons/mod-10-llm-infrastructure/04-vector-databases.md) in the infrastructure path.
- **Looking for fine-tuning?** It has a full lesson in the infrastructure path: [LLM fine-tuning](../AI%20Infrastructure%20Engineer/Phase%202%20-%20Advanced%20AI%20Infrastructure/lessons/mod-10-llm-infrastructure/05-llm-fine-tuning-infrastructure.md), then [preference tuning with DPO](../AI%20Infrastructure%20Engineer/Phase%202%20-%20Advanced%20AI%20Infrastructure/lessons/mod-10-llm-infrastructure/12-preference-tuning-dpo.md).
- **Designing a whole GenAI product?** Pair the atlas with [GenAI system design](../ML%20and%20GenAI%20System%20Design/GENAI%20SD/README.md), where you build RAG and Smart Compose architectures yourself.
