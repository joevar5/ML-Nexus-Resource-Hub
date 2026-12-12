---
eyebrow: Foundations
hook: Seven steps from "add AI to it" to an LLM system you can trust in production.
highlight: Seven steps
art: pipeline
level: Intermediate
read: 12
scenes: system-design/genai-system-design-framework.scenes.json
knows:
  - how an LLM generates text from a prompt
  - text embeddings and cosine similarity
  - the ML System Design Framework (the seven steps this page adapts)
---

# GenAI System Design Framework

**Why this page.** A classic model gives you a number you can check. An LLM gives you **text**, and text can be wrong while sounding right, slow to arrive, expensive per request, or unsafe. This framework keeps the seven steps of the [ML System Design Framework](../../MLSD/0.%20Foundations/ML%20System%20Design%20Framework.md) and rewrites each one for those four problems. The RAG and Gmail Smart Compose case studies in this track both follow it. The animation follows one example, an assistant that answers questions about a company wiki, through all seven.

It combines the GenAI interview frameworks from ByteByteGo, DesignGurus, System Design Handbook and MyEngineeringPath with production lessons from Eugene Yan and the "What We Learned from a Year of Building with LLMs" authors. Where they agree, that's what's here.

---

## The Seven Steps

$$
\begin{gathered}
\text{1. Clarify Requirements and Numbers} \cr
\downarrow \cr
\text{2. Frame the Problem and Pick the Approach} \cr
\downarrow \cr
\text{3. Prepare the Data} \cr
\downarrow \cr
\text{4. Build the Model Layer} \cr
\downarrow \cr
\text{5. Evaluate} \cr
\downarrow \cr
\text{6. Serve: Latency, Cost and Failures} \cr
\downarrow \cr
\text{7. Guard, Monitor and Improve}
\end{gathered}
$$

The one idea that runs through all seven: **start with the simplest thing that could work, measure it, and only add complexity when a number tells you to.**

---

## Step 1: Clarify Requirements and Numbers
> **Note:** "Build a chatbot for our docs" can mean a weekend prototype or a system serving millions. Ask before you draw anything.

### 1. The usual questions
*   **Business goal:** What should get better? Fewer support tickets, faster writing, more sales?
*   **Users and features:** Who uses it, and how? One question and answer, or a multi-turn chat? Does it need to show sources?
*   **Scale:** How many users and requests a day? 10K requests a day and 10K a minute need very different systems.

### 2. The GenAI questions
These are the ones a classic ML design doesn't need:

| Question | Why it matters |
| :--- | :--- |
| **How bad is a wrong answer?** | A wrong movie tip is fine. A wrong medical dose is not. This sets how much checking you need. |
| **How fresh must the knowledge be?** | If facts change daily, you need retrieval (RAG), not a model trained months ago. |
| **How fast must it feel?** | Autocomplete needs under 500 ms. A chat answer can take 1 to 2 s to start. A long report can take several seconds. |
| **Can data leave the company?** | If not, hosted APIs are out and you self-host an open model. |
| **What's the budget per request?** | LLM calls cost money every time, unlike a classic model. |
| **What inputs and outputs?** | Text only, or images, audio, PDFs? Plain text, or JSON another system reads? |

### 3. Do the token math
Turn users into tokens, because tokens are what you pay for and what your GPUs process.

$$\text{tokens/day} = \text{daily users} \times \text{requests per user} \times \text{tokens per request}$$

**Example:** 100K daily users × 10 requests × 2K tokens (1K in, 1K out) = **2 billion tokens a day**. That's about 23K tokens a second on average, and plan for about 3× that at peak.

With example prices of \$1 per million input tokens and \$4 per million output tokens, that's \$1K + \$4K = **\$5K a day, about \$150K a month**, before embeddings and retrieval. Numbers like this decide whether you need caching and cheaper models from day one.

---

## Step 2: Frame the Problem and Pick the Approach

### 1. Name the kind of system
Look at what comes out:
*   **Predictive:** a label or a number (is this spam?). Often a small classic model beats an LLM here on cost and speed.
*   **Generative:** new content (an answer, a summary, an image).
*   **Agentic:** actions (book the meeting, refund the order).

### 2. Climb the approach ladder
Every source agrees on the order. Go up a rung only when the one below fails your eval:

$$
\begin{gathered}
\text{Prompting (instructions + a few examples)} \cr
\downarrow \text{ model lacks your knowledge} \cr
\text{RAG (retrieve facts, put them in the prompt)} \cr
\downarrow \text{ model lacks the right style, format or skill} \cr
\text{Finetuning (train on your examples)} \cr
\downarrow \text{ almost never} \cr
\text{Training from scratch}
\end{gathered}
$$

*   **Prompting** is cheap and instant to change. Try it first.
*   **RAG** fixes "the model doesn't know our data." Updating an index is far cheaper than retraining.
*   **Finetuning** fixes "the model knows enough but answers in the wrong way." It adds labeling, training and hosting costs, so do it last.
*   You can combine them. The RAG lesson's RAFT model is finetuned *to use* retrieved documents well.

### 3. Workflow or agent?
*   If the steps are always the same, write them as a **fixed workflow**: step A, then B, then C. It's easier to debug because you know which step failed.
*   Use an **agent** only when the steps really depend on the input. Even then, give it 2 or 3 tools and hard limits on steps, time and cost.

---

## Step 3: Prepare the Data
> **Note:** In GenAI, "data" usually means two things: the **knowledge** the system looks things up in, and the **examples** you might train or prompt with.

### 1. Knowledge data (for RAG)
$$
\begin{gathered}
\text{Raw documents} \cr
\downarrow \text{ (Parse)} \cr
\text{Clean text, tables, images} \cr
\downarrow \text{ (Chunk)} \cr
\text{Chunks with metadata} \cr
\downarrow \text{ (Embed and index)} \cr
\text{Searchable index}
\end{gathered}
$$

*   **Parse:** PDFs and web pages are messy. Rule-based parsers are fast; AI-based parsers handle tables and scans better.
*   **Chunk:** A common starting point is around 500 tokens with some overlap (say 50), so a sentence cut at the edge still lives in one chunk.
*   **Add metadata:** source, date, owner, language. It lets you filter ("only 2026 policies") before searching.
*   **Index with two kinds of search:** vector search finds meaning; keyword search (BM25) finds exact names, codes and IDs that vectors miss. Combining both (hybrid search) beats either alone.
*   **Keep it fresh:** decide how documents get re-embedded when they change.

### 2. Example data (for prompting, evaluation and finetuning)
*   **Clean it:** remove duplicates, low-quality text, personal data and harmful content.
*   **Collect real examples:** pairs of input and good output, taken from real usage where you can. They feed few-shot prompts, your eval set (Step 5) and finetuning if you get there.

---

## Step 4: Build the Model Layer

### 1. Pick the model
Choose on five things: **quality, speed, cost, context window and privacy**.

| Option | Good when | Watch out for |
| :--- | :--- | :--- |
| **Hosted API** | You're starting, or traffic is low or spiky | Per-token cost, data leaving the company, rate limits |
| **Self-hosted open model** | Traffic is high and steady, or data must stay in-house | You run the GPUs, scaling and upgrades |
| **Small model** | Simple, high-volume tasks (classify, extract, route) | Weaker on hard reasoning |
| **Large model** | Hard, rare requests | Slow and expensive at volume |

Many real systems use both: a small model for most requests and a large one for the hard ones (see routing in Step 6).

### 2. Design the prompt like code
*   Give clear instructions, then 5 or more examples that look like real inputs.
*   Ask for structured output (JSON) when another program reads the answer.
*   Give the model a way to say "I don't know" instead of guessing.
*   Keep each prompt to one job. Split a big task into a chain of small prompts.
*   Read the final assembled prompt yourself. Cut anything that doesn't help.

### 3. Adapt the model (only if Step 2 sent you here)
*   Start with **LoRA or QLoRA**: they train a small add-on instead of the whole model, so they're cheap and fast.
*   Large models are trained in three stages: **pretraining → supervised finetuning → alignment** (RLHF or DPO). You'll almost always start from a model that has done all three.

### 4. Choose how text is generated
*   **Greedy or low temperature:** predictable. Good for facts, code and extraction.
*   **Higher temperature or top-p sampling:** more varied. Good for creative writing.
*   **Beam search:** keeps several candidates and picks the most likely. Good for short completions like Smart Compose.

---

## Step 5: Evaluate
> **Note:** Build the eval set **before** you tune prompts. Without it, every change is a guess.

### 1. Build a golden set
Collect 50 to 200 real inputs with what a good answer looks like. Every prompt, model or retrieval change has to pass it before it ships.

### 2. Offline checks
| What to check | How |
| :--- | :--- |
| **Retrieval quality** | Did the right chunks come back? Recall@K, MRR, nDCG |
| **Faithfulness** | Is every claim in the answer supported by the retrieved text? |
| **Relevance** | Does the answer actually address the question? |
| **Format and rules** | Simple code checks: valid JSON, length, required fields, no banned content |
| **Safety** | Toxicity, bias, leaked personal data, resistance to jailbreak prompts |

### 3. Using an LLM as the judge
For open-ended answers, a strong LLM can grade outputs at scale. It has known biases, so:
*   **Position bias:** it favors the first answer. Swap the order and count a flip as a tie.
*   **Length bias:** it favors longer answers. Compare answers of similar length.
*   **Self bias:** it favors its own writing. Don't judge a model with itself.
*   Check the judge against human ratings on a sample before you trust it.

### 4. Humans and online metrics
*   **Human review:** for high-stakes outputs, have people grade a sample with a clear rubric. Asking "A or B?" is cheaper and more consistent than asking people to write answers.
*   **Online metrics:** thumbs up/down, answers accepted or edited, tasks finished, escalations to a human, cost per request, latency.

---

## Step 6: Serve: Latency, Cost and Failures

### 1. The request path
$$
\begin{gathered}
\text{User} \cr
\downarrow \cr
\text{Gateway (auth, rate limits, quotas)} \cr
\downarrow \cr
\text{Input guardrails} \cr
\downarrow \cr
\text{Cache check} \cr
\downarrow \text{ miss} \cr
\text{Retrieve} \rightarrow \text{Build prompt} \rightarrow \text{Route to model} \rightarrow \text{Generate} \cr
\downarrow \cr
\text{Output guardrails} \cr
\downarrow \cr
\text{Stream to user, log everything}
\end{gathered}
$$

### 2. Make it fast
*   **Stream tokens** so the user sees words right away. What users feel is the time to the first token.
*   **Set a latency budget** per stage: retrieval, reranking and generation each get a slice.
*   **Precompute** whatever doesn't depend on the request (embeddings, summaries).

### 3. Make it cheap
*   **Cache:** exact-match for repeated requests, and semantic caching for questions that mean the same thing. A semantic cache often catches 20 to 30% of FAQ-style traffic.
*   **Route:** send easy requests to a small model and hard ones to a large model. Most traffic is easy.
*   **Trim prompts:** fewer, better chunks beat a giant context. Extra, irrelevant text also makes answers worse.
*   **Batch** work that isn't urgent. Provider batch APIs are often around half price.
*   **Shrink self-hosted models:** quantization (FP16 → INT8 or lower) and distillation into a smaller student.

### 4. Plan for failure
Every arrow into a model gets three things: **a timeout, a fallback and a cost.**
*   Timeout or provider down → retry with backoff, switch provider, or serve a cached or simpler answer.
*   Rate limited → queue, back off, or degrade gracefully.
*   No good retrieval results → say so honestly instead of letting the model guess.

### 5. Release safely
Offline eval → shadow traffic → A/B test → gradual rollout, with a rollback trigger decided **before** launch.

---

## Step 7: Guard, Monitor and Improve
> **Note:** Even good systems make things up some of the time. Plan to catch it, not to never have it.

### 1. Guardrails
*   **On the way in:** block prompt injection ("ignore your instructions…"), strip personal data, keep system instructions separate from user text.
*   **On the way out:** check facts against the sources, filter toxic or unsafe content, validate the format.
*   **Agents:** stricter rules and human approval for anything that moves money or deletes data.

### 2. What to watch
*   **System:** P50/P95/P99 latency, errors, timeouts, GPU use, tokens per user, cost per day.
*   **Quality:** faithfulness scores on sampled traffic, guardrail block rate, retrieval hit rate, thumbs-down rate.
*   **Drift:** are users asking new kinds of questions? Did the documents change? Did the provider silently update the model?

### 3. Close the loop
Log inputs, outputs and what the user did next. Bad answers become new eval cases. Good ones become few-shot examples or finetuning data. This loop is what makes the system better every month.

---

## How to Use It in a 45-Minute Interview

| Step | Time | What to say out loud |
| :--- | :--- | :--- |
| 1. Requirements and numbers | ~5 min | At least four questions, then the token and cost math |
| 2. Approach | ~5 min | Where you land on the ladder, and why |
| 3. Data | ~5 min | Parsing, chunking, hybrid index, freshness |
| 4. Model layer | ~5 min | Model choice, prompt design, decoding |
| 5. Evaluation | ~5 min | Golden set, faithfulness, judge, online metrics |
| 6. Serving | ~12 min | Draw the request path; latency, cost, failures |
| 7. Guard and monitor | ~6 min | Three failure modes and how you'd catch each |

Leave a couple of minutes at the end to summarize the design in three sentences.

---

## Core Principles

1.  **Simplest rung first:** prompting before RAG, RAG before finetuning, workflow before agent.
2.  **Evals before tuning:** a golden set turns opinions into numbers.
3.  **Retrieval quality decides answer quality:** use hybrid search and keep chunks few and relevant.
4.  **Budget latency and cost per request:** stream, cache and route from the start.
5.  **Every model call can fail:** give each a timeout, a fallback and an honest "I don't know."
6.  **Guard both doors:** check what goes into the model and what comes out.
7.  **Feed production back in:** today's bad answers are tomorrow's test cases.

---

## Sources

*   [ByteByteGo: GenAI System Design Interview, Introduction and Overview](https://bytebytego.com/courses/genai-system-design-interview/introduction-and-overview)
*   [System Design Handbook: Generative AI System Design Interview](https://www.systemdesignhandbook.com/guides/generative-ai-system-design-interview/)
*   [DesignGurus: A Framework for AI Design Answers](https://www.designgurus.io/course-play/grokking-the-ai-system-design-interview/doc/a-framework-for-ai-design-answers)
*   [MyEngineeringPath: GenAI System Design Interview](https://myengineeringpath.dev/genai-engineer/system-design-interview/)
*   [Eugene Yan: Patterns for Building LLM-based Systems & Products](https://eugeneyan.com/writing/llm-patterns/)
*   [O'Reilly: What We Learned from a Year of Building with LLMs (Part I)](https://oreilly.com/radar/what-we-learned-from-a-year-of-building-with-llms-part-i/)
