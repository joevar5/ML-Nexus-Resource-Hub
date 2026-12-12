---
level: Intermediate
read: 3
eyebrow: GenAI Atlas · Track 3
hook: An agent is a loop, not a call. In 30 days you build one that's safe to ship.
highlight: safe to ship
art: pipeline
scenes: agents/agents-overview.scenes.json
knows:
  - what an LLM call is: prompt in, text out
  - enough Python to write a function and call an API
---

# Agents: 30-Day Agentic AI Interview Prep

**What this track is.** A 30-day path from "what is an agent?" to a capstone agent with tools, RAG, memory, evals, guardrails and tracing. One short lesson a day, about 45 minutes, built for AI engineering interviews.

**How to read this page.** The animation above follows the capstone agent as each phase adds a piece. Below it are the four phases and every day's lesson.

---

## 1. How the path works

<div class="course-map">
  <a class="course-phase" href="Phase%201%20-%20Agent%20Foundations/01-what-is-an-ai-agent.md">
    <span class="cp-num">Phase 1 · Days 1–5</span>
    <strong>Agent Foundations</strong>
    <span class="cp-desc">The loop, goals, state and the ways agents fail.</span>
    <span class="cp-tags">Agent loop · Task breakdown · State · Failure modes</span>
    <span class="cp-foot">5 lessons <em>Start here →</em></span>
  </a>
  <a class="course-phase" href="Phase%202%20-%20Tools%20and%20Execution/06-tool-calling-basics.md">
    <span class="cp-num">Phase 2 · Days 6–12</span>
    <strong>Tools and Execution</strong>
    <span class="cp-desc">Tool calling with schemas, errors, retries and structured output.</span>
    <span class="cp-tags">Tool calling · JSON Schema · Retries · Multi-step</span>
    <span class="cp-foot">6 lessons · 1 project <em>Open →</em></span>
  </a>
  <a class="course-phase" href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/13-rag-basics.md">
    <span class="cp-num">Phase 3 · Days 13–20</span>
    <strong>RAG, Memory and Evals</strong>
    <span class="cp-desc">Grounded answers with citations, memory across sessions, and evals.</span>
    <span class="cp-tags">RAG · Chunking · Citations · Memory · LLM-as-judge</span>
    <span class="cp-foot">7 lessons · 1 project <em>Open →</em></span>
  </a>
  <a class="course-phase" href="Phase%204%20-%20Production%20and%20Interview%20Practice/21-guardrails.md">
    <span class="cp-num">Phase 4 · Days 21–30</span>
    <strong>Production and Interviews</strong>
    <span class="cp-desc">Guardrails, human approval, tracing, cost, architecture and mock interviews.</span>
    <span class="cp-tags">Guardrails · HITL · Observability · Cost · Design questions</span>
    <span class="cp-foot">9 lessons · capstone <em>Open →</em></span>
  </a>
</div>

From Day 5 on, each lesson has four parts. Days 1–4 are shorter: an animation and the concept.

| Part | What you do |
|---|---|
| **Concept** | A short read. Days 1–6 open with a **Watch it** animation. |
| **Coding problem** | Build the idea in Python. No real APIs needed. |
| **Quiz** | A few questions to check you got it. |
| **Interview practice** | Answer it out loud the way you would in an interview. |

Days 12, 20 and 29 are projects that combine everything before them.

---

## 2. Phase 1: Agent Foundations (Days 1–5)

What an agent is, the loop, goals, state, and how agents fail.

<ol class="step-list">
  <li><a href="Phase%201%20-%20Agent%20Foundations/01-what-is-an-ai-agent.md"><b>Day 1: What is an AI Agent?</b><span>A plain LLM call is a vending machine. An agent remembers, checks its work and acts.</span><em>Watch it</em></a></li>
  <li><a href="Phase%201%20-%20Agent%20Foundations/02-the-agent-loop.md"><b>Day 2: The Agent Loop</b><span>Reason → act → observe → repeat, and when to stop.</span><em>Watch it</em></a></li>
  <li><a href="Phase%201%20-%20Agent%20Foundations/03-goals-and-task-breakdown.md"><b>Day 3: Goals and Task Breakdown</b><span>Turn a vague goal into concrete steps the loop can run.</span><em>Watch it</em></a></li>
  <li><a href="Phase%201%20-%20Agent%20Foundations/04-state-and-context.md"><b>Day 4: State and Context</b><span>The model forgets everything between calls. State is what you send back.</span><em>Watch it</em></a></li>
  <li><a href="Phase%201%20-%20Agent%20Foundations/05-agent-failure-modes.md"><b>Day 5: Agent Failure Modes</b><span>Looping, drift and runaway steps: the five ways agents fail.</span><em>Watch it</em></a></li>
</ol>

---

## 3. Phase 2: Tools and Execution (Days 6–12)

Give the loop tools, and handle every way a tool call goes wrong.

<ol class="step-list">
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/06-tool-calling-basics.md"><b>Day 6: Tool Calling Basics</b><span>Describe functions; the model replies with a call instead of text.</span><em>Watch it</em></a></li>
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/07-tool-schemas.md"><b>Day 7: Tool Schemas</b><span>JSON Schema: what the model actually reads about your tool.</span><em>Read + code</em></a></li>
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/08-tool-error-handling.md"><b>Day 8: Tool Error Handling</b><span>Return errors to the model as data, so a 500 doesn't crash the loop.</span><em>Read + code</em></a></li>
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/09-retries-and-fallbacks.md"><b>Day 9: Retries and Fallbacks</b><span>Backoff with jitter, retry limits and a fallback path.</span><em>Read + code</em></a></li>
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/10-structured-output.md"><b>Day 10: Structured Output</b><span>Make the model's reply parse every time.</span><em>Read + code</em></a></li>
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/11-multi-step-tool-use.md"><b>Day 11: Multi-Step Tool Use</b><span>Chain search → read → edit → test without losing the thread.</span><em>Read + code</em></a></li>
  <li><a href="Phase%202%20-%20Tools%20and%20Execution/12-mini-project-research-assistant.md"><b>Day 12: Mini Project — Research Assistant</b><span>Search, read and synthesize: Days 6–11 in one agent.</span><em>Project</em></a></li>
</ol>

---

## 4. Phase 3: RAG, Memory, and Evals (Days 13–20)

Ground answers in your data, remember users, and measure it all.

<ol class="step-list">
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/13-rag-basics.md"><b>Day 13: RAG Basics</b><span>Fetch your own text at question time: chunk, embed, retrieve, generate.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/14-chunking-and-retrieval-quality.md"><b>Day 14: Chunking and Retrieval Quality</b><span>Chunk size and overlap decide what the retriever can find.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/15-citations-and-grounded-answers.md"><b>Day 15: Citations and Grounded Answers</b><span>Every claim backed by a retrieved source, or not said.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/16-memory-in-agents.md"><b>Day 16: Memory in Agents</b><span>Episodic, semantic and procedural memory across sessions.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/17-short-term-vs-long-term-context.md"><b>Day 17: Short-Term vs. Long-Term Context</b><span>Inject only the memories that matter to this question.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/18-agent-evals.md"><b>Day 18: Agent Evals</b><span>Measure the agent repeatably: "the demo looked good" isn't a test.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/19-scoring-agent-behavior.md"><b>Day 19: Scoring Agent Behavior</b><span>Make an LLM judge trustworthy enough to rely on.</span><em>Read + code</em></a></li>
  <li><a href="Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/20-mini-project-support-agent-with-rag.md"><b>Day 20: Mini Project — Support Agent with RAG</b><span>Grounded answers, user memory and an eval suite: Days 13–19.</span><em>Project</em></a></li>
</ol>

---

## 5. Phase 4: Production and Interview Practice (Days 21–30)

Make it safe, observable and cheap, then practise the interview.

<ol class="step-list">
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/21-guardrails.md"><b>Day 21: Guardrails</b><span>Input, tool and output checks enforced outside the model.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/22-human-in-the-loop.md"><b>Day 22: Human-in-the-Loop</b><span>Pause for human approval on risky actions.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/23-observability.md"><b>Day 23: Observability</b><span>Trace every LLM and tool call so a failed run can be rebuilt.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/24-debugging-agents.md"><b>Day 24: Debugging Agents</b><span>Find the first wrong step from the trace alone.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/25-cost-and-latency.md"><b>Day 25: Cost and Latency</b><span>Where the tokens and seconds go, and the lever for each.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/26-agent-architecture.md"><b>Day 26: Agent Architecture</b><span>One agent with many tools, or several agents?</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/27-interview-design-questions.md"><b>Day 27: Interview Design Questions</b><span>A checklist for "design an agent that…" interview prompts.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/28-mixed-hard-problem.md"><b>Day 28: Mixed Hard Problem</b><span>The agent reset the wrong user's password. Debug it from traces.</span><em>Read + code</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/29-capstone-project.md"><b>Day 29: Capstone Project</b><span>A reading-list agent with tools, RAG, memory, evals, guardrails and traces.</span><em>Capstone</em></a></li>
  <li><a href="Phase%204%20-%20Production%20and%20Interview%20Practice/30-final-review.md"><b>Day 30: Final Review</b><span>The one core idea of each phase, from memory.</span><em>Read + code</em></a></li>
</ol>

---

## 6. Project Arena: Agent Orchestration System

Most agent projects are one agent in a demo. This one is a multi-agent system: a supervisor that delegates, real memory, and escalation to a human. You build it as a game.

<ol class="step-list">
  <li><a href="Project%20Arena/agent-orchestration-arena.md"><b>Agent Orchestration System</b><span>LangGraph supervisor · OpenAI + Anthropic · Postgres + ChromaDB · Redis + Celery · Streamlit approvals. 6 levels.</span><em>Arena</em></a></li>
</ol>

---

## 7. Where to start

- **New to agents?** Start at [Day 1](Phase%201%20-%20Agent%20Foundations/01-what-is-an-ai-agent.md) and do one day at a time.
- **Already built a tool-calling loop?** Take the Day 5 and Day 11 quizzes. If they're easy, jump to [Phase 3](Phase%203%20-%20RAG%2C%20Memory%2C%20and%20Evals/13-rag-basics.md).
- **Interview this week?** Do [Day 27](Phase%204%20-%20Production%20and%20Interview%20Practice/27-interview-design-questions.md), [Day 28](Phase%204%20-%20Production%20and%20Interview%20Practice/28-mixed-hard-problem.md) and [Day 30](Phase%204%20-%20Production%20and%20Interview%20Practice/30-final-review.md) first, then fill gaps.
