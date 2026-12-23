---
level: Beginner
knows:
  - the agent loop and ReAct (Day 2)
  - Plan-and-Execute vs. ReAct
scenes: agents/03-goals-and-task-breakdown.scenes.json
---

# Day 3: Goals and Task Breakdown

## Concept

**A goal is not a plan. Something has to turn one into the other.**

### 1. Why Break a Goal Down

Give an agent a vague goal like "improve our onboarding flow" and it will either freeze (no clear first step) or invent a plan that ignores real constraints. Neither looks like an error. You just get a quietly wrong result.

Fix: split the goal into small subtasks you can check, *before* doing anything. A small step is easy to verify. One big vague step is not.

*Read more: the "Task Decomposition" section of [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) (Lilian Weng).*

### 2. Two Ways to Plan

This is [Day 2](02-the-agent-loop.md#3-picking-a-loop-pattern)'s ReAct vs. Plan-and-Execute choice, applied to planning.

**Single-pass:** write the whole plan first, then run it.

```
Goal: "Summarize this repo's open issues by severity"
Plan:
  1. List all open issues
  2. Classify each by severity
  3. Group and count by severity
  4. Write summary
```

Cheap and easy to review. Weak spot: if step 3 finds something unexpected, the plan doesn't change.

**Interleaved (plan, act, re-plan):** plan one or two steps, run them, look at the result, then plan the next bit. Nothing goes stale. It costs more (a planning call at almost every step), but it pays off when a tool returns something odd or one step turns out to be two.

*Read more: [Plan-and-Execute Agents](https://www.langchain.com/blog/planning-agents) (LangChain).*

### 3. Which One to Use

Ask: **how predictable are the steps?**

- Known in advance (a fixed checklist) → **single-pass**.
- Depends on what you find → **interleaved**.

Common middle ground: single-pass for the big phases, interleaved inside each phase.

### 4. Goal Drift

The longer an agent runs, the more tool results pile up, and the original goal (said once, long ago) gets buried. The agent starts following whatever the recent history suggests instead of the real goal. This is **goal drift**.

Fix: put the exact goal text in every prompt, not just the first one.

### 5. Check the Plan Before Trusting It

A plan comes from an LLM call, so it can come back broken: zero steps, 40 steps, or a "step" that isn't text. Same rule as Day 2's tool calls: **validate, retry a couple of times, then fall back** to something safe instead of looping forever.

```python
def decompose_goal(goal, max_subtasks, llm_call, max_retries=2):
    for _ in range(max_retries + 1):
        plan = llm_call(goal, max_subtasks)
        if (isinstance(plan, list)
                and 0 < len(plan) <= max_subtasks
                and all(isinstance(s, str) for s in plan)):
            return plan
    return [goal]  # retries used up: treat the whole goal as one step
```

Cap the retries and always keep a fallback so the agent never hangs. In real code, also log each rejected plan so you can see why.

### 6. Plans as a Graph, Not a List

A list assumes every step waits for the one before it. But "fetch revenue" and "fetch expenses" don't depend on each other, so they can run at the same time. Only "calculate profit" needs both. Model this as a **DAG** (a graph with arrows and no loops): each task has an `id` and a `depends_on` list.

A graph plan needs two checks a list didn't:

- **Dangling reference:** a task depends on an id that doesn't exist.
- **Cycle:** A depends on B and B depends on A, so nothing can ever run.

```python
def validate_plan(tasks: list[dict]) -> str | None:
    """tasks: [{"id": str, "depends_on": list[str]}, ...]"""
    ids = {t["id"] for t in tasks}
    for t in tasks:
        missing = [d for d in t["depends_on"] if d not in ids]
        if missing:
            return f"task {t['id']!r} depends on unknown task(s): {missing}"

    # Keep running whatever has all its dependencies done.
    # If we get stuck with tasks left over, there's a cycle.
    remaining = {t["id"]: set(t["depends_on"]) for t in tasks}
    done: set[str] = set()
    while remaining:
        ready = [tid for tid, deps in remaining.items() if deps <= done]
        if not ready:
            return f"cycle detected among: {sorted(remaining)}"
        for tid in ready:
            done.add(tid)
            del remaining[tid]
    return None
```

Once the plan passes both checks: run everything with no pending dependencies (in parallel if you can), and each time a task finishes, see what it unblocked.

### 7. LangGraph: A Ready-Made Graph Runner

You don't have to write that "run what's ready" loop yourself. **LangGraph** is a library built on this idea: your agent is a graph of **nodes** (one function per step), joined by **edges** (what runs next), sharing one **state** that every node reads and updates.

The revenue/expenses/profit example:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict, total=False):
    revenue: float
    expenses: float
    profit: float

def fetch_revenue(state):  return {"revenue": 120.0}
def fetch_expenses(state): return {"expenses": 80.0}
def calc_profit(state):    return {"profit": state["revenue"] - state["expenses"]}

g = StateGraph(State)
g.add_node("fetch_revenue", fetch_revenue)
g.add_node("fetch_expenses", fetch_expenses)
g.add_node("calc_profit", calc_profit)

g.add_edge(START, "fetch_revenue")    # both start together, so they run in parallel
g.add_edge(START, "fetch_expenses")
g.add_edge(["fetch_revenue", "fetch_expenses"], "calc_profit")  # waits for BOTH
g.add_edge("calc_profit", END)

g.compile().invoke({})  # {'revenue': 120.0, 'expenses': 80.0, 'profit': 40.0}
```

Compare with section 6: `depends_on` became edges, and "run what's ready" is handled for you.

Beyond running a DAG, it gives you:

- **Conditional edges:** a function reads the state and picks the next node. This is how you build loops (Day 2's ReAct cycle is "model → tool → back to model") and branches ("plan check failed → go back to the planner"). Loops are allowed on purpose, so you need a step limit instead of a cycle check.
- **Checkpointing:** state is saved after every node, so a crashed or paused run resumes where it stopped. This is what makes human approval steps (Day 22) practical.

**In industry,** teams like Klarna, Uber, LinkedIn and Replit have publicly described using it for support bots, code-migration agents, SQL assistants and coding agents. Those are LangChain's own case studies, so treat the numbers as vendor claims. The common thread is workflows that need retries, approval gates, resuming after failure, or several agents handing off. For a simple single-tool agent, a plain loop is enough.

*Read more:*
- *[LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) (official docs)*
- *[Is LangGraph used in production?](https://www.langchain.com/blog/is-langgraph-used-in-production) (LangChain)*
- *[Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic)*

## Interview Practice

**1.** A support lead tells your agent: "Find out why refunds jumped last month." What plan should it produce, and what would make you reject that plan before a single step runs?

<details>
<summary>Answer</summary>

**First, fix the goal.** "Jumped" compared to what? Which month, and refund count or refund value? If the request doesn't say, ask once, or write the assumption into the plan where a person can see it.

**A reasonable plan:**

| id | Task | Depends on |
|---|---|---|
| t1 | Pull last month's refunds | none |
| t2 | Pull the previous three months for a baseline | none |
| t3 | Pull order volume for the same months | none |
| t4 | Compare refund *rate*, split by product and reason | t1, t2, t3 |
| t5 | Read a sample of tickets from the biggest group | t4 |
| t6 | Write the finding, with numbers and example tickets | t5 |

t1–t3 don't depend on each other, so they can run in parallel.

**Reject the plan if:**

- **It can't finish.** A task depends on an id that doesn't exist, or two tasks wait on each other.
- **It needs something the agent lacks.** A named tool doesn't exist, or the agent has no permission to use it.
- **It can do harm.** This is an investigation, so any task that issues or cancels a refund is out.
- **It answers a different question.** Without t3, more orders could look like more refunds. Without t6, nobody gets an answer.
- **It's too big.** The step count or estimated tokens exceed the limit.

Send the exact reason back to the planner and let it try again, two or three times at most. Then ask the person. Fixing a plan costs one model call; fixing a finished wrong report costs trust.
</details>

**2.** Your agent moves a customer's delivery: check stock, pick a warehouse, book a courier, tell the customer. Would you fix all the steps at the start, or decide each step after seeing the last result?

<details>
<summary>Answer</summary>

**Fix the steps at the start** and you pay for one planning call, and unrelated lookups can run together. But if the chosen warehouse turns out to be empty, the plan still books a courier to collect from it.

**Decide as you go** and the agent sees the empty warehouse and picks another before booking. You pay for a planning call after most steps, and the steps have to wait for each other.

| | Fixed plan | Decide as you go |
|---|---|---|
| Planning calls | One | About one per step |
| Speed | Faster, some steps in parallel | Slower, one after another |
| When something changes | Carries on wrongly | Adjusts |

**What I'd build:** a mix. The four steps are always the same, so fix them. Check stock and courier slots in parallel first, since reading is harmless. Re-plan only if a check fails. Book the courier and message the customer last and in that order, because those two are hard to take back.

**The rule:** fix the plan when steps are predictable and easy to undo. Decide as you go when a result can change what the right next step is.
</details>

**3.** A nightly job re-indexes 40,000 help articles: fetch, clean, split, embed, publish. Some articles need translating first, and it crashed at 3 a.m. halfway through. Design it so the next run doesn't start again from zero.

<details>
<summary>Answer</summary>

**Store the plan as a graph, not a list.** Work in batches of articles. Each task records:

```
{
  id, batch_id, step,
  depends_on: [ids],
  run_if: optional condition,     # e.g. language != "en"
  status: pending | running | done | failed | skipped,
  attempts, output_ref            # where the result is stored, not the result itself
}
```

**The runner repeats one loop:** find pending tasks whose dependencies are finished, check `run_if`, run a limited number at once, save the new status, look again.

**The translation branch** is a task with `run_if`. For English articles it becomes `skipped`, and the next step treats skipped as finished.

**Surviving the crash:**
- Save every status change to a database *before* moving on.
- On restart, keep `done` tasks and set `running` ones back to `pending`, since nobody knows if they finished.
- That means a task may run twice, so make it safe to repeat: write chunks under a fixed id (article + version + chunk number) so a second write replaces the first.

**When a task fails:**
- *Timeout or rate limit:* wait and retry, a few times.
- *Bad article:* mark it failed, skip what depends on it, let every other batch continue.
- *Too many failures* (say over 2%): stop and alert someone. That's a broken system, not a bad article.

**Publish last, all at once.** Build a new index beside the live one and switch over only when the checks pass, so customers never search a half-built index. Finish with a report of what was done, failed and skipped.
</details>

**4.** Goal: "clean up our AWS spend." How would you decompose it, and when would you switch from single-pass to interleaved planning?

<details>
<summary>Answer</summary>

Start single-pass: list resources, pull cost data, flag idle/oversized ones. That part is predictable, so there's no need to re-plan after every step.

Switch to interleaved once you're about to *act* (delete a volume, resize an instance). Now each decision depends on what the last check found, and a wrong guess is costly. Read-only investigation → single-pass. Risky actions → interleaved.
</details>

**5.** Describe a case where goal drift made an agent "succeed" at the wrong thing. What one change fixes it?

<details>
<summary>Answer</summary>

Goal: "fix the bug causing checkout failures." Twenty steps in, the agent notices an unrelated but real issue and "fixes" that instead, since it's what's freshest in its context, then reports success. Nothing in the recent history was wrong; the original goal just got buried.

Fix: re-send the exact goal text in every prompt, not just the first one.
</details>
