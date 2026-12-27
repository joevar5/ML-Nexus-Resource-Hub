---
level: Intermediate
knows:
  - workflow shapes and the check loop (Days 11a and 11b)
  - tracing and cost (Days 23 and 25)
scenes: agents/26-agent-architecture.scenes.json
---

# Day 26: Agent Architecture

> **Start with one agent. Add a second when the work splits into jobs you'd give to different people.**

## Concept

Your support agent now has 20 tools. It picks the wrong one more often, and its prompt is three pages long. Someone suggests splitting it into several agents. Should you?

### 1. One agent or several?

**One agent, many tools** is easier to build and debug. There's one loop and one trace to read (Day 23). It weakens when tools start to look alike (Day 7) and the long prompt buries the rule that matters.

**Several agents** each get a short prompt and a few tools, so each one picks well. The new problem is the hand-off: anything one agent forgets to pass on is lost.

```
One agent:               Several agents:
                              supervisor
  [agent + 20 tools]       /      |       \
                     research   writer   reviewer
                    (3 tools) (2 tools)  (2 tools)
```

**The rule: split by role, not by tool count.** Research, writing and review are different jobs, and a human team would separate them too. Fifteen tools that all look up data are one job, so splitting them adds hand-offs and fixes nothing.

### 2. What it costs

Anthropic measured its own systems: an agent used about **4 times** the tokens of a normal chat, and a multi-agent system about **15 times** ([source](https://www.anthropic.com/engineering/multi-agent-research-system)). They found it worth paying for wide research, where many searches run side by side. It fitted poorly when every agent needed the same context or had to wait for the others.

So before splitting, try the cheaper fixes: clearer tool descriptions, a router (Day 11a), or loading only the tools this request needs.

### 3. Four ways agents work together

| Shape | How it works | Good for | Watch out for |
|---|---|---|---|
| **Supervisor** | One agent gives out the work and combines the results | Research, reports | The supervisor repeating a worker's mistake as fact |
| **Handoff** | One agent passes the whole conversation to another | Support chats: triage, then billing | Two agents passing a customer back and forth |
| **Shared board** | Agents read and update one shared record | Long jobs with many small parts | Two agents changing the same item |
| **Debate** | Agents answer separately, then a judge decides | Rare, expensive decisions | Paying several times for the same opinion |

If you're unsure, choose the supervisor. Every result returns to one place, so it's the easiest to trace and to stop.

### 4. A worker is just a tool

The simplest supervisor treats each worker as a tool (Day 6). It calls `research(brief)`, the worker runs its own loop, and only the final result comes back. The worker's 30 searches never fill the supervisor's context. That is often the real reason to split.

But a worker sees only its brief. "Look into the refund issue" leaves it guessing. A good brief has four parts:

```python
brief = {
    "goal": "Find why refunds rose in November",
    "context": "Baseline is the August to October average. Ignore gift cards.",
    "limits": "Read-only. At most 10 searches.",
    "return": "Top 3 causes, each with a number and the ticket ids behind it",
}
```

Asking for ticket ids matters. A cause with evidence can be checked. A cause without it becomes a "fact" as soon as the supervisor repeats it.

### 5. Pick the simplest one that works

Go down the list and stop at the first line that fits.

| If... | Build | Learned on |
|---|---|---|
| one prompt does the job | A single call | Day 1 |
| the steps never change | A chain | Day 11a |
| there are a few kinds of request | A router | Day 11a |
| the steps depend on what you find | One agent with tools | Day 2 |
| the whole job can be planned up front | Plan, then run | Day 3 |
| the work splits into separate roles, and is worth the cost | A supervisor with workers | Today |

Two extras can be added to any line: **check and revise** (Day 11b) when quality matters and can be tested, and **human approval** (Day 22) when a mistake can't be undone.

### 6. Names you may hear in an interview

You don't need to build these, only to know what each one trades.

- **[ReWOO](https://arxiv.org/abs/2305.18323):** plan every tool call at the start, run them all, then answer. Fewer model calls, but it can't react to a surprise.
- **[CodeAct](https://arxiv.org/abs/2402.01030):** the agent writes one program that calls many tools, instead of asking for them one at a time. Fewer steps, but you need a real sandbox (Day 29).
- **[Tree of Thoughts](https://arxiv.org/abs/2305.10601):** try several next steps, score them, and follow the best. Useful for puzzles and planning, and expensive for everything else.

### Remember This

- Split by role, not by tool count.
- Workers see only their brief, so write a full one and ask for evidence.
- The simplest design that passes your evals wins.

## Coding Problem

Write `should_split_agent(tool_descriptions: list[str], similarity_fn) -> bool` where `similarity_fn(desc_a, desc_b) -> float` scores how related two tool purposes are (mocked). Return `True` (recommend splitting into specialists) if the tools cluster into 2+ groups with low average cross-group similarity but high average within-group similarity — implement a simple version: compute all pairwise similarities, and return `True` if the minimum pairwise similarity is below a threshold `0.3` while at least one pair scores above `0.7` (evidence of genuinely disjoint sub-groups, not just noisy uniform similarity).

## Quiz

### Question 1: When to Split

**A single agent has 15 tools, all of which query different internal data sources but serve the same underlying purpose (answering data questions). Should this be split into multiple specialized agents?**

A) Yes, always split once tool count exceeds 10
B) Not necessarily — splitting is justified by role incoherence (genuinely distinct purposes), not tool count alone; 15 tools serving one coherent role don't automatically benefit from splitting and the split would add coordination overhead without a clear accuracy gain
C) No system should ever have more than one agent
D) Splitting is required whenever more than 5 tools exist

**Answer**: B

**Explanation**: The decision rule is about whether tool sets serve genuinely distinct purposes that a human team would also separate, not raw tool count. 15 tools all doing "query a data source" are still one coherent role — splitting adds hand-off complexity without addressing an actual tool-selection confusion problem.

### Question 2: The Cost of Multi-Agent Systems

**What new failure surface does a multi-agent architecture introduce that a single-agent system doesn't have?**

A) Multi-agent systems eliminate all failure modes present in single agents
B) Coordination/hand-off between agents becomes its own source of error — information can be lost, misrepresented, or misinterpreted at the boundary between two agents, similar to compounding errors but occurring between agents rather than within one
C) Multi-agent systems cannot use tools at all
D) There is no additional failure surface — multi-agent systems are strictly safer

**Answer**: B

**Explanation**: Splitting into specialists trades one risk (tool-selection confusion in a large single agent) for another (hand-off errors between agents) — the orchestrator or downstream agent can misinterpret or lose information passed from an upstream specialist, a new failure mode specific to the multi-agent structure.

### Question 3: Sub-Agents as Tools

**What's the main practical benefit of treating a specialist agent as a "tool" called by an orchestrator, versus having all agents share one flat conversation?**

A) It makes the system use fewer LLM calls overall
B) It bounds each specialist's context to its own subtask — the orchestrator only sees the specialist's final result, not its full internal working history, preventing unbounded context accumulation across the whole multi-agent system
C) It removes the need for any tool schemas
D) It has no real benefit over a flat shared conversation

**Answer**: B

**Explanation**: If every agent's full internal reasoning were shared in one conversation, context would grow even faster than in a single agent (Day 25's cost concern, multiplied). Treating specialists as callable tools that return only a final result keeps each agent's context scoped to its own subtask.

## Interview Practice

**1.** You're asked to design a multi-agent system for automated code review (style, security, and test-coverage checks). Walk through whether this should be one agent with three tool categories or three specialist agents, and defend your choice using the decision rule from this lesson.

**2.** A team splits a single-agent system into 5 specialist agents expecting better accuracy, but overall task success rate drops. Walk through the likely causes, focused on the coordination layer specifically.

**3.** Describe a concrete failure you'd expect at the hand-off boundary between a research agent and a writing agent, and the specific check you'd add to catch it before it reaches the user.
