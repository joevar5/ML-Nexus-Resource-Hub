---
level: Intermediate
knows:
  - the agent loop and the scratchpad (Day 2)
  - what a context window and tokens are
scenes: agents/04-state-and-context.scenes.json
---

# Day 4: State and Context

> **The model only knows what's in the prompt right now. Nothing else.**

Almost everything in this lesson follows from that one sentence. An agent that runs for many steps has to carry its own memory around, decide what's worth keeping, and fetch back what it has forgotten. This lesson walks through how to do that well.

## What you'll be able to do

- Say what an agent forgets between calls, and what you must send back.
- Carry the goal and key facts through a long task without filling the window.
- Spot when "keep the newest messages" will lose something important.
- Decide when a small state object beats a full transcript.
- Choose between short-term, long-term and retrieved memory, and keep long-term memory clean.

## Concept

### 1. The model remembers nothing

Picture an agent halfway through a task. You ask it to do step 5, and it has no idea what happened in steps 1 to 4. That's not a bug; it's how language models work.

An agent's **state** is everything it knows at a given step: the original goal, the tool-call history, results so far, and any outside state it's tracking (a file it's editing, a ticket it's updating). The model itself is **stateless**: each call starts from a blank slate.

So the agent has to re-write all of its state into the prompt, every single time. If it isn't in the prompt, the model can't know it. The downside is obvious: every step adds more, so the prompt only ever grows.

### 2. The window has a ceiling

Left alone, the prompt grows until it no longer fits, and it gets slow and expensive long before that. State size is capped by the context window, and cost and speed scale with how much you send. "Just use a bigger window" doesn't solve it. A larger window means:

- **Attention dilution** — more noise for the model to sift through.
- **Higher latency** — more tokens to process.
- **Higher cost** — you pay per token.

A smart 4K context usually beats a noisy 128K one. The goal is the **minimal sufficient context**: the least text that still lets the agent decide correctly.

The practical answer is to treat the window as a scarce resource and decide deliberately what stays, what gets compressed, and what gets dropped. Dropping is where it gets risky, because you might drop the one thing that mattered. That's what the next section is about.

### 3. Choose how to represent state

There are four common ways to decide what the prompt carries. None of them is best everywhere; each is a trade-off.

- **Full transcript** — append everything, word for word.
  - *Good for:* short tasks that finish well inside the window; nothing is ever lost.
  - *Breaks when:* the task runs long. Cost and latency grow every step, and you eventually hit the context limit.
- **Sliding window** — the simplest bounded version: pin the system prompt so it's never evicted, then keep only as many of the most recent messages as fit in the token budget, dropping the oldest ones once it's full. No compression, no memory of what got dropped — just a hard, predictable cutoff.
  - *Good for:* chat-style tasks where only the last few turns matter; cheap, no extra model calls.
  - *Breaks when:* something important is old. The original goal or an early constraint scrolls off and the agent forgets it. Fix by pinning the goal alongside the system prompt.
- **Structured state object** — keep a separate data structure (`{files_edited: [...], tests_passing: bool, remaining_todos: [...]}`) and only render a short summary of it into the prompt, not the raw history. More work to build, but scales to long tasks.
  - *Good for:* tasks with a small, known set of fields that matter, like a coding agent tracking files and tests.
  - *Breaks when:* something important doesn't fit the schema, because anything you didn't define a field for is lost.
- **Rolling summary + recent window** — summarize everything older than the last K steps into one short paragraph, keep the last K steps word for word. Unlike a sliding window, nothing is silently lost — it's compressed instead of dropped.
  - *Good for:* open-ended, long-running tasks (research, support threads) where you can't predict what will matter.
  - *Breaks when:* the summary drops or distorts a detail the agent needs later. It also costs an extra model call each time you re-summarize.

In practice these combine: a structured object for the facts you know matter, plus a rolling summary and recent window for everything else.

The sliding window and the rolling summary are the two you'll build most often, and both are easy to get subtly wrong, so the next two sections walk through working code.

### 4. Code: sliding window

Think of a shelf with limited space. A few books are fixed in place. The rest of the shelf holds the newest arrivals, and when space runs out, the oldest ones go.

In code, work backwards from the newest message and stop at the first one that doesn't fit:

```python
def recent_window(messages, budget, size_of):
    """Returns (kept, dropped). Pinned messages always stay; the rest are newest first."""
    pinned = [m for m in messages if m.get("pinned")]
    others = [m for m in messages if not m.get("pinned")]

    room = budget - sum(size_of(m["text"]) for m in pinned)
    if room < 0:
        raise ValueError("The pinned messages alone are over budget")

    start = len(others)
    while start > 0 and size_of(others[start - 1]["text"]) <= room:
        start -= 1
        room -= size_of(others[start]["text"])

    return pinned + others[start:], others[:start]
```

Three choices here are deliberate:

- **It stops at the first message that doesn't fit.** Skipping that one and squeezing in an older, shorter message would leave a hole in the conversation, such as an answer with no question.
- **It complains if the pinned messages are too big.** Quietly dropping your instructions would be much harder to notice.
- **It returns what it dropped.** On its own, a sliding window forgets those messages completely. The next section uses them.

### 5. Code: rolling summary

Now do something useful with the dropped messages: ask a model to shorten them into a note, and put the note where they used to be.

```python
def window_with_note(messages, budget, size_of, summarise, note_room):
    """Like recent_window, but the dropped messages leave a short note behind."""
    if sum(size_of(m["text"]) for m in messages) <= budget:
        return messages                          # everything fits, so pay for nothing

    kept, dropped = recent_window(messages, budget - note_room, size_of)
    if not dropped:
        return kept

    note = "Earlier in this conversation: " + summarise(dropped)
    if size_of(note) > note_room:
        raise ValueError("The summary is too long. Ask for a shorter one")

    first_recent = sum(1 for m in kept if m.get("pinned"))
    return kept[:first_recent] + [{"text": note}] + kept[first_recent:]
```

The note gets its space reserved *before* the window is filled. Otherwise you'd fill the budget, add the note and go over.

Tell the summariser what to protect: names, numbers, decisions and anything the user ruled out. "The user discussed delivery options" is short and useless. "Order 4821, wants a refund, refused store credit" is just as short and keeps the facts.

In a real agent, save the note and update it as more messages drop off, so you don't summarise the same old messages again on every step.

Both strategies only manage the conversation itself. Neither one notices when the *outside world* changes, which brings us to stale context.

### 6. Don't trust your own copy (stale context)

Here's a quieter failure: the agent acts on data that was true ten steps ago but isn't anymore. If something outside changes — a file gets edited by someone else, an API's data updates — but the agent's in-context copy isn't refreshed, it keeps reasoning over data that's no longer true. This is **stale context**.

The rule is simple: re-fetch ground truth for anything you're about to act on, and don't trust your own cached copy of it. That protects one action at a time. It doesn't help with a bigger problem: facts the agent will need later that have already fallen out of the window.

### 7. Move durable facts outside the window (short-term vs. long-term memory)

Say the user mentioned their preferred region on turn 3. By turn 80 it's gone from the window, and tomorrow's new conversation never had it at all.

Think about how you work through a busy day. You hold a few things in your head right now: what you're doing, what someone just said, the number you need to type in. That's your working memory, and it clears out fast. Then there's what you *know*: your friend's birthday, where you parked, how you like your coffee. That sticks around for years. Agents need the same split, for the same reason: you can't carry everything in your head all the time.

**Short-term memory** is everything inside the context window: the sliding window, the rolling summary, the scratchpad from [Day 2](02-the-agent-loop.md#5-designing-the-scratchpad). It's what the agent is "thinking about" right now. It's fast and always visible to the model, but it's small, and it vanishes the moment the conversation ends. It exists to help finish *this* task.

> *Example:* the agent is booking a flight. "The user wants Tuesday morning, and I've already checked two airlines" is short-term. Once the booking is done, nobody needs it again.

**Long-term memory** is stored *outside* the context window, in an external index or database. It holds durable facts that should survive across sessions: a user's preferences, credentials, project config. The model can't see it by default. It only shows up in the prompt when the agent goes and fetches it (section 8). It's slower to reach and needs upkeep (section 10), but it never falls off the end of a window.

> *Example:* "this user always wants an aisle seat" is long-term. Tomorrow, in a brand-new conversation, the agent should still know it.

**Episodic memory** is a *subtype* of long-term memory, not a separate storage system, and interviewers like asking about it. Instead of stable facts, it stores *things that happened*: "last Tuesday the deploy failed because the config file was missing." Each entry is tied to what happened and when, so the agent can learn from past experience: "this exact error showed up before, and here's what fixed it." What makes it "episodic" is the *kind of content*, not where it's kept: an episode can sit in a relational database, a document store, or a vector database, the same as any other long-term fact.

| | Short-term | Long-term: facts | Long-term: episodic |
|---|---|---|---|
| Holds | Current task state | Stable facts | Past events and outcomes |
| Lives in | The context window | Any external store (relational DB, document store, vector DB) | Same options as facts |
| Survives the session? | No | Yes | Yes |
| Typical example | Last few steps, scratchpad | "Prefers aisle seats" | "Deploy failed on Tuesday, fixed by X" |

**How to decide where something goes.** Ask one question: *would I be annoyed if the agent forgot this tomorrow?* If yes, it's long-term (or episodic, if it's an event). If it only matters until the task is done, it's short-term. It's about **lifespan, not importance**. A critical detail for the current task can still be short-term, and a minor preference can still be worth keeping forever.

Of course, a fact stored outside the window is only useful if the agent can get the *right* one back in when it needs it.

### 8. Get the right fact back (query-based retrieval)

Every strategy so far, the sliding window and the rolling summary, decides what to keep by **recency**: newest in, oldest out. That works for "what just happened," but it breaks the moment the most relevant fact isn't the most recent one. Go back to the region the user mentioned on turn 3. By turn 80 a recency-based window dropped it long ago, even though it's exactly what the agent needs to pick the right server.

It's like a desk that only holds the last ten papers you touched. Anything older goes in the bin, however important. **Query-based retrieval** swaps the desk for a filing cabinet with a search function: nothing is thrown away, and you pull out the right folder when you need it.

**How it works, step by step** (this is the semantic-search version, the most common one; see the four approaches below for the others):

1. **Store.** As facts come up ("deploys to eu-west-1", "prefers Python"), save each one in an external store, usually as an embedding (a vector that captures its meaning) plus the original text.
2. **Query.** When the agent hits a step that needs context, it turns the current question into an embedding too: "which region should I deploy to?"
3. **Match.** The store returns the top few facts closest in *meaning* to the query, so "deploys to eu-west-1" matches even though the words differ. This is semantic similarity.
4. **Inject.** Only those few facts go into the prompt, in the "retrieved" tier from section 9. Everything else stays in the store, costing no tokens.

**Why this beats recency:** a fact's relevance has nothing to do with when it was said. Retrieval lets turn 3 compete with turn 79 on merit, and only what's relevant spends your token budget.

**Retrieval isn't limited to vector databases.** Query-based retrieval is the overall strategy; semantic search is just one way to implement it. There are four common approaches:

1. **Keyword retrieval.** Search for exact words or phrases. *Example:* search for `eu-west-1` in incident records. Best when exact names, error codes, IDs or configuration keys matter.
2. **Semantic retrieval.** Search by meaning using embeddings and vector similarity. *Example:* "live application location" retrieves "production deployment region." Best when the query and the stored text use different wording.
3. **Metadata filtering.** Filter by structured attributes such as user ID, project, environment or timestamp. *Example:* search only incidents where `project=payments` and `environment=production`. Best for narrowing the search to the right entity or scope.
4. **Hybrid retrieval.** Combine keyword search, semantic similarity and metadata constraints. *Example:* find records similar to `ImagePullBackOff`, but only for the payments service in production. Best for many real-world agent systems where both exact matches and semantic meaning matter.

For production systems, hybrid retrieval is often a strong starting point when queries mix natural language with technical identifiers. The best choice depends on your data, query patterns and evaluation results.

**What can go wrong:**

- **Wrong matches.** Similarity isn't truth. A fact that sounds related but isn't can get pulled in and mislead the model, so keep the top-k small.
- **Missed matches.** If the query is vague or worded very differently from how the fact was stored, the right fact never surfaces.
- **Polluted store.** Retrieval is only as good as what's stored. Stale or duplicate facts get retrieved just as readily as good ones, which is why section 10 matters.

Retrieval doesn't replace the window. The window still holds the last few turns, and retrieval handles "what do we know that's relevant to this step, from anywhere in the past."

With retrieval in place, the prompt now has several sources competing for space: the system prompt, pinned facts, history, a summary and retrieved facts. If they all share one budget, whichever is biggest wins.

### 9. Give each source its own budget (tiered token budgeting)

Sections 4 and 5 used one budget for everything. That works until one source gets greedy. A search returns ten long documents, and suddenly there's no space for the message the user just sent.

It's like a household budget. If rent, food and fun all come from one pile, one expensive weekend can eat the rent. So divide it up first. The shares below are a starting point, not a rule:

| Tier | Share | What goes in it | If it's too big |
|---|---|---|---|
| **System** | 20% | Your instructions | Stop with an error |
| **Pinned** | 5% | Facts that must survive, like the goal | Stop with an error |
| **Summary** | 15% | The note about older messages | Leave it out and shorten it |
| **Retrieved** | 10% | Facts fetched for this step (section 8) | Keep the best matches |
| **Recent** | 50% | The latest messages, word for word | Keep the newest |

```python
SHARES = {"system": 0.20, "pinned": 0.05, "summary": 0.15, "retrieved": 0.10, "recent": 0.50}
MUST_FIT = {"system", "pinned"}


def take_while_fits(texts, room, size_of):
    taken = []
    for text in texts:
        if size_of(text) > room:
            break
        taken.append(text)
        room -= size_of(text)
    return taken


def build_prompt(sources, budget, size_of):
    """sources maps each tier to a list of texts.
    'retrieved' is ordered best match first; 'recent' is ordered oldest first."""
    prompt = []
    for tier, share in SHARES.items():
        texts = sources.get(tier, [])
        newest_first = tier == "recent"
        taken = take_while_fits(texts[::-1] if newest_first else texts, budget * share, size_of)
        if tier in MUST_FIT and len(taken) < len(texts):
            raise ValueError(f"The {tier} tier doesn't fit in its share")
        prompt += taken[::-1] if newest_first else taken
    return prompt
```

Now ten long documents can only fight each other for the retrieved 10%. They can't touch the instructions or the user's last message.

**What stays, what shrinks, what goes:**

- **Stays in context** — the system prompt (always), recent turns verbatim, pinned facts, and active tool results until the agent has consumed them.
- **Gets summarized** — old turns, compressed into a single summary message.
- **Gets retrieved** — facts fetched from the external store on demand. Summary and retrieved facts compete for the same token budget, so keep both concise.
- **Eviction order** — when you must cut, drop completed tool results and irrelevant turns first; never evict pinned items or the system prompt.

One weak spot remains: the retrieved tier is only as good as the long-term store behind it, and so far nothing checks what goes into that store.

### 10. Keep long-term memory clean (memory pollution)

A customer says, "Ugh, just send it to my office this time." The agent saves *"delivers to office."* Three months later, a birthday present goes to an empty building.

That's **memory pollution**: the store fills up with things that were never true, used to be true, or only applied once. It's worse than forgetting, because the agent is now confidently wrong, and every future conversation starts from the bad fact.

Keep it clean at both ends.

**Be strict about what goes in.** Before saving, ask three questions:

1. *Who says so?* Save it if the user confirmed it or a tool verified it. Don't save the agent's own guess.
2. *Will it matter next time?* "This time" and "today" are signs that it won't.
3. *Do we already have it?* If so, update that entry. Two versions of the same fact is how an agent ends up contradicting itself.

**Let old facts expire.** Give each one a date after which it's no longer trusted, often called a time-to-live, or **TTL**. If the fact is confirmed again, the date moves forward. Pick the length to match how fast it changes: a home address might last a year, and a delivery preference a few months.

```python
from datetime import datetime, timedelta

BELIEVABLE = {"user_confirmed", "tool_verified"}


class FactBook:
    def __init__(self):
        self._facts = {}                         # name -> (value, trusted until)

    def remember(self, name, value, learned_from, now, trust_for=timedelta(days=90)):
        if learned_from not in BELIEVABLE:
            return "ignored"
        before = self.recall(name, now)
        self._facts[name] = (value, now + trust_for)
        if before is None:
            return "new"
        return "confirmed" if before == value else "changed"

    def recall(self, name, now):
        value, trusted_until = self._facts.get(name, (None, now))
        return value if now < trusted_until else None

    def forget_old(self, now):
        fresh = {name: fact for name, fact in self._facts.items() if now < fact[1]}
        removed = len(self._facts) - len(fresh)
        self._facts = fresh
        return removed
```

There's one entry per name, so a new value replaces the old one and never sits beside it. The time is passed in as `now` so you can test "three months later" without waiting.

`"changed"` deserves attention. If a customer's address changes, that's normal. If it changes twice a day, something is writing bad facts, and you want to see that in your logs.

This is section 6's lesson again, applied to storage: a fact being true once doesn't make it true now.

### 11. Putting it together

**Decision guide.** Start from your task and add layers only when the previous layer fails.

| If your task... | Use | Because |
|---|---|---|
| Is short and fits easily | Full transcript | Nothing to lose, nothing to build |
| Is chat-like, recent turns matter most | Sliding window, with the goal pinned | Cheap and predictable |
| Has a few well-defined fields that matter | Structured state object | Exact, compact, scales to long tasks |
| Is long and open-ended | Rolling summary + recent window | Compresses instead of dropping |
| Needs facts from long ago or from past sessions | Long-term store + query-based retrieval | Relevance beats recency |
| Mixes several of the above | Tiered token budget | Each source gets a guaranteed slice |
| Writes to a long-term store | Write policy + TTL eviction | Keeps the store trustworthy |
| Acts on data that can change | Re-fetch before acting | Avoids stale context |

**Key ideas:** sliding window · system pinning · summarization layer · tiered budgeting · query-based retrieval · TTL eviction · memory write policy (classify ephemeral vs. persistent *before* storing; persistent facts need a source of truth and an expiry timestamp).

**Practice:** Take section 4's code and break it on purpose. Feed it a 30-message chat where message 2 holds the order number, and print what's left at message 30. Then pin that fact, and run it again.

*Further reading: [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (Anthropic) — the note-taking/scratchpad pattern from [Day 2](02-the-agent-loop.md#5-designing-the-scratchpad), and managing context as a finite resource.*

## Interview Practice

**1.** Why does an agent need to re-send its state on every single LLM call, instead of the model just "remembering" the last call?

<details>
<summary>Answer</summary>

LLM calls are stateless by default — the model has no memory of a previous call unless that information is physically present in the current prompt. So the goal, the history, and any intermediate results all have to be re-serialized into every single call, or the model has no way to know about them.
</details>

**2.** A junior engineer says "just make the context window bigger and we never have to worry about state management." What problems does that not solve?

<details>
<summary>Answer</summary>

Three problems remain even with a huge context window: cost and latency still scale with how much you send, since every token costs money and time regardless of the limit. Stale context is still possible — a bigger window doesn't refresh data that changed outside the conversation. And model attention still degrades over a very long, noisy context, even if it technically fits — more tokens isn't the same as more useful signal.
</details>

**3.** Why might tiered token budgeting beat a single shared budget (sliding window or rolling summary) for an agent that also uses retrieval?

<details>
<summary>Answer</summary>

With one shared budget, a burst of retrieved facts can crowd out whatever's left — including things that should never be dropped, like a pinned user preference or the system prompt. Splitting the budget into fixed tiers (system, pinned, recent, summary, retrieved) means each type has its own guaranteed slice, so retrieval volume in one tier can never starve another tier of its space.
</details>

**4.** What is memory pollution, and what two mechanisms prevent it?

<details>
<summary>Answer</summary>

Memory pollution is when a long-term memory store fills up with facts that are wrong, stale, or duplicated — for example, treating a single offhand remark as a confirmed preference, or never updating a fact after it changes. Two guards fix it: a write policy that only accepts facts from trusted sources and checks for near-duplicates before storing (refresh instead of re-write), and TTL eviction, where every fact expires and gets swept out automatically instead of sitting there indefinitely.
</details>

**5.** Your support agent keeps only the newest messages that fit in its budget. It works in every demo, then fails on long chats. What is going wrong, and what would you change first?

<details>
<summary>Answer</summary>

Demos are short, so nothing ever gets dropped. In a long chat the oldest messages go first, and those usually hold the most important facts: the order number, the actual complaint, "I'm allergic to nuts."

The approach decides by **age**, not **importance**. That's why it's cheap and predictable, and also why it fails.

**Change first:** pin the few facts that must survive (goal, order number, hard constraints) next to the system prompt, outside the part that gets trimmed. It's a small change and needs no extra model call.

**Change next, if chats are still losing detail:** replace the dropped messages with a running summary. That costs an extra model call now and then, and the summary can lose details, so keep the pinned facts as well.
</details>

**6.** A customer writes "Cancel the blue jacket, keep the shoes." Eleven messages later the agent asks, "Which item would you like to cancel?" You have the full trace. How do you find the cause, and how do you stop it happening again?

<details>
<summary>Answer</summary>

**Find the cause.** Open the exact prompt sent for message 11 and look for the original request.

- **It's missing:** the agent's context code dropped it. The model never had a chance.
- **It's there:** the context is fine, and the problem is the model or the prompt. Pinning won't help.

Don't guess between the two; the fixes are different.

**If it was dropped, either of these works:**
1. Keep a small state object, such as `{cancel: ["blue jacket"], keep: ["shoes"], status: "awaiting confirmation"}`, and put it in every prompt.
2. Pin the customer's original request word for word so trimming can't touch it.

I'd choose the first here, because it also records what has already been done, so the jacket isn't cancelled twice.

**Stop it coming back:** turn this chat into a test. Replay it with enough extra messages to force trimming, and check the agent still knows which item to cancel.
</details>

**7.** You run three agents: a store FAQ bot, a research agent that reads for an hour, and an agent that fills in insurance claims. Choose how each one should manage its context, and say how each choice could fail.

<details>
<summary>Answer</summary>

| Agent | Choice | Why | How it fails |
|---|---|---|---|
| FAQ bot | Newest messages only | Chats are short and the last question matters most | The customer refers to something from much earlier |
| Research agent | Running summary + recent messages | Too much text to keep, and no fixed list of fields | The summary drops a number or its source |
| Claims agent | Structured state | A claim has known fields: date, policy, amount | Something important has no field for it |

**Reduce each risk:** pin the FAQ customer's order number; save the research agent's sources outside the summary, word for word; give the claims form a free-text `notes` field.

**If one system had to serve all three:** send the full history while it fits. Past roughly 60–70% of the budget, start trimming: use structured state if the task has a known form, otherwise a summary plus recent messages. Whatever happens, never trim the goal.
</details>

**8.** A travel agent app remembers three things: the dates being discussed right now, that the user is vegetarian, and that last year's hotel was too noisy. Which kind of memory is each, and what would go wrong if you mixed them up?

<details>
<summary>Answer</summary>

- **The dates** are short-term. They matter until the trip is booked. Save them permanently and the next trip starts with the wrong dates.
- **Vegetarian** is a long-term fact. Leave it only in the conversation and the user has to repeat it every time.
- **The noisy hotel** is episodic: something that happened, at a certain place and time. Squash it into the fact "dislikes hotels" and the agent learns the wrong lesson. Kept as an event, it can say, "You found that one noisy last year, so here's a quieter street."

The test is how long something stays useful, not how important it is. The dates are the most important thing on the screen today and worthless next month.
</details>
