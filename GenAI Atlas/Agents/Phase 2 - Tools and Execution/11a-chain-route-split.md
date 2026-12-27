---
level: Intermediate
knows:
  - structured output (Day 10)
  - chains and parallel tool calls (Day 11)
scenes: agents/11a-chain-route-split.scenes.json
---

# Day 11a: Chain, Route, Split

> **If you can write the steps down in advance, let your code run them. Save the agent for when you can't.**

## Concept

On Day 11 the model chose which tool came next. Often it doesn't need to. Many jobs follow the same path every time, and plain code can hold that path.

- **Workflow:** your code decides what runs next. The model only does the work inside each step.
- **Agent:** the model decides what runs next.

A workflow is cheaper, easier to test, and fails in fewer ways. Three shapes cover most of them. We'll use one shop's support inbox for all three.

### 1. Chain: one step feeds the next

A customer asks about order #4821. The reply always takes three steps: pull out the facts, draft a reply, fix the tone.

You could ask for all three in one prompt. Splitting them gives each call one easy job, and it gives you a place to check the work in between. That check is called a **gate**. It's ordinary code:

```
1. extract facts
      gate: is there an order number?
2. draft the reply
      gate: is it under 120 words?
3. fix the tone
```

The gate matters because mistakes multiply. If each step is right 95% of the time, three steps in a row are right 0.95 × 0.95 × 0.95 ≈ **86%** of the time. Now let a gate catch each bad step and retry it once. A step fails only if it fails twice, so it's right 99.75% of the time, and the whole chain reaches about **99%**.

That's the best case: it assumes the gate catches every mistake and the retry is a fresh try. Real gates miss some, so measure yours.

### 2. Route: sort first, then handle

The inbox gets refund questions, bug reports and delivery questions. One prompt that handles all of them grows long, and a fix for refunds can break the bug replies.

So sort first. A small, cheap model picks a label, and code sends the message to the prompt built for it. Each handler stays short and gets only the tools it needs.

Two rules keep a router safe:

- **Allow "unclear".** Without it, the model must pick a wrong label when nothing fits.
- **When unsure, ask the customer.** A guess sends them to the wrong place, politely.

Be careful with a confidence score the model gives itself. "0.9" is text it wrote, not a measured chance. Check on labelled messages whether 0.9 really means right nine times in ten before you set a cut-off.

### 3. Split: run calls side by side

There are two reasons to run several calls at once.

**Sections: different jobs.** Check a reply for wrong facts, rude tone and leaked private data with three calls, one for each. They don't depend on each other, so you wait only for the slowest.

**Votes: the same job, repeated.** Ask three times whether a message is a fraud attempt and take the majority. If each call is right 80% of the time and they fail independently, the majority is right about **90%** of the time.

That "independently" is doing a lot of work. The same model with the same prompt tends to make the same mistake three times, and then voting only triples the bill. Different prompts or different models help more.

### 4. All three in one small program

The model calls are stand-ins, so you can run this as it is.

```python
from concurrent.futures import ThreadPoolExecutor
import re

def classify(msg):                       # stand-in for a small, cheap model
    text = msg.lower()
    labels = [name for name, word in {"refund": "refund", "bug": "crash"}.items() if word in text]
    return labels[0] if len(labels) == 1 else "unclear"

def refund_chain(msg):
    order = re.search(r"#(\d+)", msg)    # step 1: extract
    if not order:                        # gate: code, not a model
        return "Which order is this about?"
    return f"I've found order {order[1]} and started a refund check."

HANDLERS = {
    "refund": refund_chain,
    "bug": lambda msg: "Sorry about the crash. Which app version are you on?",
}

CHECKS = {                               # each check looks for one problem
    "too long": lambda reply: len(reply.split()) > 120,
    "promises money": lambda reply: "you will be refunded" in reply.lower(),
}

def handle(msg):
    label = classify(msg)                                        # route
    if label not in HANDLERS:
        return "Is this about a refund or a problem with the app?"
    reply = HANDLERS[label](msg)                                 # chain
    with ThreadPoolExecutor() as pool:                           # split
        found = pool.map(lambda c: c[0] if c[1](reply) else None, CHECKS.items())
        problems = [p for p in found if p]
    return f"Sent to a person: {problems}" if problems else reply

for m in ["Refund for #4821 please", "I want a refund",
          "The app crashed, I want a refund", "hello"]:
    print(f"{m!r:38} -> {handle(m)}")
```

The third message is the interesting one. It fits two labels, so the router asks and doesn't guess.

### 5. Which one do I need?

| The job looks like this | Use |
|---|---|
| Always the same steps, in the same order | Chain |
| A few kinds of request, each handled differently | Route |
| Parts that don't depend on each other | Split into sections |
| One risky yes/no decision | Split into votes |
| You can't know the steps until you start | An agent loop (Day 2) |

You can mix them. A route can lead to a chain, and one handler can be a full agent while the rest stay simple.

*Read more: [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic), which describes these shapes and advises starting with the simplest one that works.*

### Remember This

- Steps known in advance: let code run them.
- Put a gate between steps, because small error rates multiply.
- Voting helps only when the voters make different mistakes.

## Coding Problem

Write `route(msg, classify, handlers, min_confidence) -> dict`.

- `classify(msg)` returns `{"labels": list[str], "confidence": float}` and may raise an exception.
- Return `{"action": "ask"}` if `labels` is empty, if any label isn't in `handlers`, if confidence is below `min_confidence`, or if `classify` raises.
- Otherwise run the handler for **every** label and return `{"action": "reply", "parts": [...]}` in label order.

Then write ten labelled messages, two of them covering two topics, and print how many your router sends to the right place.

## Quiz

### Question 1: Workflow or Agent?

**Every invoice goes through the same four steps: read it, check the total, match it to an order, file it. What should you build first?**

A) An agent with four tools, so the model can choose the order
B) Four agents and a supervisor
C) A chain with a check after each step
D) One long prompt that asks for all four steps

**Answer**: C

**Explanation**: The steps never change, so there's nothing for a model to decide. A chain is cheaper and lets you test each step. One long prompt gives you nowhere to catch a bad total before it's filed.

### Question 2: When Voting Fails

**A team asks the same model the same question five times and takes the majority. Accuracy hardly moves. What is the most likely reason?**

A) The five calls make the same mistake, so the majority is wrong together
B) Five is an odd number
C) Voting only works for writing tasks
D) The calls ran in parallel

**Answer**: A

**Explanation**: Voting removes random mistakes. If the prompt or the model leads to the same wrong answer each time, repeating it changes nothing.

### Question 3: The Unclear Message

**A router has three labels: refund, bug, delivery. Customers asking about gift cards keep reaching the refund team. What is the best first fix?**

A) Use a larger model for the router
B) Add an "unclear" label that asks the customer, and review those messages to find missing labels
C) Tell the refund team to answer gift card questions
D) Remove the router

**Answer**: B

**Explanation**: The router had no correct label to choose, so a larger model would be forced to guess too. "Unclear" makes the gap visible, and reviewing those messages shows you to add a gift card label.

## Interview Practice

**1.** You're asked to build "an agent" that turns meeting recordings into action items in a task tracker. Would you build an agent or a workflow? Draw the steps and mark each gate.

**2.** Your router is right 92% of the time. Is that good enough? What would you need to know about the other 8% before answering?

**3.** A chain of five model calls is accurate but takes 20 seconds. How would you make it faster without losing the accuracy?
