---
level: Intermediate
knows:
  - tool errors as data (Day 8)
  - chains and gates (Day 11a)
scenes: agents/11b-check-and-revise.scenes.json
---

# Day 11b: Check and Revise

> **A second try only helps if something new was learned from the first.**

## Concept

Day 11a's gate could stop a bad step. This lesson uses what the gate found to make the next try better.

One part writes a draft. Another part checks it and lists what's wrong. The list goes back, and the writer tries again. You'll hear this called **reflection** or the **evaluator-optimizer** pattern.

### 1. One draft, three tries

You ask for a function that works out a refund.

| Try | What the check said | What the writer changed |
|---|---|---|
| 1 | `refund(0)` returned `None`, expected `0` | Handles zero |
| 2 | `refund(-5)` returned `-5`, expected an error | Rejects negatives |
| 3 | All tests pass | Nothing, it ships |

Each try had a new, exact fact to work with. "Please improve this" gives the writer nothing to use, so it changes words at random.

### 2. The checker is the whole game

From strongest to weakest:

1. **Code.** Tests, a schema check, a sum that must add up. Same answer every time, and almost free.
2. **A different judge with a written list.** Another model, or at least a separate prompt, that sees the result and a short list of rules (more on Day 19).
3. **The same model asked "are you sure?"** It has the same knowledge and the same blind spots.

The third one can make things worse. [A 2023 study](https://arxiv.org/abs/2310.01798) tested models that reviewed their own reasoning with no outside feedback. They struggled to correct themselves, and their accuracy sometimes dropped, because they talked themselves out of right answers.

So before building the loop, ask: **what does my checker know that the writer didn't?** If the answer is "nothing," skip the loop.

### 3. A loop that stops well

```python
def check_and_revise(write, check, max_tries=3):
    """write(draft, issues) returns a new draft. check(draft) returns a list of issues."""
    draft, issues = None, []
    best = None
    for attempt in range(1, max_tries + 1):
        draft = write(draft, issues)
        issues = check(draft)                          # every draft gets checked
        if best is None or len(issues) < len(best[1]):
            best = (draft, issues)
        if not issues:
            return {"status": "passed", "draft": draft, "tries": attempt}
    return {"status": "needs_review", "draft": best[0], "issues": best[1], "tries": max_tries}

# Stand-ins, so you can run it. This writer fixes one issue but breaks something on try 3.
DRAFTS = iter(["Refund sent!!", "Refund for #4821 sent!!", "Refund sent for your order!!!!"])

def write(draft, issues):
    return next(DRAFTS)

def check(draft):
    issues = []
    if "#4821" not in draft: issues.append("order number missing")
    if "!!" in draft: issues.append("too many exclamation marks")
    return issues

print(check_and_revise(write, check))
# {'status': 'needs_review', 'draft': 'Refund for #4821 sent!!', 'issues': ['too many exclamation marks'], 'tries': 3}
```

Three details are easy to get wrong:

- **Check every draft, including the last.** Many versions of this loop write one more draft after the final check, then stop. That draft is never looked at, so a fix that worked is thrown away.
- **Keep the best draft, not the newest.** Try 3 was worse than try 2.
- **Say when it didn't pass.** `needs_review` with the open issues is honest. Returning the draft as if it passed is not.

Two or three tries is a sensible start. If your logs show that try 3 almost never helps, lower the limit.

### 4. Learning between runs

The loop above forgets everything when it ends. **[Reflexion](https://arxiv.org/abs/2303.11366)** adds a note. After a failed run, the agent writes one line on what went wrong, and that line goes into the next run's prompt:

> "I refunded before checking the order date. Check the date first."

The model itself hasn't changed. It just starts with better information. This needs a trustworthy pass or fail signal. If the signal is wrong, the agent carefully saves the wrong lesson.

### 5. The same loop for search

Checking works before writing too. A basic RAG system (Day 13) searches once and answers with whatever came back. **Agentic RAG** adds a check in between:

1. Search.
2. Do these results actually answer the question?
3. If not, reword the search or try another source, twice at most.
4. If it's still weak, say "I couldn't find that."

Step 4 is the one that prevents confident wrong answers.

### 6. What it costs

A run that passes on try 3 with a model as the checker makes six model calls where one draft makes one. Use the loop when a mistake is expensive and a real check exists. Skip it for quick chat replies.

### Remember This

- The checker must know something the writer didn't.
- Check every draft, keep the best one, and stop after a few tries.
- If it never passed, say so.

## Coding Problem

Test whether the loop is worth its cost. Write `simulate(p_first, p_fix, p_miss, max_tries, runs=10_000)`:

- A first draft is correct with chance `p_first`. Each revision of a bad draft fixes it with chance `p_fix`.
- The checker always passes a correct draft. It wrongly passes a bad one with chance `p_miss`.
- Return the share of runs that **ship a bad draft marked as passed**, the share that end in `needs_review`, and the average number of drafts written.

Run it with `p_first=0.6`, `p_fix=0.5`, `max_tries=3`, once with `p_miss=0` and once with `p_miss=0.5`. Fix the random seed. Then explain in two sentences what a weak checker does to the loop.

<details>
<summary>Check your numbers</summary>

You can work these out by hand and compare.

**Perfect checker (`p_miss=0`):** nothing bad ships. A run ends in review only if the first draft and both fixes fail: 0.4 × 0.5 × 0.5 = **10%**. Average drafts: 1 + 0.4 + 0.2 = **1.6**.

**Weak checker (`p_miss=0.5`):** a bad draft ships on try 1 with chance 0.4 × 0.5 = 20%. On try 2: 0.2 left × 0.5 fix fails × 0.5 missed = 5%. On try 3: 0.05 × 0.5 × 0.5 = 1.25%. That's about **26%** shipped bad, about **1%** in review, and 1 + 0.2 + 0.05 = **1.25** drafts.

The weak checker looks better on a dashboard: fewer tries and fewer reviews. It's worse, because the bad drafts went to customers.
</details>

## Quiz

### Question 1: Picking a Checker

**An agent writes SQL queries. Which checker will improve the second try the most?**

A) Asking the same model whether it is confident
B) Asking the same model to "make it better"
C) A longer prompt for the first draft
D) Running the query on a test database and returning the exact error or wrong rows

**Answer**: D

**Explanation**: The database knows something the model didn't: what the query really does. The exact error tells the writer what to change.

### Question 2: The Last Draft

**A loop checks a draft, and if it fails, writes a new one. After three checks it stops and returns the best draft it has scored. What is wrong?**

A) Three checks are always too few
B) The draft written after the third check is never checked, so a good fix can be lost
C) It should always return the newest draft
D) Nothing is wrong

**Answer**: B

**Explanation**: The final revision costs a model call, and nobody looks at it. Write first and check second inside the loop, so every draft is checked.

### Question 3: The Same Mistake Each Time

**A loop always uses all three tries, and the same issue is still there at the end. What should you do first?**

A) Read the feedback the writer receives, and check that it says exactly what is wrong
B) Raise the limit to ten tries
C) Remove the checker so more drafts pass
D) Return the first draft to save money

**Answer**: A

**Explanation**: If the issue never changes, the writer isn't getting anything it can use, or it can't fix this kind of problem. More tries repeat the failure at a higher price.

## Interview Practice

**1.** An agent drafts replies to customer complaints. There are no tests to run. What would your checker look at, and which parts could be plain code?

**2.** Your loop raised quality but doubled the response time. How would you decide which requests should go through it?

**3.** A teammate says, "We don't need a separate checker, the new model can correct itself." What small experiment would settle it?
