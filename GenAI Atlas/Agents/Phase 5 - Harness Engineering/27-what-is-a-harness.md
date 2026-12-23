---
level: Intermediate
knows:
  - the agent loop and stop conditions (Day 2)
  - guardrails and tracing (Days 21 and 23)
---

# Day 27: What Is a Harness?

> **Agent = model + harness. When an agent fails, the harness is usually the part you can fix today.**

## Concept

A model on its own only turns text into more text. Everything that turns it into an agent is code you write around it: the loop, the tools, the memory, the limits, the checks. That code is called the **harness**.

**Harness engineering** is the work of improving that code so the agent gets things right more often, and notices when it doesn't.

### 1. One failure, two fixes

You have a coding agent. You ask it to fix a bug. It edits a file, says "Done, all tests pass," and stops. You run the tests. Two fail.

- **Fix A:** move to a bigger model. It may lie less often. You can't be sure, and every run now costs more.
- **Fix B:** change the harness. When the agent says "done," your code runs the tests. If any fail, the output goes back to the agent and the loop continues.

Fix B doesn't make the model smarter. It makes a false "done" impossible to accept. That is harness engineering in one example.

### 2. You already built most of it

| Part of the harness | The question it answers | Where you learned it |
|---|---|---|
| Loop and limits | When does it stop? | Day 2 |
| Tools | What can it do? | Days 6–11 |
| Context and memory | What does it know right now? | Days 4, 13–17 |
| Permissions and approval | What is it allowed to do? | Days 21–22 |
| Traces | What did it actually do? | Day 23 |
| Outside tools | How does it reach other systems? | Day 28 |
| Sandbox and checks | Where does it run, and is the work right? | Day 29 |
| Saved progress | Can it stop and continue later? | Day 30 |

Until now you've met these one at a time. This phase treats them as one system.

### 3. Prompt, context, harness

These three get mixed up. Each one contains the one before it.

- **Prompt engineering:** how you word the request.
- **Context engineering:** everything the model sees on this call, including history, documents and tool results.
- **Harness engineering:** the whole system across every call, including what happens *after* the model answers.

A quick test: if the fix is different words, it's the prompt. If the fix is different information, it's the context. If the fix is code that runs whether or not the model cooperates, it's the harness.

### 4. Guides and sensors

A useful way to sort harness parts comes from [Birgitta Böckeler's article](https://martinfowler.com/articles/harness-engineering.html) on harnesses for coding agents.

- **Guides** act *before* the agent does something, so it's more likely to get it right first time. Examples: a short project guide, a clear tool description, a worked example.
- **Sensors** act *after*, so mistakes are caught and sent back. Examples: tests, a type checker, a second model reviewing the result.

You need both. With only guides, nobody notices when they're ignored. With only sensors, the agent repeats the same mistakes and pays to fix them each time.

Sensors also come in two kinds. **Code checks** (tests, schema validation) are fast and give the same answer every time. **Model checks** (an LLM judge, Day 19) can judge meaning but can be wrong. Use a code check wherever one is possible.

### 5. The smallest useful harness

```python
def run_with_check(agent_step, check, max_attempts=3):
    """agent_step(feedback) does the work. check() returns (passed, details)."""
    feedback = None
    for attempt in range(1, max_attempts + 1):
        agent_step(feedback)            # the model works
        passed, details = check()       # the harness decides if it's done
        if passed:
            return {"status": "done", "attempts": attempt}
        feedback = f"Not finished. The check failed:\n{details}"
    return {"status": "needs_human", "attempts": max_attempts, "last_failure": details}
```

Notice who decides what. The agent does the work, but **it never decides that the work is finished**. And when attempts run out, the harness says so honestly instead of returning a bad result as if it were good.

### 6. How a harness gets better

Every time the agent fails, work through four steps:

1. **Read the trace** (Day 24). Find the first wrong step.
2. **Ask which part should have prevented it or caught it.** A missing tool? Missing information? No check?
3. **Change that one part.**
4. **Add the failure to your evals** (Day 18), so you'll know if it returns.

Also remove parts that no longer help. Every rule and check costs tokens, time or attention, and a rule written for an older model may be useless with the next one.

## Coding Problem

Write `diagnose(run: dict) -> str` that names the harness part to fix first. `run` has these keys:

- `claimed_done: bool` and `check_passed: bool | None` (`None` means no check ran)
- `steps: int` and `max_steps: int | None`
- `unknown_tool_calls: list[str]`
- `goal_in_last_prompt: bool`

Return the first match, in this order: `"limits"` if `max_steps` is `None`; `"context"` if the goal is missing from the last prompt; `"tools"` if the agent called tools that don't exist; `"checks"` if it claimed to be done and the check failed or never ran; otherwise `"none"`.

Then write one test for a run with two problems, and explain why the order matters.

## Quiz

### Question 1: Spot the Harness Fix

**An agent keeps sending customers emails with a broken link. Which of these is a harness fix?**

A) Add "please double-check all links" to the prompt
B) Switch to a larger model
C) Have code test every link before the email can be sent, and return failures to the agent
D) Raise the temperature so it tries different links

**Answer**: C

**Explanation**: The link check runs whether or not the model cooperates, so a broken link can't get through. Adding a sentence to the prompt is a request the model may ignore, and a larger model may still make the mistake.

### Question 2: Guides and Sensors

**A team writes a long, careful style guide for its coding agent, but the agent still breaks the rules in about one change out of ten. What is missing?**

A) A sensor, such as a linter that runs on every change and reports what broke
B) An even longer style guide
C) A second agent with the same style guide
D) A higher step limit

**Answer**: A

**Explanation**: The guide helps before the work, but nothing checks afterwards. A linter catches the one in ten and tells the agent exactly what to fix.

### Question 3: Who Decides It's Done

**In `run_with_check`, why does the harness decide when the work is finished, and not the agent?**

A) Models are not able to say "done"
B) It makes each run use fewer tokens
C) The agent has no access to the conversation
D) The agent's "done" is only a claim, while the check looks at the real result

**Answer**: D

**Explanation**: The model produces text that says the work is finished. That text can be wrong. Running the check compares the claim with what actually happened.

## Interview Practice

**1.** Your manager wants to pay for a more expensive model because the agent "isn't reliable." What would you look at first, and what evidence would change your mind either way?

**2.** Pick an AI product you use often. Name one guide and one sensor it probably has, and one sensor you wish it had.

**3.** Your harness has grown to 40 rules and 12 checks, and runs are now slow. How do you decide what to remove without making the agent worse?
