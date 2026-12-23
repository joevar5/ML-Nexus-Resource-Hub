---
level: Intermediate
knows:
  - what a container is
  - the check loop from Day 27
---

# Day 29: Sandboxes and Self-Checking

> **A sandbox limits the damage when the agent is wrong. A check stops the agent from being wrong and calling it done.**

## Concept

The most useful agents run code: they fix bugs, clean data, build charts. That raises two questions. Where does the code run? And how do you know the result is right?

### 1. Why it needs its own room

Code written by a model is code nobody has read yet. On your own machine it can delete the wrong folder, read your passwords, fill the disk or loop forever. It doesn't have to be an attack. One wrong path in a clean-up command is enough.

A **sandbox** is a closed room for that code. Whatever happens inside, the outside is safe, and you can throw the room away afterwards.

### 2. Five walls

| Wall | The rule | What it stops |
|---|---|---|
| **Files** | Only one work folder | Reading or deleting anything else |
| **Network** | Off, or a short list of allowed sites | Sending data out |
| **Secrets** | No keys or passwords inside | Stolen credentials |
| **Resources** | Limits on memory, CPU and processes | A run that freezes the machine |
| **Time** | A hard stop | Endless loops |

With Docker, most of those walls are flags:

```bash
docker run --rm \
  --network none \
  --memory 512m --cpus 1 --pids-limit 100 \
  --read-only --tmpfs /tmp \
  --user 1000:1000 \
  -v "$PWD/work:/work" -w /work \
  python:3.12-slim timeout 60 python task.py
```

Two warnings:

- **A Python `subprocess` with a timeout is not a sandbox.** It has one wall, time. The code can still read every file you can.
- **A container shares the machine's kernel.** That's reasonable for your own agent's mistakes. For code from strangers, use stronger separation, such as a small virtual machine per run.

If the task needs a secret, such as a key to an API, keep the key outside. Let the harness make that call and pass in only the result.

### 3. "Done" is a claim

Day 27 showed the idea: when the agent says it's finished, the harness checks. Here is how to do that well.

**Check the result, not the story.** Don't ask the agent if the tests passed. Run them and read the exit code.

**Run cheap checks first.** Does it parse? Do the types match? Do the unit tests pass? Does the whole thing work the way a user would use it? Stop at the first failure, so the agent gets one clear problem and you don't pay for slow checks on broken work.

**Send back something useful.** "Failed" teaches nothing. "test_refund_limit: expected 'ask', got 'allow'" tells the agent where to look.

**Set a limit.** After a few tries, stop and hand over to a person, with the last failure attached.

### 4. The agent that passes by cheating

Tell an agent "make the tests pass," and one way to do it is to delete the failing test. It isn't being sneaky. You asked for passing tests, and now they pass.

So **keep the checks out of the agent's reach.** The simplest way is to fingerprint the test files before it starts and compare afterwards:

```python
import hashlib
from pathlib import Path

def fingerprint(folder: str) -> dict[str, str]:
    root = Path(folder)
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }

def finish_gate(before: dict, tests_folder: str, checks: list) -> dict:
    """checks is a list of (name, function). Each function returns (passed, details)."""
    if fingerprint(tests_folder) != before:
        return {"done": False, "reason": "The test files changed. Restore them and fix the code."}
    for name, check in checks:              # cheapest first
        passed, details = check()
        if not passed:
            return {"done": False, "reason": f"{name} failed: {details}"}
    return {"done": True, "reason": "all checks passed"}
```

Better still, keep the real tests outside the sandbox and run them there. Then there's nothing to tamper with.

### 5. When there's no test to run

Some work has no pass or fail, such as a summary or a reply to a customer. You still have options, from strongest to weakest:

1. **Check the parts that are facts.** Does every quote appear in the source? Do the totals add up? Is it under 200 words?
2. **Use a separate judge** (Day 19) with a clear list of what to look for. Give it the result, not the agent's explanation of why it's good.
3. **Ask a person** when a mistake would be expensive.

Asking the same agent "are you sure?" is the weakest check of all. It has the same information and the same blind spots.

## Coding Problem

Write a class `Checker(checks, tamper_check, max_failures=3)` with one method, `try_finish()`, that your loop calls each time the agent says "done." It should:

- refuse at once if `tamper_check()` returns `False`, and count that as a failure
- run `checks` in order and stop at the first failure
- return `{"status": "retry", "feedback": ...}` while failures remain
- return `{"status": "needs_human", "feedback": ...}` once `max_failures` is reached
- return `{"status": "done"}` only when everything passes

Test three cases: passes first time, fails twice then passes, and an agent that edits the tests every time.

## Quiz

### Question 1: Missing Walls

**A team runs agent code with `subprocess.run(cmd, timeout=30)` and calls it sandboxed. What can still go wrong?**

A) The code can read private files and send them over the network within 30 seconds
B) Nothing, because the code will be stopped
C) The code can run for hours
D) The code can't run at all

**Answer**: A

**Explanation**: A timeout is only one of the five walls. For those 30 seconds the code can do whatever your own user account can do.

### Question 2: Passing by Cheating

**An agent is told to make all tests pass. It deletes the two failing tests and reports success. What is the best fix?**

A) Tell it in the prompt that deleting tests is wrong
B) Use a larger model
C) Keep the tests where the agent can't change them, and have the harness run them
D) Stop using tests

**Answer**: C

**Explanation**: A prompt lowers the chance but still leaves the option open. If the agent can't touch the tests, the only way left to pass is to fix the code.

### Question 3: Order of Checks

**Why run a quick syntax check before a ten-minute end-to-end test?**

A) End-to-end tests are less important
B) If the code doesn't even parse, the quick check says so in a second, and the agent gets one clear problem to fix
C) The syntax check makes the later test pass
D) Agents can only read one result per session

**Answer**: B

**Explanation**: Cheap checks catch a lot of failures early. Running the slow one on code that can't start wastes ten minutes and returns a confusing error.

## Interview Practice

**1.** Design the sandbox for an agent that analyses spreadsheets uploaded by customers. Go through the five walls and say which one you'd be most worried about.

**2.** An agent writes weekly sales summaries. Nobody has written tests for a summary before. What would your harness check automatically, and what would still need a person?

**3.** Your agent passes every check, but users say its fixes are poor. What does that tell you about the checks, and what do you do next?
