---
level: Advanced
knows:
  - state and context limits (Day 4)
  - safe retries and idempotency (Day 9)
---

# Day 30: Long-Running Agents

> **Treat every session as if it could be the last. Whatever isn't written down is gone.**

## Concept

So far your agents finish in minutes. Real jobs can take hours: move 60 pages to a new design, tidy 5,000 records, build a small app. Over that time the context fills up, the network drops, or someone restarts the server.

The agent that comes back is like a new worker on a night shift. It's capable, but it has no idea what the day shift did. **The harness has to leave it a good handover note.**

### 1. Two ways it goes wrong

Anthropic's engineers describe both in [their article on long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents):

- **It tries to do everything at once.** It runs out of context halfway and leaves half-finished work that nobody has explained.
- **It finishes too early.** A later session looks around, sees a lot of work already done, and decides the job is complete.

Summarising the old conversation helps, but it isn't enough. A summary can lose the one detail that mattered, and it only describes the work. It isn't proof of it.

### 2. Keep the state outside the conversation

Four things, all stored as files or in a database:

| What | Why the next session needs it |
|---|---|
| **Task list** with a status for each item | Shows what is really left |
| **Progress log** | Says what was tried, what failed and why |
| **Saved versions** of the work, such as git commits | A safe point to go back to |
| **Start script** | Gets everything running without guessing |

The task list matters most. Here's one item:

```json
{
  "id": "page-17",
  "goal": "Move the pricing page to the new design",
  "check": "page loads, all 3 plans shown, buy button works",
  "status": "todo",
  "attempts": 0
}
```

Write the whole list at the start, with everything unfinished. Then "are we done?" is a question about the list, not about how the agent feels. And let only the harness set `"status": "done"`, after the check from Day 29 passes.

### 3. The same routine every session

1. Read the task list and the progress log.
2. Start everything and run a quick check. If the last session left it broken, fix that first.
3. Pick **one** unfinished item.
4. Do it, and check it.
5. Save the work, update the list, add a line to the log.
6. Repeat, or stop cleanly.

One item at a time is the key habit. If the session dies, you lose one item and not the whole night.

### 4. Crashing at the worst moment

Suppose the agent sends a customer an email, and the server dies before it can write "done." The next session sees "todo" and sends it again.

You can't make that gap disappear, but you can make it harmless:

- **Mark it `doing` before you start.** After a restart, `doing` means "nobody knows, go and look."
- **Look before repeating.** Is the email in the sent folder? Does the file already exist?
- **Make repeats safe.** Use a fixed ID for the action, so the email service ignores the second request (Day 9).

The file itself needs care too. If the crash happens while saving, you're left with half a file. Write to a new file, then swap it in:

```python
import json, os

def save(path: str, tasks: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(tasks, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)      # swaps in one step: old file or new file, never half

def next_task(tasks: list[dict], max_attempts: int = 3) -> dict | None:
    for t in tasks:            # unfinished business first
        if t["status"] == "doing":
            return t
    for t in tasks:
        if t["status"] == "todo" and t["attempts"] < max_attempts:
            return t
    return None
```

This assumes one agent works on the list at a time. With several, use a database so two of them can't pick the same item.

### 5. Knowing when to stop

A job that runs all night needs firm limits:

- **A budget** for the whole job, in money and time, not only per session.
- **A limit per item.** After three failures, mark it `blocked`, write down why, and move on. One bad page shouldn't use up the night.
- **A no-progress rule.** If two sessions finish nothing, stop and tell someone.

End with an honest report: 54 done, 4 blocked, 2 not started, and the reason for each blocked one. "Finished!" is the wrong message for that run.

## Coding Problem

Build `run_session(path, do_task, check, already_done, max_attempts=3) -> str` on top of `save` and `next_task`. Each call handles one item:

1. Load the list and get the next task. If there's none, return `"finished"` if every item is `done`, otherwise `"needs_human"`.
2. If its status is `doing`, call `already_done(task)`. If that's `True`, mark it `done`, save and return `"recovered"`.
3. If `attempts` has already reached `max_attempts`, mark it `blocked`, save and return `"worked"`. Without this, a task that crashes every time would be retried forever.
4. Otherwise add 1 to `attempts`, set `doing`, and **save before** calling `do_task`.
5. Run `check(task)`. Set `done` if it passes. If it fails, set `todo`, or `blocked` once `attempts` reaches `max_attempts`.
6. Save and return `"worked"`.

Now test the hard case: make `do_task` raise an error after doing its work, then call `run_session` again. The work must not happen twice.

## Quiz

### Question 1: Finishing Too Early

**An agent on its fifth session looks at the project, sees lots of finished pages and declares the job complete. Eight pages are missing. What would have prevented this?**

A) A longer summary of the earlier sessions
B) A larger context window
C) Asking it to be more careful
D) A full task list written at the start, where the job is only complete when every item has passed its check

**Answer**: D

**Explanation**: The agent judged by how things looked. A list with eight unfinished items can't be mistaken for a finished job.

### Question 2: The Status "doing"

**After a crash, the harness finds a task marked `doing`. What does that tell it?**

A) The task may or may not have happened, so check the real result before repeating it
B) The task finished successfully
C) The task never started, so run it again straight away
D) The file is damaged and should be deleted

**Answer**: A

**Explanation**: The crash could have come before, during or after the action. Only the real world can answer: is the email sent, does the file exist?

### Question 3: One Bad Item

**One page out of 60 fails its check every time. What should the harness do?**

A) Keep trying until it passes, because every page matters
B) Mark it as done so the job can finish
C) After a few tries, mark it blocked, record why, continue with the rest and report it at the end
D) Stop the whole job at the first failure

**Answer**: C

**Explanation**: Endless retries spend the budget on one page, and stopping loses the other 59. Marking it done would hide the problem. A blocked item is honest and lets a person step in.

## Interview Practice

**1.** An agent must update 5,000 customer records overnight. The server restarts at 2 a.m. Explain what happens next in your design, step by step.

**2.** Someone says, "Context windows are huge now, so we don't need any of this." Which parts of today's lesson would a bigger window replace, and which would you still need?

**3.** You arrive in the morning and the overnight agent has spent its full budget with 10 of 60 items done. What do you want to find in the logs, and what do you change before tonight?
