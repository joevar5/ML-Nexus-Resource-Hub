---
level: Beginner
knows:
  - what an LLM call is: prompt in, text out
  - what a tool or API call is
scenes: agents/02-the-agent-loop.scenes.json
---

# Day 2: The Agent Loop

> **An agent thinks, does one thing, looks at the result, and repeats until it's done.**

## Concept

### 1. Why You Need a Loop at All

Your manager asks: *"Why did signups drop last week?"*

A model on its own can only guess, because it has never seen your numbers. A person would look things up, one step at a time:

1. Check the signups. They fell 31%, mostly on Tuesday.
2. Check what happened on Tuesday. There was a login outage.
3. Now answer.

You couldn't plan step 2 until you saw step 1. **That's why agents need a loop: each result decides the next step.**

### 2. The Cycle Itself

Each trip around the loop has three parts:

| Part | In plain words | Example |
|---|---|---|
| **Thought** | What do I need next? | "I need the signup numbers" |
| **Action** | Ask for a tool | Get signups for the last 7 days |
| **Observation** | Read what came back | "Down 31%, mostly Tuesday" |

Then it goes around again. When the model has enough, it answers and the loop stops.

The model only *asks* for a tool. **Your code runs it** and hands back the result.

### 3. Picking a Loop Pattern

There are three common ways to run the loop:

| Pattern | How it works | Use it when |
|---|---|---|
| **ReAct** | Think, do one step, look, repeat | You can't know the steps in advance |
| **Plan-and-Execute** | Write the full plan first, then follow it | The steps are always the same |
| **Reflection** | Do the work, then review it and fix mistakes | A wrong answer is expensive |

**Start with ReAct.** It's the simplest, and it's the loop in this lesson.

### 4. Stop Conditions

Say the outage search is broken and returns nothing. The agent tries again. And again. After 40 minutes it has made the same search 200 times, and you paid for all of them.

The model doesn't get bored or notice the bill. Your code has to stop it. Use four rules:

1. **It has the answer.** The reply starts with `Final Answer:`.
2. **It's repeating itself.** Same tool, same request, for the third time.
3. **It's taking too long.** Set a limit, such as 15 steps.
4. **It can't find out.** Then it should say so, not make something up.

### 5. Designing the Scratchpad

The model forgets everything between steps. So your code keeps notes and shows them to the model every time. Those notes are called the **scratchpad**.

```
Goal: Why did signups drop last week?

Step 1
Did: get signups for the last 7 days
Got: down 31%, mostly Tuesday
```

Good notes follow three rules:

- **Keep the goal at the top**, so it never gets lost.
- **Write down failures too**, or the agent will try them again.
- **Keep results short.** Save "down 31%", not 5,000 rows.

If the notes still get too long, shorten the old steps. [Day 4](04-state-and-context.md) shows how.

### 6. Debugging a Stuck Loop

When an agent gets stuck, look for one of these:

| What you see | Usual cause | Fix |
|---|---|---|
| Same step again and again | The result never reached the notes | Print exactly what the model was shown |
| It has the facts but won't finish | Nobody told it how to finish | Give it an example of `Final Answer:` |
| It uses a tool that doesn't exist | It guessed the name | Reply with the list of real tools |

**Always start by checking what the model was shown.** The problem is often a missing note, not a bad model.

### 7. Putting It Together

This is the whole loop. `ask_model` stands for your call to the LLM.

```python
def run_agent(goal, ask_model, tools, max_steps=15):
    notes = f"Goal: {goal}"
    calls = []

    for step in range(max_steps):                      # rule 3: a step limit
        reply = ask_model(notes)

        if reply["text"].startswith("Final Answer:"):  # rule 1: it has the answer
            return reply["text"]

        call = (reply["tool"], reply["input"])
        if calls.count(call) == 2:                     # rule 2: third time, so stop
            return "Stopped: the agent kept repeating the same step."
        calls.append(call)

        if reply["tool"] in tools:
            result = tools[reply["tool"]](reply["input"])
        else:
            result = f"ERROR: no such tool. You have: {list(tools)}"

        notes += f"\n\nDid: {call}\nGot: {result}"     # the scratchpad

    return f"Stopped: no answer after {max_steps} steps."  # rule 4: be honest
```

Try it with a pretend model that plays back three replies:

```python
replies = iter([
    {"text": "I need the numbers", "tool": "signups", "input": "last 7 days"},
    {"text": "What broke on Tuesday?", "tool": "incidents", "input": "Tuesday"},
    {"text": "Final Answer: a login outage on Tuesday cut signups by 31%"},
])
tools = {
    "signups": lambda days: "down 31%, mostly Tuesday",
    "incidents": lambda day: "login outage",
}
print(run_agent("Why did signups drop last week?", lambda notes: next(replies), tools))
```

This is a learning version. A real one also needs to handle tools that crash, which is [Day 8](../Phase%202%20-%20Tools%20and%20Execution/08-tool-error-handling.md).

## Remember This

- An agent is a model inside a loop: **think, act, look, repeat**.
- The model asks. **Your code acts, and your code decides when to stop.**
- The model only knows what's in its notes.

## Practice

Change the pretend model, guess what will happen, then run it:

1. It asks for the same search forever. How many times does the tool really run?
2. It asks for a tool called `outages`, which doesn't exist. What does it see next?

*Want more? Try [ReAct Loop + Scratchpad Summary](https://www.agenticprep.io/problems/react-loop-scratchpad-summary) on AgenticPrep, or read Anthropic's [Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents).*
