# Ex 08: Overload and Recovery (CPU simulation, auto-graded)

**Goal:** keep a small fleet useful through a traffic spike and a broken engine.
**Time:** ~1.5 h. **Needs:** Python 3.8+ only. Read [Lecture 07](../../lecture-notes/07-overload-and-recovery.md) first.

## Files

They are in [this folder on GitHub](https://github.com/joevar5/ML-Nexus-Resource-Hub/tree/main/AI%20Infrastructure%20Engineer/Phase%203%20-%20LLM%20Inference%20%26%20GPU%20Performance/lessons/mod-007-production-deployment/exercises/exercise-08-overload-recovery). Clone the repo and work there.

- `sim.py`: the fleet simulator. Read it, but don't edit it.
- `policies.py`: the three defenses you write.
- `check.py`: grades them.

## What to do

1. Run `python3 sim.py` first. It shows both failures with no protection.
2. Fill in `policies.py`, one piece at a time:
   - `CircuitBreaker`: closed, open and half-open, with one trial request.
   - `RetryBudget`: retries are at most 10% of recent requests.
   - `should_shed`: refuse a request that would wait more than 1 second.
3. Run `python3 check.py` until it prints `PASS (7/7)`. It tests each piece alone, then in the fleet.

## Then answer (in `ANSWERS.md`)

1. Normal traffic is 30 requests/s and the fleet can do 40. If normal traffic were 38, how long would the queue from the same spike take to drain without retries? Work it out by hand, using the same 50 per second of growth.
2. Try `max_wait_s` at 0.5, 1 and 3.5 in `should_shed`, and read the fleet table each time. Why does 3.5 bring the storm back? (The checker expects 1, so set it back afterwards.)
3. Run `python3 -c "import sim; print(sim.spike(retries='backoff', cancel=True))"`. The engine now drops requests whose user has left. The fleet still never gets back to normal. Why? Hint: which request does an engine pick next, and how long has that one already waited?
4. Name two things a real fleet has that this simulator leaves out, and say which of your three defenses each one would affect.

## Pass criteria

`check.py` prints PASS, and answers 1 to 3 in `ANSWERS.md` show their numbers.
