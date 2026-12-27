"""Fleet simulator for Ex 08. Read it; you don't need to edit it.

    python sim.py        # what happens with no protection at all

The model, kept small on purpose:
- An engine has 16 slots. A request holds a slot for 0.8 to 2.4 s (1.6 s on average), so one engine finishes
  about 10 requests/s. Its first token comes 0.1 s after it gets a slot.
- The router sends each attempt to the engine with the fewest requests on it.
- A user gives up on an attempt after 3 s without a first token. The engine is NOT told, so it still does the work.
- Users try up to 6 times in all: the first attempt and 5 retries.
"""
from __future__ import annotations
import heapq
import random
from collections import deque

SLOTS, FIRST_TOKEN, TIMEOUT, MAX_ATTEMPTS = 16, 0.1, 3.0, 6
ENGINE_RPS = 10                      # 16 slots / 1.6 s


class Attempt:
    def __init__(self, user, engine):
        self.user, self.engine = user, engine
        self.answered = self.abandoned = False


class User:
    def __init__(self, t):
        self.t, self.attempts, self.outcome = t, 0, None        # outcome: "served" or "error"


class Engine:
    def __init__(self, fleet, breaker):
        self.fleet, self.breaker = fleet, breaker
        self.queue, self.busy, self.broken = deque(), 0, False

    def load(self):
        return self.busy + len(self.queue)

    def submit(self, a):
        if self.broken:                                         # answers at once, with an HTTP 500
            self.fleet.after(0.005, self.fleet.failed, a)
            return
        self.queue.append(a)
        self.fleet.after(TIMEOUT, self.fleet.timed_out, a)
        self.start()

    def start(self):
        while self.queue and self.busy < SLOTS:
            a = self.queue.popleft()
            self.busy += 1
            self.fleet.after(FIRST_TOKEN, self.fleet.first_token, a)
            self.fleet.after(self.fleet.rng.uniform(0.8, 2.4), self.finish)

    def finish(self):
        self.busy -= 1
        self.start()


class Fleet:
    """retries: "none", "now" (at once) or "backoff" (exponential, with full jitter)."""

    def __init__(self, n_engines, retries, breaker=None, budget=None, should_shed=None, cancel=False, seed=0):
        self.now, self.events, self.k = 0.0, [], 0
        self.rng, self.retries, self.budget, self.should_shed = random.Random(seed), retries, budget, should_shed
        self.cancel = cancel                                    # True: the engine drops work nobody waits for (question 3)
        self.engines = [Engine(self, breaker() if breaker else None) for _ in range(n_engines)]
        self.users, self.n_attempts, self.worked, self.wasted = [], 0, 0, 0

    def after(self, dt, f, *args):
        self.k += 1
        heapq.heappush(self.events, (self.now + dt, self.k, f, args))

    def run(self):
        while self.events:
            self.now, _, f, args = heapq.heappop(self.events)
            f(*args)

    # --- the life of one user's request ---
    def arrive(self, u):
        self.users.append(u)
        if self.budget:
            self.budget.on_request()
        self.send(u)

    def send(self, u):
        u.attempts += 1
        self.n_attempts += 1
        # least busy first; ask an engine's breaker only when that engine is next, because asking can use up its trial
        by_load = sorted(self.engines, key=lambda e: (e.load(), self.rng.random()))
        e = next((e for e in by_load if e.breaker is None or e.breaker.allow(self.now)), None)
        if e is None:
            return self.try_again(u)
        if self.should_shed and self.should_shed(len(e.queue), ENGINE_RPS):
            return self.try_again(u)                            # HTTP 429, before any GPU work
        e.submit(Attempt(u, e))

    def try_again(self, u):
        allowed = self.retries != "none" and u.attempts < MAX_ATTEMPTS
        if not allowed or (self.budget and not self.budget.allow_retry()):
            u.outcome = "error"
            return
        wait = 0.01 if self.retries == "now" else self.rng.uniform(0, min(16, 2 ** u.attempts))
        self.after(wait, self.send, u)

    # --- what comes back from an engine ---
    def first_token(self, a):
        self.worked += 1
        if a.abandoned:
            self.wasted += 1                                    # an answer for someone who already left
            return
        a.answered, a.user.outcome = True, "served"
        if a.engine.breaker:
            a.engine.breaker.record(True, self.now)

    def failed(self, a):
        if a.engine.breaker:
            a.engine.breaker.record(False, self.now)
        self.try_again(a.user)

    def timed_out(self, a):
        if not a.answered:
            a.abandoned = True
            if a.engine.breaker:
                a.engine.breaker.record(False, self.now)        # an engine that hangs is failing too
            if self.cancel and a in a.engine.queue:
                a.engine.queue.remove(a)
            self.try_again(a.user)


def arrivals(fleet, phases, seed=1):
    """phases: [(start, end, requests per second)]. Random (Poisson) gaps between requests."""
    rng = random.Random(seed)
    for start, end, rate in phases:
        t = start
        while (t := t + rng.expovariate(rate)) < end:
            fleet.after(t, fleet.arrive, User(t))


def share_served(users):
    return sum(u.outcome == "served" for u in users) / max(1, len(users))


def black_hole(**policy):
    """4 engines, 20 requests/s (half of what they can do). From t = 10 to 40 s one engine fails everything at once."""
    f = Fleet(4, **policy)
    arrivals(f, [(0, 60, 20)])
    f.after(10, setattr, f.engines[0], "broken", True)
    f.after(40, setattr, f.engines[0], "broken", False)
    f.run()
    return {"errors": 1 - share_served([u for u in f.users if 10 <= u.t < 40]),
            "attempts": f.n_attempts / len(f.users)}


SPIKE, END = (20, 30), 150


def spike(**policy):
    """4 engines that can do 40 requests/s get 30/s, then 90/s for ten seconds, then 30/s again."""
    f = Fleet(4, **policy)
    arrivals(f, [(0, SPIKE[0], 30), (*SPIKE, 90), (SPIKE[1], END, 30)])
    f.run()
    ok = [share_served([u for u in f.users if t <= u.t < t + 5]) >= 0.95 for t in range(SPIKE[1], END, 5)]
    good_from = next((i for i in range(len(ok) - 3) if all(ok[i:])), None)     # and it lasts for 20 s or more
    return {"during": share_served([u for u in f.users if SPIKE[0] <= u.t < SPIKE[1]]),
            "after": share_served([u for u in f.users if u.t >= SPIKE[1]]),
            "attempts": f.n_attempts / len(f.users), "wasted": f.wasted / max(1, f.worked),
            "recovered": None if good_from is None else 5 * good_from}      # seconds after the spike


def show_black_hole(name, r):
    print(f"  {name:<30}{r['errors']:>13.1%}{r['attempts']:>16.2f}")


def show_spike(name, r):
    back = "never" if r["recovered"] is None else f"{r['recovered']} s later" if r["recovered"] else "at once"
    print(f"  {name:<30}{r['during']:>12.0%}{r['after']:>13.0%}{r['attempts']:>15.2f}{r['wasted']:>13.0%}{back:>13}")


BLACK_HOLE_HEAD = f"  {'':<30}{'users failed':>13}{'attempts/user':>16}"
SPIKE_HEAD = f"  {'':<30}{'in spike':>12}{'after spike':>13}{'attempts/user':>15}{'work wasted':>13}{'back to 95%':>13}"

if __name__ == "__main__":
    print("1. One of 4 engines breaks for 30 s and answers every request with an error")
    print(BLACK_HOLE_HEAD)
    show_black_hole("no retries", black_hole(retries="none"))
    show_black_hole("retry at once, up to 5", black_hole(retries="now"))
    print("\n2. Traffic triples from t = 20 s to t = 30 s, then goes back to normal")
    print(SPIKE_HEAD)
    show_spike("no retries", spike(retries="none"))
    show_spike("retry at once, up to 5", spike(retries="now"))
    show_spike("backoff + jitter, up to 5", spike(retries="backoff"))
