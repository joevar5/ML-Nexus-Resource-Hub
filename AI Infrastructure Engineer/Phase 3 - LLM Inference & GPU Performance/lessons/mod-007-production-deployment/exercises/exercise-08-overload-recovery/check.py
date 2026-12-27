"""Grades policies.py: first each piece alone, then the whole fleet. Prints PASS when everything holds."""
import sys
import policies as p
import sim

fails, done = [], 0


def test(name, fn):
    global done
    try:
        problem = fn()
    except NotImplementedError:
        problem = "not implemented"
    except Exception as e:  # noqa: BLE001 (show the learner any error)
        problem = f"raised {type(e).__name__}: {e}"
    if problem:
        fails.append(f"  {name}: {problem}")
    else:
        done += 1


def breaker_opens():
    b = p.CircuitBreaker(threshold=3, cooldown=5)
    for t in (0, 1):
        b.record(False, t)
    if not b.allow(1):
        return "opened after 2 failures, the threshold is 3"
    b.record(True, 1)
    b.record(False, 2), b.record(False, 2)
    if not b.allow(2):
        return "a success must reset the count of failures in a row"
    b.record(False, 2)
    if b.allow(3) or b.allow(6.9):
        return "must block everything until the 5 s cooldown is over"


def breaker_half_open():
    b = p.CircuitBreaker(threshold=1, cooldown=5)
    b.record(False, 0)
    if not b.allow(5.1):
        return "must allow one trial after the cooldown"
    if b.allow(5.2):
        return "only ONE trial until its result is known"
    b.record(False, 5.3)
    if b.allow(6) or b.allow(10.2):
        return "a failed trial must start a new cooldown"
    if not b.allow(10.4):
        return "must allow another trial after the second cooldown"
    b.record(True, 10.5)
    if not (b.allow(10.6) and b.allow(10.7)):
        return "a successful trial must close the breaker"


def budget_limits():
    b = p.RetryBudget(ratio=0.1, cap=10)
    first = sum(bool(b.allow_retry()) for _ in range(50))
    if first != 10:
        return f"a full bucket holds 10 retries, got {first}"
    for _ in range(55):
        b.on_request()
    got = sum(bool(b.allow_retry()) for _ in range(50))
    if got != 5:
        return f"55 requests should pay for 5 retries, got {got}"
    for _ in range(1000):
        b.on_request()
    got = sum(bool(b.allow_retry()) for _ in range(50))
    if got != 10:
        return f"the bucket must not grow past its cap of 10, got {got}"


def shed_rule():
    if p.should_shed(0, 10) or p.should_shed(9, 10):
        return "9 waiting at 10 requests/s is a 0.9 s wait: accept"
    if not p.should_shed(11, 10):
        return "11 waiting at 10 requests/s is a 1.1 s wait: refuse"
    if p.should_shed(11, 20):
        return "a faster engine clears the same queue sooner: use engine_rps"


def fleet_breaker():
    r = sim.black_hole(retries="now", breaker=p.CircuitBreaker)
    sim.show_black_hole("retries + your breaker", r)
    if r["errors"] > 0.01:
        return f"{r['errors']:.1%} of users failed, should be under 1%"


def fleet_budget():
    r = sim.spike(retries="backoff", budget=p.RetryBudget())
    sim.show_spike("backoff + your budget", r)
    if r["recovered"] is None:
        return "the fleet never recovered"


def fleet_shed():
    r = sim.spike(retries="backoff", should_shed=p.should_shed)
    sim.show_spike("backoff + your shedding", r)
    if r["wasted"] > 0.01 or r["after"] < 0.95:
        return f"served {r['after']:.0%} after the spike with {r['wasted']:.0%} waste, should be over 95% and under 1%"


for name, fn in (("breaker opens", breaker_opens), ("breaker half-open", breaker_half_open),
                 ("budget", budget_limits), ("shedding rule", shed_rule)):
    test(name, fn)

print("One broken engine")
print(sim.BLACK_HOLE_HEAD)
sim.show_black_hole("retries, no breaker", sim.black_hole(retries="now"))
test("fleet with your breaker", fleet_breaker)
print("\nTen-second spike")
print(sim.SPIKE_HEAD)
sim.show_spike("backoff only", sim.spike(retries="backoff"))
test("fleet with your budget", fleet_budget)
test("fleet with your shedding", fleet_shed)

print()
if fails:
    print(f"FAIL ({len(fails)}/{len(fails) + done})")
    print("\n".join(fails))
    sys.exit(1)
print(f"PASS ({done}/{done})")
