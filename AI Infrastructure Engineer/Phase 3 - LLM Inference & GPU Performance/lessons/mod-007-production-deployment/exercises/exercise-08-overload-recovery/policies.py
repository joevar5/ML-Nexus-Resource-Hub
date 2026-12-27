"""Ex 08: the three defenses. Fill in each one, then run `python check.py`."""
from __future__ import annotations


class CircuitBreaker:
    """One per engine. It stops traffic to an engine that keeps failing.

    closed     normal: let requests through and count failures in a row
    open       after `threshold` failures in a row: let nothing through for `cooldown` seconds
    half-open  after the cooldown: let ONE trial request through, and hold the rest until its result is known.
               Success closes the breaker. Failure opens it for another cooldown.
    """

    def __init__(self, threshold: int = 3, cooldown: float = 5.0):
        self.threshold, self.cooldown = threshold, cooldown
        # your state here

    def allow(self, now: float) -> bool:
        """May the router send this engine a request at time `now`? In half-open, asking uses up the trial."""
        raise NotImplementedError

    def record(self, ok: bool, now: float) -> None:
        """A request to this engine finished. A success resets the count of failures in a row.
        A late result, from before the breaker opened, can still arrive. Treat it like any other."""
        raise NotImplementedError


class RetryBudget:
    """One for the whole fleet. Retries may be at most `ratio` of recent requests.

    A simple way: a bucket of tokens. Every new request adds `ratio` tokens, up to `cap`. Every retry needs a
    whole token and spends it. The bucket starts full.
    """

    def __init__(self, ratio: float = 0.1, cap: float = 10):
        self.ratio, self.cap = ratio, cap
        # your state here

    def on_request(self) -> None:
        raise NotImplementedError

    def allow_retry(self) -> bool:
        raise NotImplementedError


def should_shed(queued: int, engine_rps: float, max_wait_s: float = 1.0) -> bool:
    """True if a new request should be refused now (HTTP 429), because it would wait longer than `max_wait_s`.

    `queued` requests are ahead of it, and the engine finishes `engine_rps` requests per second.
    """
    raise NotImplementedError
