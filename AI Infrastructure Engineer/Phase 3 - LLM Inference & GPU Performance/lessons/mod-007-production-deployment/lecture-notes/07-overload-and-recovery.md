---
level: Advanced
hook: A ten-second spike took the service down. The spike ended, and the service stayed down.
highlight: stayed down
scenes: infra/p3-07-overload-and-recovery.scenes.json
---
# Lecture 07: Overload and Recovery

## Learning Objectives

By the end of this lesson, you will be able to:

- Work out how long a queue takes to drain after a spike
- Explain how retries keep a service down after the traffic is back to normal
- Refuse work early, and say why that serves more people
- Stop a broken engine from attracting traffic with a circuit breaker

## 1. The idea: a busy coffee shop

A coffee shop has four baristas. A bus stops outside, and the line suddenly goes out of the door.

People at the back give up and leave, but their orders are already in. The baristas keep making drinks that nobody will collect. Then the same people come back and order again. The bus is long gone, and the shop is still stuck.

An LLM service gets stuck in the same way:

| Coffee shop | LLM service |
|---|---|
| Baristas | Engines (GPU servers running the model) |
| The line | The queue of waiting requests |
| Leaving the line | A **timeout**: the client stops waiting |
| Ordering again | A **retry**: the client sends the request again |

Lecture 06 planned for the busiest hour. This lesson is about the day you go past the plan.

All numbers below come from a small simulator that you can run yourself in part 7. They show the pattern. Your own service will give different numbers.

## 2. Why the queue drains slowly

Our service has 4 engines, and each finishes 10 requests per second. Together they finish **40 per second**. Normal traffic is **30 per second**, so nobody waits.

Then traffic jumps to 90 per second for ten seconds:

1. Every second, 90 requests come in and 40 are finished. The queue grows by **50 per second**.
2. After ten seconds, about **500 requests** are waiting.
3. Traffic goes back to 30 per second. The engines can still finish 40, so they have only **10 per second** to spare.
4. Clearing the queue takes 500 ÷ 10 = **50 seconds**.

A ten-second spike costs about a minute. The engines ran at full speed the whole time, but only a quarter of that speed was spare.

<figure class="viz">
<svg viewBox="0 0 340 196" role="img" aria-label="Line chart of waiting requests over 100 seconds. A spike runs from second 20 to 30. With retries the queue passes 1,000 by second 34 and keeps growing. Without retries it peaks near 455 and is empty by about second 78. When requests are refused early it stays near 44."><rect class="a" x="100" y="22" width="28" height="128" style="stroke:none;opacity:.55"/><text class="s" x="114" y="14" text-anchor="middle">spike</text><path class="gl" d="M44 150H324"/><text class="s" x="38" y="154" text-anchor="end">0</text><path class="gl" d="M44 86H324"/><text class="s" x="38" y="90" text-anchor="end">500</text><path class="gl" d="M44 22H324"/><text class="s" x="38" y="26" text-anchor="end">1,000</text><text class="s" x="44" y="166" text-anchor="middle">0</text><text class="s" x="100" y="166" text-anchor="middle">20</text><text class="s" x="156" y="166" text-anchor="middle">40</text><text class="s" x="212" y="166" text-anchor="middle">60</text><text class="s" x="268" y="166" text-anchor="middle">80</text><text class="s" x="324" y="166" text-anchor="middle">100</text><text class="s" x="184" y="184" text-anchor="middle">seconds</text><polyline points="44,150 50,150 55,150 61,150 66,150 72,150 78,150 83,150 89,150 94,150 100,150 106,137 111,129 117,114 122,104 128,92 134,94 139,96 145,99 150,100 156,101 162,103 167,105 173,108 178,110 184,112 190,115 195,117 201,118 206,121 212,126 218,129 223,131 229,131 234,135 240,138 246,140 251,144 257,147 262,150 268,150 274,150 279,150 285,150 290,150 296,150 302,150 307,150 313,150 318,150 324,150" fill="none" stroke="#8a8a8a" stroke-width="2"/><polyline points="44,150 50,150 55,150 61,150 66,150 72,150 78,150 83,150 89,150 94,150 100,150 106,144 111,144 117,144 122,144 128,144 134,144 139,144 145,144 150,144 156,144 162,144 167,145 173,144 178,145 184,145 190,144 195,145 201,144 206,144 212,146 218,146 223,145 229,144 234,148 240,150 246,150 251,150 257,150 262,150 268,150 274,150 279,150 285,150 290,150 296,150 302,150 307,150 313,150 318,150 324,150" fill="none" stroke="#10b981" stroke-width="2"/><polyline class="al" points="44,150 50,150 55,150 61,150 66,150 72,150 78,150 83,150 89,150 94,150 100,150 106,137 111,129 117,114 122,90 128,53 134,27 134,22" style="stroke-width:2.6"/><text class="ta" x="149" y="38">with retries: never drains</text><text class="t" x="176" y="80">no retries: empty at ~78 s</text><text class="t" x="140" y="139" style="fill:#10b981">refuse early</text></svg>
<figcaption>Waiting requests over time. The spike lasts from second 20 to 30. Look at the grey line for now. Parts 3 and 4 explain the other two.</figcaption>
</figure>

**Capacity can shrink too.** Long prompts fill the KV cache, so an engine runs fewer requests at once and finishes fewer per second. If that number drops below the arrival rate, the queue grows without any spike at all.

## 3. How retries keep it stuck

Users don't wait forever. In our service, they give up after 3 seconds without a first token. Then the app sends the request again, up to 5 more times.

vLLM stops a request when its connection closes, but that signal is easy to lose: one proxy that keeps its side open is enough ([Lecture 04](04-request-lifecycle-streaming.md) shows how to pass it on). In our service it gets lost, so the engine doesn't know that the user has left. Here is the loop:

1. The spike makes the wait longer than 3 seconds.
2. Users time out, and the app sends their requests again.
3. The engines work through the old copies first. Nobody reads those answers.
4. The new copies wait behind them, and time out too.

Each user now sends up to 6 requests. So 30 users per second become 30 × 6 = **180 requests per second**, and the engines can finish 40. The spike is over, but the retries alone are enough to keep the queue growing.

"Back to normal" counts from the end of the spike until at least 95% of users get an answer again.

| After the spike | Users served | Work wasted | Back to normal |
|---|---|---|---|
| No retries | 67% | 36% | 40 s later |
| Up to 5 retries | **0%** | **97%** | never |

This is called a **metastable failure**: the thing that started it is gone, but the system stays broken.

**Doesn't backoff fix this?** Backoff means waiting longer before each retry, with some randomness added. You should do it, because it stops everyone from retrying at the same moment. But it sends the same *number* of retries, just later. The table's second row already uses backoff.

## 4. Refuse early, and limit retries

**Refuse early.** Before a request joins the queue, estimate its wait:

`wait = requests ahead ÷ requests finished per second`

If the wait is too long, answer at once with HTTP 429, "try again later". This is called **load shedding**. A refusal takes no GPU time, and every request you do accept still has a user waiting for it.

Keep the limit well below the users' patience. We refuse above 1 second, and users leave after 3. With a limit of 3.5 seconds, the retry storm came straight back.

**Limit retries.** Give the whole service a **retry budget**: retries may add at most 10% on top of normal requests. A few failures still get their retry. When everything fails at once, the budget runs out and the storm can't build up.

The same spike, with one defense at a time:

| | Served in the spike | Served after | Work wasted | Back to normal |
|---|---|---|---|---|
| Backoff only | 26% | 0% | 97% | never |
| Backoff and a retry budget | 26% | 49% | 51% | 65 s later |
| Backoff and refusing early | **91%** | **100%** | **0%** | at once |

Refusing early serves more people. About half of the spike's users get an answer within 3 seconds. Most of the others are refused, try again, and get in later: usually after about 10 seconds, and after 41 at worst.

**Use both, but know the trade.** With both on, only 52% of the spike's users are served, because most refused users get no second try. In return, the queue clears at once, and almost nobody who comes after the spike is refused.

## 5. The broken engine that gets all the traffic

New problem, on a quiet day with 20 requests per second: one of the four engines breaks. It still answers every request, but always with an error, and within a few milliseconds.

The router sends each request to the engine with the least work. The broken engine is always finished, so it always looks the least busy. It gets almost everything.

| One broken engine out of four | Users who failed |
|---|---|
| No retries | 91% |
| Retry at once, up to 5 times | 90% |
| Retries + circuit breaker | **0%** |

Retrying at once doesn't help, because the router picks the same engine again.

A **circuit breaker** does. The router keeps one for each engine, and it has three states:

- **Closed:** all normal. Count the failures in a row.
- **Open:** 3 failures in a row, so send nothing for 5 seconds.
- **Half-open:** the 5 seconds are over, so send *one* test request. If it works, close the breaker. If it fails, open it again.

An engine that has just recovered shouldn't get its full traffic back before you know it works.

## 6. Use it in production

**Know what is safe to retry:**

| What happened | Retry? |
|---|---|
| 429 or 503 | Yes, after a pause, if the budget allows. Follow `Retry-After` if it's there |
| Error before the first token | Yes, but stop after about 3 attempts |
| Timeout | Cancel the first copy, then retry (Lecture 04) |
| Stream broke halfway | Not silently. The user has already read half of an answer |
| 400, a bad request | Never. It will fail again |

**Retry in one place only.** If the app, the gateway and the router each try 3 times, one request can turn into 3 × 3 × 3 = 27.

**Watch two numbers from Lecture 05 together.** If `vllm:num_requests_waiting` keeps rising while `vllm:num_requests_running` stays flat or falls, you are overloaded. Refuse or move work first, and tune later.

**If you are already stuck,** cut the traffic hard until the queue is empty, then let it back in slowly.

## 7. Practice and remember

**Run the lab.** [Exercise 08: Overload and Recovery](../exercises/exercise-08-overload-recovery/README.md) has the simulator behind this lesson. You write the circuit breaker, the retry budget and the refusal rule, and a checker grades them. It needs only Python and takes about an hour and a half.

**Remember this:**

1. A queue drains only as fast as your *spare* capacity.
2. Retries can keep a service down long after the cause is gone.
3. Refusing some requests quickly is how you keep serving the rest.

**Read the originals**

- [Metastable Failures in Distributed Systems](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf): the paper that named the pattern in part 3.
- [Google SRE Book: Handling Overload](https://sre.google/sre-book/handling-overload/): three attempts per request, a 10% retry budget, and retrying in one layer.
- [Google SRE Book: Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/): short queues, load shedding and recovery.
- [Azure: Circuit Breaker pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker): the three states in detail.

The idea of teaching this with a simulated spike and a broken engine comes from [AI Inference Engineering, From Scratch](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH) (MIT). The simulator and the numbers here are our own.
