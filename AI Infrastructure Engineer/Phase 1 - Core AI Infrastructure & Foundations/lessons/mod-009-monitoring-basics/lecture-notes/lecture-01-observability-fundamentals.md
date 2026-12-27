---
hook: "Your model API is slow, and a customer noticed before you did. This lesson makes sure that happens only once."
highlight: "before you did"
level: Beginner
knows:
  - how to run a small web API (Mission 1)
  - what a log line looks like
---

# Lecture 01: Observability Fundamentals

## Learning Objectives

By the end of this lesson, you will be able to:

- Tell metrics, logs and traces apart, and know which one to open first
- Read a percentile such as p95, and say why an average is not enough
- Set a target for your service and work out its error budget
- Decide which problems should wake someone up
- Name what an AI service needs on top of a normal one

---

## 1. The story: forty slow minutes

In Mission 1 you built an API that takes a photo and returns a label. Say 200 people use it every second.

One Tuesday at 14:00, it gets slow. Nothing crashes. At 14:40 a customer writes: "Your app is broken."

You now have two questions, and they need different tools:

- **Is something wrong?** **Monitoring** answers this. You choose some numbers in advance, watch them, and get a message when one looks bad.
- **Why is it wrong?** **Observability** answers this. It means your service leaves enough evidence to explain a problem you never thought of.

With monitoring, you would have known at 14:02. With observability, you would have found the cause by 14:10. The rest of this lesson builds both.

---

## 2. Three kinds of evidence

| | What it is | From our story | Good for |
|---|---|---|---|
| **Metric** | a number, measured again and again | "requests take 1.8 s" | seeing *that* something changed, and when |
| **Log** | one line about one event | "14:01 cache is off, loading from disk" | seeing *what* happened |
| **Trace** | the path of one request through every service, with the time spent in each | "1.5 s of the 1.8 s was spent fetching the photo" | seeing *where* the time went |

Use them in that order. The metric tells you when it started. The trace tells you which part is slow. The log of that part tells you why: someone turned the cache off at 14:00.

To jump from one to the other, each request gets an ID, called a **trace ID**. Every service writes it in its logs. Search for one ID, and you see everything that happened to that one request.

---

## 3. Averages lie, so use percentiles

**Latency** is how long one request takes. Here are ten requests, sorted, in milliseconds:

```text
90  95  100  100  105  110  110  115  120  2000
```

The average is 294 ms. But nobody waited 294 ms. Nine people waited about 100 ms, and one waited two seconds.

A **percentile** tells you what most people get:

- **p50** is the middle: half of the requests were faster. Here it is about 105 ms.
- **p95** means 95 out of 100 requests were faster than this.
- **p99** means 99 out of 100 were faster.

The slow end, p95 and p99, is called the **tail**. It matters because a person who makes 20 requests a day will meet a p95-slow one about once a day.

---

## 4. Four numbers to start with

Which numbers should you watch? Google's engineers suggest four, called the **golden signals**. They fit almost any service:

| Signal | The question | For the photo API |
|---|---|---|
| **Latency** | How long do requests take? | p95 time for `/predict` |
| **Traffic** | How many are there? | requests per second |
| **Errors** | How many fail? | share of answers with a 5xx code |
| **Saturation** | How full is it? | GPU use, and requests waiting in line |

Saturation often warns you first. When the line of waiting requests grows, latency goes up a little later.

> [!TIP]
> A metric can have **labels**, such as `version="v2"`, so you can split it. Use labels with only a few possible values. A label like `user_id` creates a new series of numbers for every user, and that can bring your monitoring down. This problem is called **high cardinality**.

---

## 5. How good is good enough?

Is a p95 of 300 ms fine or terrible? Decide before the bad day. Three short names help:

- **SLI**, the *indicator*: what you measure. "The share of requests answered in under 500 ms."
- **SLO**, the *objective*: the target you set for yourself. "99.5% of them, over 30 days."
- **SLA**, the *agreement*: a promise to customers in a contract, with a penalty if you break it.

### The error budget

A target of 99.5% means that 0.5% may go wrong. That is your **error budget**:

```text
30 days = 720 hours
0.5% of 720 hours = 3.6 hours of trouble per month
```

Our Tuesday took 40 minutes, about a fifth of the month's budget. Is there plenty left? Ship new features. Is it almost gone? Slow down and fix what keeps breaking.

### The burn rate

The **burn rate** says how fast you are using the budget up. At 1x, it lasts exactly the 30 days. At 10x, it is gone in 3 days. So a high burn rate is a good reason to wake someone, and a low one can wait until morning.

---

## 6. When should it wake someone up?

An **alert** is a message sent to a person. Send too many and people stop reading them. That is called **alert fatigue**, and it is how real problems get missed.

Before you add an alert, ask three questions:

1. **Are users hurt?** "p95 is above 2 seconds" hurts. "CPU is at 90%" may be perfectly fine.
2. **Is there something to do right now?** If not, put it on a dashboard instead.
3. **Does the message say what to do?** Link a **runbook**: a short page with the first steps for this alert.

A good one reads like this:

```text
Photo API is slow: p95 is 1.8 s (limit 0.5 s) for 10 minutes.
Budget burn rate: 12x. Dashboard and first steps: <link>
```

---

## 7. Logs a computer can search

A person can read this line. A computer can't search it well:

```text
Failed to tag photo with model v2 after 347ms
```

Write each log as JSON, with a name for each field. This is called **structured logging**:

```json
{"time": "14:01:07", "level": "ERROR", "event": "tag_failed",
 "model_version": "v2", "latency_ms": 347, "trace_id": "c7509a0d"}
```

Now you can ask for "all errors from model v2 slower than 300 ms". Leave out passwords, faces, names and anything else that is private, and decide how long you keep logs.

---

## 8. What is different about AI

A normal service is either right or broken. A model can be fast, answer every request, and still be **wrong**. All four golden signals would look perfect. So add these:

| Watch | Why | Example |
|---|---|---|
| **Model quality** | the answers can get worse | share of labels that users correct |
| **Data drift** | the photos change, and the model has never seen the new kind | many night photos, but it learned from daylight |
| **GPU use and memory** | a GPU is the most expensive part, and the first to fill up | waiting requests per GPU |
| **Cost** | a small change can double the bill | dollars per 1,000 photos |

Often you can't measure quality at once, because nobody tells you the right label. Then watch something close to it, such as how often users change the label. **PSI** (Population Stability Index) is one number for drift: it compares today's inputs with the training data. Above 0.2 usually means a big change. [Lecture 04](lecture-04-logging-alerting-ml-monitoring.md) uses it.

---

## 9. The tools, in one table

You will use these in the next three lessons.

| Job | Tool in this module | You may also meet |
|---|---|---|
| Collect metrics | Prometheus | Datadog, CloudWatch |
| Draw dashboards | Grafana | Datadog, New Relic |
| Store logs | Loki | Elasticsearch, Splunk |
| Follow requests | OpenTelemetry with Tempo | Jaeger, Honeycomb |
| Send alerts | Alertmanager | PagerDuty, Opsgenie |
| Check for drift | Evidently | Arize, WhyLabs |

---

## Remember this

1. A **metric** says that something changed, a **trace** says where, and a **log** says why.
2. Look at **p95**, not the average, and set a target (an **SLO**) before things go wrong.
3. Wake a person only when users are hurt and there is something to do.

**Next:** [Lecture 02: Prometheus](lecture-02-prometheus-metrics-pipeline.md), where you collect the first real numbers. To see all of this in one place, play the [Monitoring Build Lab](../build-lab/monitoring-build-lab.md).
