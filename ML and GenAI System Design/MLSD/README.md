---
level: Intermediate
read: 2
scenes: system-design/mlsd-overview.scenes.json
knows:
  - binary classification and cross-entropy loss
  - embeddings and similarity search
  - precision, recall and ranking metrics like nDCG
---

# Machine Learning System Design (MLSD)

**Why this track.** Recommendation, search, ads and moderation systems all share one shape: narrow a huge pool fast, score what's left carefully, and measure the result against a business goal. Each case study here works through that shape with real numbers and the trade-off every number forces.

**By the end you can:**

- Turn a vague product ask into an ML objective, inputs and outputs
- Pick a two-stage design when the catalog is too big to score per request
- Choose between batch and online prediction from the latency budget
- Pick offline and online metrics that match the business goal

---

## 1. The framework

<ol class="step-list">
  <li><a href="0.%20Foundations/ML%20System%20Design%20Framework.md"><b>ML System Design Framework</b><span>The seven steps every case study below follows, from requirements to monitoring.</span><em>Watch it</em></a></li>
</ol>

---

## 2. Case studies

Each page ends with a **Design it** game: grow the system from a pilot to full scale and pick the part that fixes each break.

<ol class="step-list">
  <li><a href="1.%20Recommendation%20&%20Personalization/Video%20Recommendation%20System.md"><b>Video Recommendation System Design</b><span>10 billion videos to one homepage in 200 ms: retrieval, ranking, two-tower cold start, watch time.</span><em>Design it</em></a></li>
  <li><a href="1.%20Recommendation%20&%20Personalization/People%20You%20May%20Know.md"><b>People You May Know (PYMK) System Design</b><span>Edge prediction on a 1B-user graph, friends-of-friends candidates, nightly GNN scoring.</span><em>Design it</em></a></li>
  <li><a href="2.%20Trust%20&%20Safety/Fraud%20Detection%20(Stripe).md"><b>Fraud Detection (Stripe) System Design</b><span>Score every payment in under 100 ms: velocity features, delayed chargeback labels, cost-based decisions, a random holdback.</span><em>Design it</em></a></li>
  <li><a href="2.%20Trust%20&%20Safety/Harmful%20Content%20Detection.md"><b>Harmful Content Detection System Design</b><span>500M posts a day: one multi-task model, per-class thresholds, human review for the unsure middle.</span><em>Design it</em></a></li>
</ol>

---

## Coming next

YouTube video search, ads ranking, object detection and demand forecasting are in progress and will be listed here when they're finished.

Looking for LLM-powered systems instead? Go to **[GenAI System Design](../GENAI%20SD/README.md)**.
