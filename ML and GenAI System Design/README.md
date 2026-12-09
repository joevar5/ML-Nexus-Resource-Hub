---
level: Intermediate
read: 2
eyebrow: Start here
hook: Turn "we should use ML for this" into a system that ships.
highlight: a system that ships
art: pipeline
scenes: system-design/ml-genai-system-design.scenes.json
knows:
  - what training, a model and a prediction are
  - basic metrics: precision, recall, accuracy
---

# ML & GenAI System Design

**What this track is.** Free, end-to-end system designs for the questions you get in ML interviews: "design YouTube's homepage", "design a RAG bot over our docs". Every design follows the same framework and ends with a **Design it** game where you build the architecture yourself.

**Why it matters.** Most prep material is either a shallow blog post that skips the trade-offs or locked behind a paywall. These designs spell out the numbers (10 billion videos, a 200 ms budget, 5M pages) and the decision each number forces.

---

## 1. Learn the framework

Read this first. Every case study below walks the same seven steps, from requirements to monitoring.

<ol class="step-list">
  <li><a href="MLSD/0.%20Foundations/ML%20System%20Design%20Framework.md"><b>ML System Design Framework</b><span>Seven steps, one example: a video homepage from "recommend videos" to a monitored system.</span><em>Watch it</em></a></li>
</ol>

---

## 2. Track 1: MLSD, classic ML systems

Models that predict a score, then rank or filter by it.

<ol class="step-list">
  <li><a href="MLSD/README.md"><b>MLSD overview</b><span>How the case studies are organised, and what each one teaches.</span><em>Watch it</em></a></li>
  <li><a href="MLSD/1.%20Recommendation%20&%20Personalization/Video%20Recommendation%20System.md"><b>Video Recommendation System</b><span>10 billion videos to one homepage in 200 ms.</span><em>Design it</em></a></li>
  <li><a href="MLSD/1.%20Recommendation%20&%20Personalization/People%20You%20May%20Know.md"><b>People You May Know</b><span>Friend suggestions for 300M daily users, scored overnight.</span><em>Design it</em></a></li>
  <li><a href="MLSD/2.%20Trust%20&%20Safety/Fraud%20Detection%20(Stripe).md"><b>Fraud Detection (Stripe)</b><span>Stop a stolen card in under 100 ms without declining good customers.</span><em>Design it</em></a></li>
  <li><a href="MLSD/2.%20Trust%20&%20Safety/Harmful%20Content%20Detection.md"><b>Harmful Content Detection</b><span>Catch harm in 500M posts a day without removing good ones.</span><em>Design it</em></a></li>
</ol>

---

## 3. Track 2: GenAI SD, LLM-powered systems

Models that generate text, so they must be grounded, fast and safe.

<ol class="step-list">
  <li><a href="GENAI%20SD/README.md"><b>GenAI SD overview</b><span>What changes when the model writes the answer.</span><em>Watch it</em></a></li>
  <li><a href="GENAI%20SD/Retrieval-Augmented%20Generation.md"><b>Retrieval-Augmented Generation (RAG)</b><span>Answer from 5M PDF pages and cite the source.</span><em>Design it</em></a></li>
  <li><a href="GENAI%20SD/Gmail%20Smart%20Compose.md"><b>Gmail Smart Compose</b><span>Finish the sentence for 1.8B users in ~100 ms.</span><em>Design it</em></a></li>
</ol>

---

## Coming next

Search & retrieval, ads ranking, computer vision and forecasting designs are in progress and will appear here when they're finished.
