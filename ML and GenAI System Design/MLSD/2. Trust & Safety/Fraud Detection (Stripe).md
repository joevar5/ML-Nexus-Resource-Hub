---
eyebrow: Case study · Trust & safety
hook: How do you stop a stolen card in under 100 ms?
highlight: under 100 ms
art: scatter
level: Advanced
knows:
  - gradient-boosted trees and neural nets on tabular data
  - precision, recall and PR curves
  - class imbalance
game: system-design/fraud-detection-stripe.game.json
---

# Fraud Detection (Stripe) System Design

A real-time risk system for a payments platform (similar to Stripe Radar) that scores every card payment before it is authorised, then allows it, challenges it (3D Secure), sends it to review, or blocks it. The goal is to stop fraud losses without declining good customers, because a false decline costs the merchant a sale and often the customer.

---

## 1. Requirements & System Constraints

### Business Objectives
*   **Core Goal:** Minimise fraud losses (stolen cards, card testing, account takeover) on card payments.
*   **The other side of the trade-off:** Minimise **false declines**. Blocking a good payment loses the sale, the margin and often the customer, and it can cost more in total than the fraud itself.
*   **Actions:** Allow, ask for a **3DS challenge** (the cardholder proves who they are), send to **manual review**, or **block**.
*   **Merchant control:** Merchants see a risk score with reasons and can add their own rules on top ("block if the card country isn't the shipping country").
*   **Scope:** Card-not-present payment fraud. Merchant fraud (fake businesses) and money laundering are out of scope.

### Technical & Scale Constraints
These are interview assumptions, not Stripe's published numbers.
*   **Scale:** ~100M payments per day ≈ **1,200 payments/s** on average, with 5–10× peaks (Black Friday, flash sales).
*   **Latency:** The score sits **inside the payment path**, before the card network authorises the charge. Budget: **< 100 ms p99** for features + model + rules.
*   **Imbalance:** Fraud is around **0.1%** of payments, so for every fraud there are about 1,000 good payments.
*   **Delayed labels:** The ground truth is a **chargeback** (the cardholder disputes the charge), which can arrive weeks or months later. Card network rules allow disputes for roughly 60–120 days.
*   **Network effect:** One card is used at many merchants. A card that failed at three shops this morning is a signal for the fourth.

---

## 2. Problem Formulation

### Business & ML Objective
*   **Business objective:** Maximise *(fraud dollars stopped) − (good revenue declined)*.
*   **ML objective:** Predict the probability that a payment will turn out fraudulent, then turn that probability into an action with a **cost-based policy**.

### Define Inputs and Outputs
*   **Input:** One payment attempt plus its context: amount, merchant, card, device, IP, email, and the history of each of those across the whole network.
*   **Output:** $P(\text{fraud} \mid \text{payment})$, shown to merchants as a 0–99 risk score with the top reasons ("IP country differs from card country", "card used at 6 merchants in 1 hour").

### Choose the ML Category
| Option | How it works | Verdict |
|---|---|---|
| Hand-written rules only | `if amount > 2000 and country != billing_country: block` | Rejected as the main defence: can't weigh hundreds of signals, fraudsters learn the rules. **Kept** as a fast override layer. |
| Unsupervised anomaly detection | Flag payments far from normal | Rejected as the main model: unusual ≠ fraud. Useful for brand-new attack types with no labels. |
| **Supervised binary classifier** | Learn $P(\text{fraud})$ from labelled past payments | **Chosen.** Chargebacks give real labels at very large volume. |

### Turning the probability into an action
A probability alone doesn't tell you what to do. A $5 coffee and a $3,000 laptop at the same score deserve different decisions. Block when the expected fraud loss is larger than what you lose by declining:

$$\text{block if } \; p \cdot (\text{amount} + \text{dispute fee}) \;>\; (1 - p) \cdot \text{margin} \cdot \text{amount}$$

In practice this becomes **score bands per merchant**:

| Score band | Action | Why |
|---|---|---|
| Low | Allow | Almost all good. |
| Middle | 3DS challenge or manual review | Uncertain: add friction instead of a hard decline. A passed 3DS also shifts liability to the issuer. |
| High | Block | Expected loss clearly beats lost margin. |

---

## 3. Data Preparation & Engineering

### Data Sources
*   **Payment events:** amount, currency, merchant category code (MCC), card BIN (issuer, country, card type), billing and shipping address, timestamp.
*   **Authorisation results:** issuer approve/decline codes, CVC and address check (AVS) results.
*   **Device and session:** IP, device fingerprint, browser, time spent on the checkout page, how the card number was typed (pasted vs typed).
*   **Labels:** chargebacks with a fraud reason code, issuer **early fraud warnings** (arrive in days, not weeks), refunds the merchant marked as fraud, manual review outcomes.

### Labelling: wait for labels to mature
*   **Positive:** a fraud chargeback or an early fraud warning.
*   **Negative:** no fraud signal after a **maturity window** (e.g., 90 days).
*   Payments from the last few weeks have **incomplete labels**: many frauds there are still labelled good. Training on them teaches the model that new fraud patterns are safe. Train on matured windows; use early fraud warnings to shorten the wait.

### Feature Engineering
#### Step 1: Payment features
Amount (log-scaled and relative to the merchant's usual amount), currency, MCC, hour of day, card BIN country vs IP country vs shipping country.

#### Step 2: Velocity features (the most important family)
Counts and sums over sliding windows, keyed by card, IP, device, email and merchant:
*   Payments from this **card** in the last 1 min / 1 h / 24 h.
*   **Distinct cards** seen from this **IP** or **device** in the last hour (card testing shows up here: one IP, hundreds of cards).
*   Distinct **merchants** this card was used at today.
*   Decline rate for this card in the last hour.

Card testing is the classic example: a bot tries 800 stolen numbers with $1 charges from one IP in 10 minutes. Each payment alone looks harmless; `distinct_cards_per_ip_1h = 800` does not.

#### Step 3: Network features
How the card, email and device behaved at **other merchants**: first time seen on the network, past disputes, fraud rate of this BIN range. This is the advantage a payments network has over a single merchant.

#### Step 4: Merchant features
Merchant's historical fraud rate, typical ticket size, business type, account age.

#### Step 5: Embeddings
Learned embeddings for high-cardinality IDs (BIN, MCC, email domain), so the model can generalise across similar values.

#### Freshness and point-in-time correctness
| Feature family | Computed by | Freshness |
|---|---|---|
| Payment fields | The request itself | Instant |
| Velocity counts | Stream processor (e.g., Kafka + Flink) → online key-value store | Seconds |
| Network and merchant history | Daily batch jobs → online store | Hours |

Training must use each feature **as it was at payment time** (point-in-time joins). Using a count that includes later payments leaks the future and inflates offline metrics (**train/serve skew**).

---

## 4. Model Development & Training

### Model Selection
*   **Baseline:** Logistic regression. Fast, explainable, weak on feature interactions.
*   **Gradient-boosted trees (XGBoost, LightGBM):** The usual strong choice on tabular data. Handle missing values and mixed scales well, give feature importances for explanations.
*   **Deep neural network:** Scales better with more data and features, and learns embeddings for IDs. Stripe has written that Radar moved from an XGBoost + DNN ensemble to a single DNN, which made training faster and adding features easier.
*   **In the interview:** start with GBDT, explain when you'd move to a DNN (data volume, many high-cardinality features, faster iteration).

### Constructing the Dataset
*   **Out-of-time split:** train on months 1–6, validate on month 7, test on month 8. Never a random split: fraud rings span many payments, and shuffling leaks their future behaviour into training.
*   **Imbalance:** down-sample good payments (e.g., keep 10%) and **re-weight** them by 10 in the loss so probabilities stay calibrated.

### Loss Function
Weighted binary cross-entropy (optionally **dollar-weighted**, so a missed $3,000 fraud costs more than a missed $5 one):

$$L = -\frac{1}{N}\sum_i w_i \left[ y_i \log p_i + (1-y_i)\log(1-p_i) \right]$$

### Calibration
Thresholds and the cost formula assume $p$ is a real probability. After down-sampling, check calibration (reliability plot) and fix it with Platt scaling or isotonic regression.

### The selection-bias problem
Blocked payments never reach the card network, so they never get a chargeback or a label. Retraining only on allowed payments removes the riskiest region from the data, and each new model gets slightly worse.
*   **Fix: a random holdback.** Let a tiny random share of would-be-blocked payments through (and cover the loss as the cost of learning).
*   Weight each by $1 / P(\text{allowed})$ (**inverse propensity weighting**) to get unbiased estimates of precision and recall for the whole policy.

---

## 5. Evaluation

### Offline Metrics
Computed on a later, out-of-time test set:
*   **PR-AUC:** Focuses on the rare fraud class. ROC-AUC looks great even for weak models when negatives dominate.
*   **Recall at a fixed block rate:** "At 0.1% of payments blocked, how much fraud do we stop?" This is how the business thinks.
*   **Dollar-weighted recall:** Share of fraud *dollars* caught, not just fraud count.
*   **Calibration error:** Needed because merchants and the policy read the score as a probability.

### Online Metrics
*   **Fraud loss rate:** Fraud dollars ÷ total volume (in basis points).
*   **False decline rate:** Measured on the random holdback.
*   **Dispute rate:** Card networks fine merchants above a threshold, so merchants watch this closely.
*   **Authorisation rate and 3DS conversion:** How many challenged customers complete the payment.
*   **Latency p99:** Must stay under the budget, or checkout slows down for everyone.

New models run in **shadow mode** first (score live traffic, take no action), then ramp through an A/B test.

---

## 6. System Architecture & Serving

**Connection:** Payment arrives → features are looked up (most already precomputed by the stream) → one model scores → the decision engine applies merchant rules and cost bands → the action goes back before authorisation. Offline, labels mature and flow into retraining.

```mermaid
graph LR
    P["Payment API"] --> S["Risk Scoring Service"]
    F[("Online feature store")] --> S
    M["Fraud model"] --> S
    S --> D["Decision engine<br/>(merchant rules + cost bands)"]
    D -->|"Low"| A["Allow → card network"]
    D -->|"Middle"| C["3DS challenge / manual review"]
    D -->|"High"| B["Block"]
    E["Payment event stream"] --> SP["Stream processor<br/>(velocity counts)"] --> F
    E --> L[("Data lake")]
    X["Chargebacks + early fraud warnings"] --> J["Label joiner<br/>(maturity window)"]
    L --> J --> T["Training + validation"] --> M
    D -.->|"Random holdback"| A
```

### Components
1.  **Risk Scoring Service:** Builds the feature vector (request fields + online store lookups) and calls the model. Budget: ~20 ms features, ~10 ms model.
2.  **Online feature store:** Key-value store (e.g., Redis) holding velocity counts updated by the stream processor, plus batch-computed network and merchant features.
3.  **Fraud model:** A single GBDT or DNN served in-process or on a model server. One model, not an ensemble of ten, to keep latency predictable.
4.  **Decision engine:** Applies merchant rules, cost bands and the random holdback, and returns the action plus top reasons.
5.  **Review and 3DS:** Middle-band payments get friction instead of a hard decline. Review outcomes become high-quality labels.
6.  **Label joiner and training:** Joins chargebacks and early fraud warnings to payments after the maturity window, builds point-in-time features, retrains, and validates in shadow mode.

---

## 7. Interview Deep Dives (What Is Really Needed)

### Scale math (say it out loud)
*   100M payments/day ÷ 86,400 s ≈ **1,200/s** average, ~10K/s at peak.
*   At 0.1% fraud, that's ~100K fraudulent payments a day: plenty to train on, even though the class is rare.
*   Every millisecond of the budget is spent on every payment, so features must be **precomputed**, not computed at request time.

### Delayed labels
Recent data is mislabelled (fraud not yet disputed). Train on matured windows, use early fraud warnings, and accept that the model is always a few weeks behind the newest attacks. Fast **rules** fill that gap.

### Selection bias from blocking
The model decides which payments get labels. Without a random holdback and propensity weighting, offline metrics are biased and retraining slowly degrades the model.

### Adversarial drift
Fraudsters probe the system and change tactics within days.
*   **Monitor** score distribution, feature distributions and caught rate daily.
*   **Respond in hours** with rules, in days with retraining.
*   **Retrain frequently** (e.g., weekly) and ship through shadow mode.

### Cold start
A new merchant has no history and a new card has never been seen. Network features (card, email, device history at other merchants) and merchant-category priors carry the score until history builds.

### Explainability
Merchants need reasons to trust a block and to write good rules. Return the top contributing features (e.g., from SHAP values) with each score.

### Failure modes to mention
*   **Card testing bursts:** cheap $1 attempts. Rate-limit by IP and device on top of the model.
*   **Account takeover:** a real customer's saved card used from a new device. Device and behaviour features matter most.
*   **Friendly fraud:** the real cardholder disputes a purchase they made. Noisy positive labels; separate by dispute reason code.
*   **Feature store outage:** fall back to a simpler model on request-only features rather than allowing or blocking everything.
*   **Over-blocking:** invisible without the holdback. Track the false decline rate.

### Suggested time split for a 45-minute interview
| Part | Time | Focus |
|---|---|---|
| Clarify requirements | 5 min | Fraud types, latency budget, cost of a false decline, label delay |
| Framing | 7 min | Supervised classifier + rules, cost-based decision bands |
| Data and features | 12 min | Velocity features, network features, label maturity, point-in-time joins |
| Model and evaluation | 10 min | GBDT vs DNN, out-of-time split, PR-AUC, calibration |
| Serving and deep dives | 11 min | Latency budget, holdback, drift, cold start |

---

## 8. Other Talking Points
*   Graph features: link cards, emails, devices and IPs into a graph to find fraud rings.
*   Sequence models over a card's or customer's recent events.
*   Merchant-specific fine-tuning or per-merchant thresholds learned from their margins.
*   Active learning to choose which payments go to manual review.
*   Fairness: make sure features like country or IP range don't decline whole regions unfairly.

---

## Source
Stripe engineering blog, *How we built it: Stripe Radar*; Stripe Radar documentation; general payments fraud practice.
