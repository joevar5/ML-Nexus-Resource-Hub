# Module 06: MLOps & Experiment Tracking - Quiz

## Instructions
- This quiz covers the four lessons in this module: MLflow tracking, model registry, CI/CD for models, and deployment strategies
- 11 questions: 9 to click, and 2 short answers to check yourself
- Passing score: 80% (8/9 correct)

---

## Section 1: Experiment Tracking (Questions 1-3)

### Question 1
What information should be logged during ML experiments? (Select all that apply)

A) Hyperparameters
B) Evaluation metrics
C) Training duration
D) Dataset version
E) All of the above

**Answer:** E
**Explanation:** To repeat a run or compare two of them, you need what went in (hyperparameters, dataset version) and what came out (metrics, training time). If one is missing, you can't tell why one run beat another.

---

### Question 2
What is the purpose of experiment tagging in MLflow?

A) To organize and filter experiments
B) To improve model accuracy
C) To reduce storage costs
D) To automatically deploy models

**Answer:** A
**Explanation:** Tags are labels, such as the team, the model type or "candidate for production". You search and filter runs by them later. They don't change training, storage or deployment.

---

### Question 3 (Short Answer)
Explain the difference between logging parameters and logging metrics in MLflow.

**Answer:** Parameters are input values that configure the training process (e.g., learning rate, batch size) and are logged once at the start. Metrics are output values that measure model performance (e.g., accuracy, loss) and can be logged multiple times throughout training to track progress.

---

## Section 2: CI/CD for ML (Questions 4-7)

### Question 4
How does CI/CD for ML differ from traditional software CI/CD?

A) It includes data validation steps
B) It tests model performance, not just code correctness
C) It versions data and models in addition to code
D) All of the above

**Answer:** D
**Explanation:** In normal software, the same code gives the same behaviour. A model also depends on its data and its training, so the pipeline has to check the data, test how good the model is, and version all three: code, data and model.

---

### Question 5
What should be included in automated ML tests? (Select all that apply)

A) Data schema validation
B) Model performance thresholds
C) Inference latency checks
D) Model fairness tests
E) All of the above

**Answer:** E
**Explanation:** Each check catches a different failure. Schema checks catch broken data, thresholds catch a worse model, latency checks catch a slow one, and fairness tests catch a model that treats some groups worse. A model can pass three of these and still fail the fourth.

---

### Question 6
In a deployment gate for ML models, what criteria might prevent a model from being deployed?

A) Performance regression compared to current production model
B) Exceeds latency thresholds
C) Fails fairness checks
D) All of the above

**Answer:** D
**Explanation:** A gate stops the release if any one check fails. A more accurate model is still a bad release if it's too slow or unfair.

---

### Question 7 (Short Answer)
Explain what a "canary deployment" is and why it's useful for ML models.

**Answer:** A canary deployment gradually routes a small percentage of traffic (e.g., 10%) to a new model version while keeping most traffic on the existing version. This allows monitoring of the new model's performance in production with real traffic before fully rolling it out. If issues are detected, you can quickly rollback with minimal impact.

---

## Section 3: Model Deployment (Questions 8-11)

### Question 8
Which deployment pattern is best for making predictions on large datasets that don't require immediate results?

A) Real-time serving
B) Batch inference
C) Stream processing
D) Edge deployment

**Answer:** B
**Explanation:** Nobody is waiting for the answer, so you can process the whole dataset in large batches on a schedule. That keeps the hardware busy and costs less than keeping a real-time service running.

---

### Question 9
What is the primary benefit of model quantization?

A) Increases model accuracy
B) Reduces model size and improves inference speed
C) Makes models easier to train
D) Improves data quality

**Answer:** B
**Explanation:** Quantization stores the weights with fewer bits, for example INT8 instead of FP32. The model takes less memory, and less data has to move for each prediction. Accuracy usually drops a little, so measure it before you ship.

---

### Question 10 (True/False)
Horizontal Pod Autoscaling in Kubernetes can automatically scale ML model serving pods based on CPU, memory, and custom metrics like request rate.

A) True
B) False

**Answer:** A
**Explanation:** CPU and memory work out of the box with the metrics server. Request rate is a custom metric, so you also need an adapter, such as the Prometheus Adapter or KEDA, to pass it to the autoscaler.

---

### Question 11
Which model serving protocol is typically faster for high-throughput scenarios?

A) REST API
B) gRPC
C) GraphQL
D) WebSockets

**Answer:** B
**Explanation:** gRPC sends compact binary messages (Protocol Buffers) and runs many requests over one HTTP/2 connection. REST usually sends JSON text, which is larger and slower to read. REST is still easier to debug and to call from a browser.

---

## Scoring Guide

- 9 questions to click, 1 point each (9 points)
- Passing score: 80% (8/9)
