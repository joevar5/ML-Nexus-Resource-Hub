# Module 009 Quiz: Monitoring & Observability

## Quiz Information

- **Module:** Monitoring & Observability Basics
- **Total Questions:** 50
- **Time Limit:** 90 minutes
- **Passing Score:** 80% (40/50 correct)
- **Topics Covered:**
  - Observability foundations, SLOs/SLA/error budgets
  - Prometheus architecture, exporters, PromQL, alerting
  - Grafana dashboards, templating, provisioning, alerting
  - Logging pipelines (Loki/Elasticsearch), structured logging, correlation
  - Incident response, ML-specific monitoring (drift, fairness, GPU usage)

## Instructions

1. Answer all questions; only one answer is correct unless explicitly stated.
2. Some scenario questions require selecting the best operational choice.
3. Explanations follow each answer to reinforce core concepts.

---

### Question 1
Which statement best differentiates monitoring from observability?

A) Monitoring focuses on logs; observability focuses on metrics.  
B) Monitoring answers whether the system is healthy; observability helps explain *why* it behaves a certain way.  
C) Monitoring is reactive; observability is proactive; both use the same data.  
D) Monitoring is only for servers and networks, which rarely change; observability is only for application code, which changes on every release.

**Correct Answer:** B  
**Explanation:** Monitoring checks predefined indicators, whereas observability enables understanding of internal state through signals like metrics, logs, and traces.

---

### Question 2
What is an error budget if the SLO is 99.5% availability over 30 days?

A) 0.5% downtime allowed (~3.6 hours)  
B) 0.5% uptime allowed (~3.6 hours)  
C) 99.5% uptime allowed (~28.5 days)  
D) 0.05% downtime allowed (~22 minutes)

**Correct Answer:** A  
**Explanation:** Error budget is the complement of the SLO. For 99.5%, 0.5% downtime ≈ 3.6 hours per 30-day window.

---

### Question 3
Which Prometheus component is responsible for storing metrics and evaluating rules?

A) Alertmanager  
B) Pushgateway  
C) Prometheus server  
D) Exporter

**Correct Answer:** C  
**Explanation:** Prometheus server scrapes targets, stores time series, and evaluates recording/alerting rules before forwarding alerts to Alertmanager.

---

### Question 4
When should the Prometheus Pushgateway be used?

A) For long-running services behind firewalls  
B) For short-lived batch jobs that cannot be scraped directly  
C) For exporting traces to Jaeger  
D) For scaling Prometheus sideways, by letting several servers share one set of targets

**Correct Answer:** B  
**Explanation:** Pushgateway buffers metrics from ephemeral jobs; it is not intended for long-running services or scaling.

---

### Question 5
Which PromQL function returns the per-second rate of a monotonically increasing counter over a range?

A) `increase()`  
B) `rate()`  
C) `avg_over_time()`  
D) `histogram_quantile()`

**Correct Answer:** B  
**Explanation:** `rate()` computes the per-second average rate for counters over the specified range vector; `increase()` returns the total increase, not per-second rate.

---

### Question 6
What is the primary risk of high-cardinality metrics in Prometheus?

A) Alerts become too sensitive  
B) Dashboards cannot display them  
C) TSDB memory usage and query performance degrade sharply  
D) Counters reset more often, so Prometheus can no longer calculate a correct rate

**Correct Answer:** C  
**Explanation:** Each unique label set increases series count; high cardinality inflates memory, storage, and query costs.

---

### Question 7
In Grafana, which feature allows the same dashboard to filter by environment, cluster, or team without duplicating panels?

A) Transformations  
B) Canvas panels  
C) Templating variables  
D) Dashboard permissions

**Correct Answer:** C  
**Explanation:** Variables (templating) enable parameterized queries so dashboards adapt to different contexts.

---

### Question 8
What is the benefit of provisioning Grafana dashboards as code?

A) It allows real-time editing without restart  
B) It enables Git-based version control and consistent deployment across environments  
C) It creates alert rules from every panel automatically, so nobody has to write or review them  
D) It converts PromQL to SQL

**Correct Answer:** B  
**Explanation:** Provisioning ensures dashboards are reproducible, reviewed via Git, and deployed via CI/CD or GitOps workflows.

---

### Question 9
In a Loki pipeline, which stage parses JSON fields so they can be used as labels or filters?

A) `docker {}`  
B) `json {}`  
C) `match {}`  
D) `drop {}`  

**Correct Answer:** B  
**Explanation:** The `json` stage extracts fields from structured logs, enabling filtering by keys like `level` or `trace_id`.

---

### Question 10
Which metric best captures SLO compliance for inference latency?

A) `avg_over_time(inference_latency_seconds[5m])`  
B) `histogram_quantile(0.99, sum(rate(inference_latency_seconds_bucket[5m])) by (le))`  
C) `max(avg_over_time(inference_latency_seconds_sum[5m])) by (instance) / count(inference_latency_seconds)`  
D) `sum(inference_latency_seconds_count)`

**Correct Answer:** B  
**Explanation:** Using histogram buckets with `histogram_quantile` computes latency percentiles (e.g., P99) that directly map to latency SLOs.

---

### Question 11
What is the purpose of multi-window, multi-burn-rate alerting?

A) To verify Kubernetes autoscaling before generating an alert  
B) To combine fast and slow detection windows so alerts trigger only when sustained SLO violations occur  
C) To alert on latency and error rate at the same moment, so one page can cover two different SLOs in one message  
D) To reduce the number of Alertmanager receivers

**Correct Answer:** B  
**Explanation:** Using different windows balances responsiveness with noise reduction—fast window catches severe spikes, long window confirms persistence.

---

### Question 12
Which Grafana panel type is best for visualizing latency distribution across GPU IDs?

A) Stat panel  
B) Gauge panel  
C) Heatmap  
D) Bar gauge

**Correct Answer:** C  
**Explanation:** Heatmaps effectively show changes across two dimensions (e.g., GPU ID vs time) with intensity representing utilization or latency.

---

### Question 13
What should you do before deleting a column via database migration that dashboards rely on?

A) Drop the column immediately and fix dashboards later  
B) Keep the old column and the new one forever, so no dashboard query ever needs to change  
C) Audit dashboard queries, update or provide fallback views, and notify stakeholders  
D) Convert the column to JSONB

**Correct Answer:** C  
**Explanation:** Observability artifacts often depend on schema; audit and stage changes to prevent broken dashboards/alerts.

---

### Question 14
Which tool enriches FastAPI logs with trace IDs when using OpenTelemetry?

A) `structlog` with manual span context extraction  
B) Promtail pipeline stages  
C) Grafana Tempo  
D) Prometheus relabeling

**Correct Answer:** A  
**Explanation:** Trace context must be captured in the service; e.g., `structlog` can pull IDs via `get_current_span()` and add them to log records.

---

### Question 15
What is a key advantage of structured JSON logging over plain text?

A) It reduces disk usage  
B) It increases log verbosity  
C) It enables reliable parsing, filtering, and correlation in log analysis tools  
D) It removes the need for a log store, because each line already contains its own search index

**Correct Answer:** C  
**Explanation:** Structured logs allow downstream systems to parse fields consistently, enabling filtering and correlation across logs, metrics, and traces.

---

### Question 16
Which Prometheus query detects when a target stops exposing metrics entirely?

A) `up == 1`  
B) `increase(up[5m])`  
C) `absent(up{job="inference-gateway"})`  
D) `rate(up[5m]) > 0`

**Correct Answer:** C  
**Explanation:** `absent()` returns a vector when no series match; useful for alerting on missing scrapes.

---

### Question 17
What is the primary role of Alertmanager in the Prometheus ecosystem?

A) Running the PromQL rules every few seconds and deciding which alerts should fire  
B) Storing time-series data  
C) Deduplicating, silencing, and routing alerts to notifications  
D) Rendering Grafana dashboards

**Correct Answer:** C  
**Explanation:** Alertmanager manages alert delivery (Slack, PagerDuty, email) and handles grouping/silencing.

---

### Question 18
During an incident, which dashboard panels should appear at the top of an on-call dashboard?

A) Experiment results, feature flags, release notes and the current on-call engineer's schedule  
B) SLO compliance, error rate, request volume, and high-level resource saturation  
C) Cost analytics and marketing KPIs  
D) Historical release notes

**Correct Answer:** B  
**Explanation:** On-call dashboards must surface actionable SLI/SLO metrics and resource health immediately for rapid triage.

---

### Question 19
Which description best matches a burn-rate alert?

A) Alerts when CPU usage stays above 90% for 5 minutes on any server that belongs to the service  
B) Alerts when the ratio of errors to budgeted errors exceeds a threshold over a window  
C) Alerts when Prometheus cannot reach Alertmanager  
D) Alerts when Grafana dashboards are edited

**Correct Answer:** B  
**Explanation:** Burn rate compares actual error budget consumption versus allowable rate, enabling SLO enforcement.

---

### Question 20
Why should logs avoid high-cardinality labels like `user_id`?

A) They cause dashboards to be unreadable  
B) They make alerting impossible  
C) They introduce privacy/compliance risks and create storage/query explosions  
D) They make traces impossible to join, because every trace also needs its own user ID label

**Correct Answer:** C  
**Explanation:** High-cardinality fields in logs balloon storage and can expose sensitive data; prefer hashed or aggregated identifiers.

---

### Question 21
Which metric indicates GPU overheating risk for inference workloads?

A) `ai_infra_inference_requests_total`  
B) `node_disk_io_time_seconds_total`  
C) `DCGM_FI_DEV_GPU_TEMP`  
D) `container_memory_rss`

**Correct Answer:** C  
**Explanation:** DCGM exporter exposes GPU metrics; temperature enables proactive throttling or scaling decisions.

---

### Question 22
What is the best practice for storing Grafana alert rule definitions?

A) Manual entry only  
B) Embedded in Prometheus configuration  
C) Managed via code or API exports stored in Git, aligned with dashboards  
D) Exported to a shared spreadsheet, which the on-call engineer updates after each incident

**Correct Answer:** C  
**Explanation:** Treat alert rules as code—versioned, reviewed, and deployed alongside dashboards ensures consistency and auditability.

---

### Question 23
Which LogQL query counts error-level logs for the inference service in the past 10 minutes?

A) `{service="inference-gateway"} |= "error"`  
B) `count_over_time({service="inference-gateway", level="error"}[10m])`  
C) `sum(rate({service="inference-gateway"}[10m]))`  
D) `increase({level="error"}[10m])`

**Correct Answer:** B  
**Explanation:** `count_over_time` returns occurrences within the range; combine with `sum` if grouping is needed.

---

### Question 24
Which step best prepares an on-call engineer before a major release?

A) Disable all alerts to reduce noise  
B) Review runbooks, confirm dashboards/alerts reference the upcoming release, and schedule maintenance windows  
C) Scale down Prometheus to reduce costs  
D) Mute the model alerts for release week, since new models always look unusual, and keep only the alerts for servers and network

**Correct Answer:** B  
**Explanation:** Pre-release readiness includes aligning runbooks, verifying observability assets, and planning silences if necessary.

---

### Question 25
In ML observability, what metric detects covariate drift?

A) Error budget burn rate  
B) Population Stability Index (PSI) comparing feature distributions  
C) Request latency  
D) CPU saturation

**Correct Answer:** B  
**Explanation:** PSI and similar measures track distribution shifts in input features, signaling covariate drift.

---

### Question 26
Which approach ensures log data remains compliant with privacy regulations?

A) Keep every raw log line for as long as possible, because auditors may ask for it, and limit access to the platform team  
B) Delete logs daily regardless of policy  
C) Apply redaction/masking at ingestion, define retention per log class, enforce access controls and deletion workflows  
D) Store logs in public object storage for transparency

**Correct Answer:** C  
**Explanation:** Compliance demands intentional retention, redaction, and access management; policies must be enforced programmatically.

---

### Question 27
Why is it important to pair alert annotations with runbook links?

A) They automatically resolve the alert  
B) They provide immediate context and next steps, reducing Mean Time to Mitigate  
C) They change alert severity automatically  
D) They disable duplicate alerts

**Correct Answer:** B  
**Explanation:** Annotations with runbook links enable responders to act quickly with relevant instructions.

---

### Question 28
What is the most effective way to validate observability changes in CI/CD?

A) Deploy straight to production outside business hours, watch the dashboards for an hour, and roll back by hand if something looks wrong  
B) Run promtool/linting checks, deploy to staging, execute smoke tests, and monitor for regressions before production rollout  
C) Manually check dashboards weekly  
D) Disable CI checks for speed

**Correct Answer:** B  
**Explanation:** Treat observability assets like code—lint/test, stage, and observe before production to prevent incidents.

---

### Question 29
Which KPI best reflects the health of an on-call rotation?

A) Number of dashboards created  
B) Mean Time To Acknowledge (MTTA) and alert volume per shift  
C) Amount of log storage used  
D) Number of Prometheus rules

**Correct Answer:** B  
**Explanation:** MTTA and alert load indicate responder fatigue and effectiveness, guiding adjustments to alerting and staffing.

---

### Question 30
During a post-incident review, what should be the focus?

A) Finding the person who made the change, agreeing on extra review for that person, and closing the incident  
B) Confirming that downtime penalties are charged  
C) Identifying systemic improvements, documenting timeline, root causes, and action items with owners  
D) Reducing logging to prevent future incidents

**Correct Answer:** C  
**Explanation:** Blameless postmortems emphasize learning and systemic fixes, producing actionable tasks to prevent recurrence.

---

### Question 31
What is the purpose of multi-window burn rate alerts in SLO monitoring?

A) To cut noise, by making sure the same alert has to fire several times before it is sent out
B) To detect both fast (short window) and slow (long window) error budget consumption
C) To send alerts to multiple on-call engineers
D) To automatically scale infrastructure based on SLO violations

**Correct Answer:** B
**Explanation:** Multi-window alerts (e.g., 5m/1h windows) catch rapid SLO violations (short window) and gradual degradation (long window), providing comprehensive coverage.

---

### Question 32
Your SLO is 99.9% over 30 days. Which burn rate, held for 1 hour, uses up 2% of the whole month's error budget and should page someone?

A) 1x
B) 6x
C) 14.4x
D) 100x

**Correct Answer:** C
**Explanation:** 30 days is 720 hours. At 14.4x, one hour burns 14.4 ÷ 720 = 2% of the budget, and the whole budget is gone in 720 ÷ 14.4 = 50 hours. That is fast enough to wake someone up. At 1x the budget lasts exactly 30 days.

---

### Question 33
Which Alertmanager feature prevents duplicate notifications when multiple related alerts fire?

A) Grouping
B) Inhibition rules
C) Silences
D) Time intervals

**Correct Answer:** B
**Explanation:** Inhibition rules suppress alerts based on other active alerts (e.g., suppress node alerts if cluster is down).

---

### Question 34
What is the recommended structure for a production runbook?

A) Just list the alert name and contact
B) Impact, symptoms, triage steps (<5 min), investigation queries, mitigation procedures, escalation path, post-incident tasks
C) The alert's PromQL query, a link to the dashboard, the name of the service owner, and the date on which the alert was first created
D) Defer all details to verbal communication

**Correct Answer:** B
**Explanation:** Comprehensive runbooks enable rapid response by providing complete troubleshooting workflows and escalation procedures.

---

### Question 35
During an incident, what metric measures time from issue occurrence to detection?

A) MTTR (Mean Time To Repair)
B) MTTD (Mean Time To Detect)
C) MTTA (Mean Time To Acknowledge)
D) MTBF (Mean Time Between Failures)

**Correct Answer:** B
**Explanation:** MTTD is the time between when an issue starts and when monitoring/alerting detects it.

---

### Question 36
Which PromQL query calculates the P95 latency from histogram buckets?

A) `rate(http_request_duration_seconds_sum[5m])`
B) `histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m]))`
C) `avg(http_request_duration_seconds)`
D) `max(http_request_duration_seconds)`

**Correct Answer:** B
**Explanation:** `histogram_quantile()` computes quantiles from histogram buckets; 0.95 = P95, rate() provides per-second rates.

---

### Question 37
What is a Population Stability Index (PSI) threshold indicating significant feature drift?

A) PSI < 0.1
B) PSI 0.1-0.2
C) PSI > 0.2
D) PSI = 1.0

**Correct Answer:** C
**Explanation:** PSI > 0.2 indicates significant distribution shift; PSI > 0.25 typically triggers model retraining.

---

### Question 38
In a blameless postmortem, what should be the primary focus?

A) Identifying the engineer who caused the issue
B) Documenting timeline, root cause analysis (systemic), and preventive action items
C) Calculating financial penalties
D) Reducing the number of alerts, so that the same incident does not page anyone again

**Correct Answer:** B
**Explanation:** Blameless postmortems focus on systemic improvements, not individual blame, to foster learning and prevent recurrence.

---

### Question 39
Which log redaction technique is most effective for PII compliance?

A) Delete all logs
B) Apply regex patterns at ingestion to mask/redact sensitive data (SSN, credit cards, emails)
C) Store logs in plain text for transparency
D) Only log errors, not info-level logs

**Correct Answer:** B
**Explanation:** Automated redaction at ingestion (using Promtail pipeline stages or similar) prevents PII from ever reaching storage.

---

### Question 40
What is the recommended approach for incident simulation and runbook practice?

A) Wait for real incidents to practice
B) Create automated simulation scripts that inject faults, trigger alerts, and generate incident timelines
C) Practise in production during business hours, when most engineers are online and can help if something breaks
D) Avoid testing to prevent false alarms

**Correct Answer:** B
**Explanation:** Regular incident simulations (chaos engineering, game days) validate runbooks and build muscle memory without impacting users.

---

### Question 41
When should you escalate an incident to the next level?

A) Immediately for all incidents
B) After 30 minutes if unresolved, impact is increasing, or root cause unclear
C) Never escalate to avoid looking incompetent
D) Only during business hours

**Correct Answer:** B
**Explanation:** Escalation criteria should be time-based, impact-based, or complexity-based to ensure appropriate expertise is engaged.

---

### Question 42
Which Grafana feature allows dashboard variables to be populated from Prometheus label values?

A) Static variables
B) Query variables with label_values()
C) Constant variables
D) Text box variables

**Correct Answer:** B
**Explanation:** Query variables using `label_values(metric, label)` dynamically populate dropdown filters based on Prometheus data.

---

### Question 43
What is the benefit of correlation IDs in distributed tracing?

A) They reduce log storage costs
B) They enable end-to-end request tracking across multiple services and link traces to logs
C) They find the slow service and restart it, so most problems are fixed before anyone looks
D) They disable unnecessary metrics

**Correct Answer:** B
**Explanation:** Correlation IDs (trace IDs) link logs and traces for a single request across microservices, enabling comprehensive debugging.

---

### Question 44
Which metric best indicates GPU saturation in an inference service?

A) CPU usage
B) GPU utilization at 95-100% with increasing queue depth
C) Network bandwidth
D) Disk I/O

**Correct Answer:** B
**Explanation:** High GPU utilization combined with growing queue depth indicates saturation; additional GPU capacity needed.

---

### Question 45
What is the correct order of actions when responding to a critical SLO burn rate alert?

A) Roll back at once → Tell all stakeholders it is fixed → Look for the cause later → Close the incident
B) Verify alert → Assess scope → Investigate root cause → Mitigate → Document → Post-incident review
C) Disable alerts → Fix issue later → Re-enable alerts
D) Wait to see if it resolves itself

**Correct Answer:** B
**Explanation:** Structured incident response follows: verify (avoid false positives), assess (scope/impact), investigate, mitigate, document, and learn.

---

### Question 46
Which Log QL query detects log ingestion outages?

A) `{job="logs"} |= "error"`
B) `absent_over_time({job="docker-logs"}[10m])`
C) `rate({job="logs"}[5m])`
D) `count({job="logs"})`

**Correct Answer:** B
**Explanation:** `absent_over_time()` returns 1 when no logs exist in the time range, indicating ingestion failure.

---

### Question 47
What is the purpose of Alertmanager's `group_wait` parameter?

A) How long to wait before sending the first notification for a group of alerts
B) How long to wait between re-sending notifications
C) How long to keep alerts in memory
D) How long to wait for user acknowledgment

**Correct Answer:** A
**Explanation:** `group_wait` buffers alerts briefly to group related alerts together in a single notification, reducing noise.

---

### Question 48
When monitoring model fairness, what metric detects demographic parity violations?

A) Latency P95
B) Absolute difference in prediction rates between demographic groups exceeding threshold (e.g., > 0.1)
C) Error budget consumption
D) GPU temperature

**Correct Answer:** B
**Explanation:** Demographic parity compares positive prediction rates across groups; significant differences (> 10%) indicate potential bias.

---

### Question 49
Which practice reduces alert fatigue in on-call rotations?

A) Send every alert to the pager so nothing is missed, and ask the team to mute the ones they don't need during their own shift
B) Implement SLO-based alerting, tune thresholds quarterly, automate common mitigations, and track alerts/week/person
C) Disable all non-critical alerts permanently
D) Only alert during business hours

**Correct Answer:** B
**Explanation:** Alert fatigue is reduced by focusing on user impact (SLOs), regularly tuning thresholds, automation, and monitoring workload metrics.

---

### Question 50
What is the recommended retention period for incident timelines and postmortems?

A) Delete after resolution
B) Keep for 30 days
C) Archive indefinitely for organizational learning and compliance
D) Only keep if incident was critical

**Correct Answer:** C
**Explanation:** Incident documentation provides historical context for future issues, supports compliance, and enables long-term reliability improvements.

---

## Quiz Complete!

**Reminder for Instructors:** The detailed answer key and solution walkthroughs reside in the corresponding solutions repository (`ai-infra-junior-engineer-solutions/quizzes/module-009/quiz-01-monitoring-observability-answer-key.md`). Update both learning and solutions repos in lockstep when modifying quiz content.
