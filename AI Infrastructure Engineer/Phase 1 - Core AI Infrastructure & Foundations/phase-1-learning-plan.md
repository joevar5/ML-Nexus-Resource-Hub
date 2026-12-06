---
level: Beginner
read: 3
eyebrow: Phase 1 plan
hook: Turn a chef who only cooks for you into a restaurant that serves the world, one mission at a time.
highlight: one mission at a time
art: pipeline
knows:
  - how to open a terminal and run a command
  - roughly what a machine learning model is
missions:
  - Serve a model as an API
  - Watch it in production
  - Scale it on Kubernetes
  - Automate training
  - Ship it to the cloud
path:
  - lessons/mod-001-python-fundamentals
  - lessons/mod-004-ml-basics
  - lessons/mod-007-apis-web-services
  - lessons/mod-005-docker-containers
  - projects/project-01-simple-model-api
  - lessons/mod-002-linux-essentials
  - lessons/mod-009-monitoring-basics
  - projects/project-04-monitoring-alerting
  - lessons/mod-006-kubernetes-intro
  - projects/project-02-kubernetes-serving
  - lessons/mod-003-git-version-control
  - lessons/mod-008-databases-sql
  - projects/project-03-ml-pipeline-tracking/3.0-tool-primer.md
  - projects/project-03-ml-pipeline-tracking
  - lessons/mod-010-cloud-platforms
  - projects/project-05-production-ml-capstone
---

# Phase 1 Learning Plan: Core AI Infrastructure & Foundations

**The story.** A trained model is like a brilliant chef who only cooks in your kitchen, for you, when you ask. Nobody else can taste the food. Phase 1 turns that chef into a real restaurant: one that takes orders from strangers, notices when something burns, handles the lunch rush, keeps improving its recipes and opens in a proper building.

**How it works.** You won't study theory first and build later. You complete **5 missions**, each one a real project, and each project teaches you its parts as you need them. When your restaurant can't take orders, you learn APIs. When the food tastes different in a new kitchen, you learn Docker. Every concept shows up as the fix for a problem you can already picture.

Each mission is one **project**, plus the short **modules** that hand you the tools for it. Do the modules, ship the project, then move on. The order matters: no mission needs a tool you haven't picked up yet.

---

## Your 5 missions

<div class="course-map">
  <div class="course-phase">
    <span class="cp-num">Mission 1</span>
    <strong>Serve a model as an API</strong>
    <span class="cp-desc"><em>Open a takeaway window.</em> Right now only you can ask your chef for food. Give them a counter with a menu (an <strong>API</strong>), so anyone can order. Then pack the whole kitchen into a food truck (a <strong>Docker</strong> container), so the dish tastes the same wherever you park.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-001-python-fundamentals/README.md">Python</a> · <a href="lessons/mod-004-ml-basics/README.md">ML basics</a> · <a href="lessons/mod-007-apis-web-services/README.md">APIs</a> · <a href="lessons/mod-005-docker-containers/README.md">Docker</a></span>
    <a class="cp-foot" href="projects/project-01-simple-model-api/1.0-README.md">Build: Simple Model API <em>Start →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 2</span>
    <strong>Watch it in production</strong>
    <span class="cp-desc"><em>Install the smoke alarm.</em> A restaurant needs to know the oven is too hot before a customer complains. Add gauges (<strong>metrics</strong>), a wall screen (<strong>dashboards</strong>), a diary of every order (<strong>logs</strong>) and a buzzer (<strong>alerts</strong>), so you know it's broken before users do.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-002-linux-essentials/README.md">Linux</a> · <a href="lessons/mod-009-monitoring-basics/README.md">Monitoring</a></span>
    <a class="cp-foot" href="projects/project-04-monitoring-alerting/4.0-README.md">Build: Monitoring &amp; Alerting <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 3</span>
    <strong>Scale it on Kubernetes</strong>
    <span class="cp-desc"><em>Survive the lunch rush.</em> One counter means a long queue at noon. <strong>Kubernetes</strong> is the manager who opens more counters when the line grows, closes them when it's quiet and replaces a cook who calls in sick.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-006-kubernetes-intro/README.md">Kubernetes</a></span>
    <a class="cp-foot" href="projects/project-02-kubernetes-serving/2.0-README.md">Build: Kubernetes Serving <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 4</span>
    <strong>Automate training</strong>
    <span class="cp-desc"><em>Keep a recipe notebook.</em> Tastes change and ingredients vary. Write down every recipe you try and how it scored (<strong>experiment tracking</strong>), keep every batch of ingredients labelled (<strong>data versioning</strong>) and practise the dish again every week on a schedule (<strong>pipelines</strong>).</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-003-git-version-control/README.md">Git</a> · <a href="lessons/mod-008-databases-sql/README.md">SQL</a> · <a href="projects/project-03-ml-pipeline-tracking/3.0-tool-primer.md">Airflow primer</a></span>
    <a class="cp-foot" href="projects/project-03-ml-pipeline-tracking/3.0-README.md">Build: ML Pipeline &amp; Tracking <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 5 · Capstone</span>
    <strong>Ship it to the cloud</strong>
    <span class="cp-desc"><em>Open the real restaurant.</em> Move out of your kitchen into a rented building (<strong>AWS</strong>), drawn from a blueprint you can rebuild anytime (<strong>Terraform</strong>), with a conveyor belt that tests each new recipe and puts it on the menu by itself (<strong>CI/CD</strong>).</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-010-cloud-platforms/README.md">Cloud platforms</a></span>
    <a class="cp-foot" href="projects/project-05-production-ml-capstone/5.0-README.md">Build: Production ML Capstone <em>Open →</em></a>
  </div>
</div>

---

## How to work through a module

| Step | What you do |
|---|---|
| **Read** | The lecture notes, one section at a time. |
| **Do** | The exercises. Real commands, real configs. |
| **Check** | The module quiz. Pass it, then move to the next module. |

Already know a topic? Take its quiz first. If you pass, skip the module.

---

## Check yourself

- **Before you start:** the [prerequisites quiz](assessments/quizzes/prerequisites-quiz.md) tells you if you are ready.
- **After Mission 2:** the [midterm practical](assessments/practical-exams/midterm-practical.md).
- **After Mission 5:** the [final practical](assessments/practical-exams/final-practical.md).
- **Grade your projects** against the [project rubrics](assessments/rubrics/project-rubrics.md).

---

## Keep open while you work

- **Cheat sheets:** [Linux](resources/cheat-sheets/linux-cheat-sheet.md) · [Git](resources/cheat-sheets/git-cheat-sheet.md) · [Python](resources/cheat-sheets/python-cheat-sheet.md) · [Docker](resources/cheat-sheets/docker-cheat-sheet.md) · [Kubernetes](resources/cheat-sheets/kubernetes-cheat-sheet.md) · [SQL](resources/cheat-sheets/sql-cheat-sheet.md) · [Prometheus](resources/cheat-sheets/prometheus-cheat-sheet.md)
- **Further reading:** [beginner](resources/reading-lists/beginner-path.md) · [intermediate](resources/reading-lists/intermediate-path.md) · [advanced](resources/reading-lists/advanced-path.md)
- **Tools list:** [tools.md](resources/tools.md)
