---
level: Beginner
read: 2
scenes: infra/mod-008-databases-sql.scenes.json
knows:
  - basic Python: functions, classes, installing packages
  - how to run commands in a terminal
---

# Databases and SQL

**Why this module.** Every ML system has to remember things: which models exist, which experiment scored 0.92, what was predicted for whom. That memory is a database. This module teaches you to design one, query it fast, use it from Python, and choose when a cache or NoSQL store fits better.

**By the end you can:**

- Create tables, keys and relationships, and read and write rows with SQL
- Design a clean schema with ER modeling and normalization (1NF to BCNF)
- Write JOINs, CTEs and window functions, and speed up slow queries with indexes and `EXPLAIN`
- Use a database from Python with SQLAlchemy, connection pooling and Alembic migrations
- Scale with read replicas, sharding and caching, and pick between SQL, Redis, MongoDB and vector databases

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-database-fundamentals-sql-basics.md"><b>Database fundamentals and SQL basics</b><span>Tables, rows and keys, <code>CREATE TABLE</code>, <code>SELECT</code>, <code>WHERE</code> and <code>ORDER BY</code>.</span></a></li>
  <li><a href="lecture-notes/02-database-design-normalization.md"><b>Database design and normalization</b><span>ER modeling, relationship types, and normal forms from 1NF to BCNF.</span></a></li>
  <li><a href="lecture-notes/03-advanced-sql-query-optimization.md"><b>Advanced SQL and query optimization</b><span>JOINs, subqueries, CTEs, window functions, indexes and <code>EXPLAIN</code>.</span></a></li>
  <li><a href="lecture-notes/04-orms-database-integration.md"><b>ORMs and database integration</b><span>SQLAlchemy models and queries, relationships, Alembic migrations, connection pooling.</span></a></li>
  <li><a href="lecture-notes/05-database-scaling-ml-workloads.md"><b>Database scaling for ML workloads</b><span>Read replicas, sharding, caching, time-series and vector databases.</span></a></li>
  <li><a href="lecture-notes/06-nosql-basics.md"><b>NoSQL basics</b><span>MongoDB, Redis, vector databases, the CAP theorem and mixing stores in one ML system.</span></a></li>
</ol>

---

## 2. Practice

Hands-on exercises on a real database. Do them after the lesson they build on.

<ol class="step-list">
  <li><a href="exercises/exercise-01-sql-basics-crud.md"><b>SQL basics and CRUD</b><span>Create, read, update and delete rows in an ML metadata database.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-02-database-design-ml-registry.md"><b>Design a model registry</b><span>Model the tables for models, versions and experiments.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-03-advanced-sql-joins.md"><b>Joins and analytical queries</b><span>Answer real questions with JOINs, aggregates and window functions.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-05-optimization-indexing.md"><b>Optimization and indexing</b><span>Read query plans and make slow queries fast.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-04-sqlalchemy-orm-integration.md"><b>SQLAlchemy ORM integration</b><span>Drive the same database from Python.</span><em>After lesson 4</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/quiz-01-databases-sql.md"><b>Module quiz</b><span>50 questions on everything above. Pass mark 80%. Already know SQL? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [SQL cheat sheet](../../resources/cheat-sheets/sql-cheat-sheet.md): the queries from this module on one page.

## What this module unlocks

Together with [Git](../mod-003-git-version-control/README.md), this module prepares you for [**ML Pipeline with Experiment Tracking**](../../projects/project-03-ml-pipeline-tracking/3.0-README.md), where PostgreSQL stores experiment runs and features.
