---
level: Beginner
read: 2
scenes: infra/mod-003-git-version-control.scenes.json
knows:
  - how to run commands in a terminal
  - how to edit files in a code editor
---

# Git and Version Control

**Why this module.** "Which code trained the model that's in production?" Without version control nobody can answer that. Git records every change, lets a team work in parallel without overwriting each other, and lets you roll back a bad change in seconds. Every later project lives in a Git repo.

**By the end you can:**

- Explain the three states of a file (modified, staged, committed) and make clean commits
- Branch for a feature, merge it, and resolve a conflict by hand
- Work with a team on GitHub: clone, push, pull and review code through pull requests
- Clean up history with interactive rebase, stash work, cherry-pick fixes and tag releases
- Version large models and datasets with Git LFS and DVC instead of bloating the repo

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-git-fundamentals.md"><b>Git fundamentals</b><span>Why version control, the three states of Git, <code>add</code>, <code>commit</code>, <code>log</code> and <code>diff</code>.</span></a></li>
  <li><a href="lecture-notes/02-branching-merging.md"><b>Branching and merging</b><span>Branches, fast-forward vs three-way merges, resolving conflicts, team workflows.</span></a></li>
  <li><a href="lecture-notes/03-collaboration.md"><b>Collaboration with Git</b><span>Remotes, clone and fork, push and pull, pull requests and code review.</span></a></li>
  <li><a href="lecture-notes/04-advanced-git.md"><b>Advanced Git techniques</b><span>Interactive rebase, cherry-pick, stash, hooks, tags and recovering lost work.</span></a></li>
  <li><a href="lecture-notes/05-git-for-ml-projects.md"><b>Git for large-scale ML projects</b><span>Git LFS, managing model and data artifacts, monorepos, ML team workflows.</span></a></li>
</ol>

---

## 2. Practice

Hands-on exercises in a real repo. Do them after the lesson they build on.

<ol class="step-list">
  <li><a href="exercises/exercise-01-first-repo.md"><b>Your first ML project repo</b><span>Set up a repo with a sensible layout and <code>.gitignore</code>.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-02-commits-history.md"><b>Commits and history</b><span>Write good commits, read the log, compare and undo changes.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-03-branching.md"><b>Branching for features</b><span>Build a feature on its own branch.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-04-merging-conflicts.md"><b>Merging and conflicts</b><span>Merge branches and resolve a conflict by hand.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-05-collaboration.md"><b>Collaboration and pull requests</b><span>Open, review and merge a pull request.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-07-advanced.md"><b>Advanced techniques</b><span>Rebase, stash, cherry-pick and tag a release.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-06-ml-workflows.md"><b>DVC and model versioning</b><span>Version a dataset and a model alongside the code.</span><em>After lesson 5</em></a></li>
  <li><a href="exercises/exercise-08-git-lfs-ml-projects.md"><b>Git LFS for large ML projects</b><span>Track model files with LFS and keep clones fast.</span><em>After lesson 5</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-003-quiz.md"><b>Module quiz</b><span>30 questions on everything above. Pass mark 80%. Already know Git? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Git cheat sheet](../../resources/cheat-sheets/git-cheat-sheet.md): every command from this module on one page.

## What this module unlocks

Git is used in every project from here on. Together with [Databases and SQL](../mod-008-databases-sql/README.md) it prepares you for [**ML Pipeline with Experiment Tracking**](../../projects/project-03-ml-pipeline-tracking/3.0-README.md), where DVC versions your data next to your code.
