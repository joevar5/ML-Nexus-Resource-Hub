---
level: Beginner
read: 2
scenes: infra/mod-002-linux-essentials.scenes.json
knows:
  - how to open a terminal and run a command
  - what a file and a folder are
---

# Linux Essentials

**Why this module.** Almost every model you serve or train runs on a Linux box you reach over SSH. When the disk fills up, a job dies at 3 a.m. or a teammate gets *Permission denied*, there's no UI, only the shell. This module teaches you to run that box like an engineer.

**By the end you can:**

- Find your way around the file system and keep a disk from filling up
- Share data safely with users, groups, permissions and ACLs
- Keep long training jobs alive with tmux, signals and systemd
- Install a GPU + Python stack that you can rebuild in one script
- Automate jobs with safe bash scripts, cron and logrotate
- Debug from logs, processes and the network with grep, awk, lsof, ss and ssh

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/00-set-up-linux.md"><b>Get a Linux machine to practise on</b><span>Windows, Mac or Docker: free, on your own laptop.</span><em>Set up · 15 min</em></a></li>
  <li><a href="lecture-notes/01-intro-to-linux.md"><b>Introduction to Linux and the command line</b><span>Distributions, shells, command anatomy, man pages and environment variables.</span></a></li>
  <li><a href="lecture-notes/02-file-system-navigation.md"><b>File system and navigation</b><span>The directory tree, paths, find, links and tar archives.</span></a></li>
  <li><a href="lecture-notes/03-permissions-security.md"><b>Permissions and security</b><span>rwx, chmod, chown, groups, setgid, umask and ACLs.</span></a></li>
  <li><a href="lecture-notes/04-system-administration.md"><b>System administration basics</b><span>apt, systemd services, processes, signals and resource monitoring.</span></a></li>
  <li><a href="lecture-notes/05-intro-shell-scripting.md"><b>Introduction to shell scripting</b><span>Variables, quoting, if, loops, functions and exit codes.</span></a></li>
  <li><a href="lecture-notes/06-advanced-shell-scripting.md"><b>Advanced shell scripting</b><span>Arrays, argument parsing, strict mode, traps and retries.</span></a></li>
  <li><a href="lecture-notes/07-text-processing.md"><b>Text processing tools</b><span>grep, sed, awk and pipelines over training logs.</span></a></li>
  <li><a href="lecture-notes/08-networking-fundamentals.md"><b>Networking fundamentals</b><span>IPs, ports, DNS, SSH keys and tunnels, ss and firewalls.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, six levels, played on a map: **Find your way → Lock it down → Keep it running → Install the stack → Automate it → Troubleshoot it**. You look after one GPU server, `gpu-node-01`, and each level shows what breaks when you pick the wrong command.

<ol class="step-list">
  <li><a href="build-lab/linux-build-lab.md"><b>Linux Build Lab: run a GPU box like an engineer</b><span>Paths, disk space, permissions, processes, packages, scripts and on-call troubleshooting, one level at a time.</span><em>6 levels · ~45 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-002-quiz.md"><b>Module quiz</b><span>Already know Linux? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

Linux is the first of two modules for **Mission 2: Watch it in production**, before [Monitoring](../mod-009-monitoring-basics/README.md). Together they prepare you for [**Project 4 Arena: Monitoring & Alerting**](../../projects/project-04-monitoring-alerting/arena.md).
