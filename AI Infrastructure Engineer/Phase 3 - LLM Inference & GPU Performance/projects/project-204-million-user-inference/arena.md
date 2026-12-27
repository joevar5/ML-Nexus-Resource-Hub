---
arena: infra/project-204.arena.json
level: Advanced
---

# Inference for a Million Users

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop. This project is a design, and you can test its riskiest parts in simulation.

1. Do the [capacity planning exercise](../../lessons/mod-007-production-deployment/exercises/exercise-06-capacity-planning/README.md). A checker grades your maths.
2. Do the [overload lab](../../lessons/mod-007-production-deployment/exercises/exercise-08-overload-recovery/README.md). You write the defences and see whether the service recovers.
3. Do the [prefix-aware routing exercise](../../lessons/mod-006-distributed-inference/exercises/exercise-04-prefix-aware-routing/README.md).
4. Write a two-page design for a million users with a number behind every choice.
5. Ask someone to attack it: "What if one region goes down at the daily peak?"

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Decision | Your number | How you worked it out |
|---|---|---|
| Requests per second at the peak |  |  |
| GPUs at the peak, and the spare ones |  |  |
| Cost per day |  |  |
| What you refuse first when overloaded |  |  |
