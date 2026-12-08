# UR5e — Autonomous Robot Automation

Build an engineering portfolio demonstrating reliable manipulation, closed-loop
control, motion planning, and autonomous recovery. Explain mathematical choices
and limitations so Gabriel can understand and defend the work in interviews.

- Deliver the smallest functioning increment, validate it, then add complexity.
- Use SI units; document coordinate frames, actuator semantics, and assumptions.
- Attribute external models and algorithms. Separate framework capabilities from
  original implementation and measured contributions. Never invent results.
- Keep project documentation in README.md and contributor instructions here.
  Add documentation files only when these become impractical.
- Keep simulation, algorithms, skills, and experiments separate as they emerge;
  avoid empty abstractions and speculative modules.
- Test mathematical properties and physical behavior, including failure cases.
  Report what ran, what passed, and what remains unverified.
- Record dependency versions, model revisions, configurations, seeds, raw data,
  and source revisions for published experiments. Report failures and uncertainty.
- Inspect Git status before edits; preserve unrelated work. Use focused commits,
  feature branches, and reviewable pull requests once a remote exists. Run relevant
  checks before committing. Never force push or rewrite shared history by default.
- Implement classical baselines before imitation learning or reinforcement
  learning. Treat ROS 2 and other platforms as later integrations.
- Do not equate simulator stability with real-world accuracy. Explicitly examine
  contacts, friction, actuator limits, integration timestep, and sensing assumptions.
