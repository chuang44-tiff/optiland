# TLDR (2026-12-10)

**Goal.** Teach a local 27B Qwen model (served by vLLM) lens-design knowledge that transfers to Zemax and CODE V through MCP tools. The model writes a tool-neutral prescription table, never optiland code. optiland is only the scorer.

**How an episode works.**
- Design task: the model gets a spec and writes a full JSON table in round 1.
- Fix task: the env breaks a patent lens (seeded, logged) and the model repairs it with edits only.
- After each round the env optimizes the design for 20 trf iterations, holding EFL, and shows the model a report.
- Edit rounds: up to 5 (10 on rented hardware), 3 edit points each. Structural edits (INSERT ELEMENT, REMOVE ELEMENT, MOVE STOP) cost 2. SET R/T and GLASS cost 1. DONE ends early.

**How it is scored.**
- Total = 0.25 structure + 0.20 principles + 0.45 performance + an EFL gate penalty. The sensitivity term is not built, so weights sum to 0.90 for now.
- Performance is RMS wavefront relative to the patent lens.
- Design reward = final score + 0.1 x improvement since round 1 - 0.02 per extra round.
- Fix reward = fraction of the gap closed between a no-edit baseline and the patent lens, minus round cost.
- The trainer clips reward to [-1, 1.2].

**Where things stand.** The gym (`gym/`, 35 tests passing) and the trainer plumbing (`trainer/`: multi-turn episodes, worker pool, TRL rollout) are built and tested. The vLLM generator and the GPU smoke script are in progress. Nothing has trained yet.

**Blocks the first meaningful smoke run.**
1. The stabilise pass over the patent lenses. It needs agy's stop file, and the stabilise CLI is not written.
2. agy filling `gym/src/optivibe_gym/text/phrases.json`. Until then the model is never told the table format.

**Next steps.**
1. Get agy's stop file; build the stabilise CLI; apply the 2-wave quality gate.
2. agy fills phrases.json.
3. Finish the vLLM generator and GPU smoke script (trainer side).
4. Smoke run on this box (one GPU). Real runs on rented hardware, at night.

**Open questions.** Commit the 11 pilot rows as fixtures? Gate tolerances. Sensitivity perturbation sizes. When to enable the rationale term. Design/fix mix (about 50/50 is only a suggestion).

Details: `PLAN.md`, `STATUS.md`, `DECISIONS.md`, `CODE_MAP.md`. Shared design page: https://claude.ai/artifact/WaFW3RsiwbGhJXhMybRfHi
