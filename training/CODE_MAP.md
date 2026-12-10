# Code map

## Gym: `gym/src/optivibe_gym/`

- `design.py` - Glass, Surface, SystemSpec, Design. Tool-neutral.
- `patent_loader.py` - PatentRow, RowError, `row_to_design(row, stop_index=None)`, `load_jsonl`, `load_dataset`.
- `to_optiland.py` - `to_optic`, `objective_efl`, `as_d_line`, `scalar`, `material`. Only module that knows optiland conventions. Adds an ideal tube lens for infinity-corrected objectives.
- `table_parser.py` - `parse_table(text, spec, object_medium)`, `design_to_table`, `extract_json`, ParseIssue, TableError. The spec always comes from the task.
- `edits.py` - `parse_edits`, `apply_edits(design, text, max_cost)`, STRUCTURAL_COST=2.
- `perturb.py` - `rng_for(task_id, seed)`, `perturb`; remove_element, move_stop, scale_radii, swap_glass.
- `scoring.py` - ScoreConfig (incl. `smoke()`), Measurement, optimize, measure, score, structure/principles/performance scores, time_limit.
- `env.py` - EnvConfig, `load_phrases`, Env, `split_tasks`.
- `text/phrases.json` - model-facing wording: `_brief` for agy, `_slots` table, about 38 empty templates.

## Env contract

`Env(tasks=None, data_dir=None, score_config=None, config=None, phrases=None, cache_dir=None)`
- `reset(task_id, mode="design"|"fix", seed=0) -> str`. Sets `env.info`: lens_class, family_id, element_count, ref_wfe_waves, ref_total, flags, perturbation, start_total.
- `step(text) -> {report_text, done, score_breakdown}`.
- `final_reward() -> float` (unclipped).
- `render(path)` writes a PNG, model vs reference.

Install: `pip install <repo root>`; `pip install "<repo root>/gym[test]"`. Tests: `PATENT_GYM_DATA=... pytest gym/tests`.

## Config defaults

EnvConfig: max_edit_rounds=5, max_edit_cost=3, round_cost=0.02, improvement_bonus=0.1, edits_on_optimized=True, fix_changes=2, fix_min_gap=0.1, fix_tries=5, design_no_edit_baseline=False.

ScoreConfig: opt_iters=20, opt_evals=None (cap 10x iters), opt_timeout_s=120, rings=6, opt_rings=6, efl_weight=10 (per 0.1% EFL error), efl_tol=0.02, vary_glass_thickness=True, w_structure=0.25, w_principles=0.20, w_performance=0.45.

## Trainer: `trainer/src/optivibe_trainer/` (owned by the training session)

- `episode.py` - token-exact multi-turn episodes; `env_mask` masks report tokens out of the loss; reward clip (-1, 1.2); `run_episodes` max_rounds=6.
- `env_pool.py` - EnvPool: spawned worker processes, each episode pinned to one worker, `step()` on the worker's main thread, OMP/MKL/OpenBLAS=1.
- `rollout.py` - TRL rollout_func, `env_reward_func`, per-episode JSON logging, PNG renders every `render_every` steps.
- `gym_factory.py` - `make_gym_env(data_dir, smoke=True, max_edit_rounds=5, max_edit_cost=3, cache_dir, task_ids)`, picklable.
- `fake_env.py` - FakeEnv for tests.
- Deps: trl 1.19.0, peft 0.22.0, transformers>=5.2; extras vllm (0.33.0), test.
- Not yet present: training entry script, production config, vLLM generator.

Gym signatures checked against the source on 2026-12-10. Trainer entries come from a read-only survey.
