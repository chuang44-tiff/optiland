# Build brief: EnvPool per-batch deadline (small-fix lane, 2026-12-11)

## Why
`trainer/src/optivibe_trainer/env_pool.py:114` blocks on `self.conns[w].recv()` with no deadline. One hung env worker
(e.g. an optimizer loop that ignores the gym's 120 s budget, found by the gym's Codex audit today) stalls the whole
GRPO batch until the overnight driver's hard stop: the night is lost. Run 4 starts 23:00 tonight from an image pinned
to one fork commit, so this must be committed (by the orchestrator) before ~16:30.

## Change (locked)
1. `EnvPool.__init__(self, factory, n_workers=None, item_timeout_s=None)`. `None` keeps today's behaviour exactly
   (block forever). Store the factory and the spawn context so a worker can be respawned.
2. `_scatter`: send every share as today. Then gather with ONE deadline per worker:
   `deadline_w = start + item_timeout_s * len(share_w)`. Use `multiprocessing.connection.wait` (or `conn.poll`)
   so all workers are read as they finish; never wait past a worker's own deadline.
3. A worker that misses its deadline: terminate it (`terminate()`, `join(5)`, then `kill()` if still alive), replace
   `self.conns[w]` / `self.procs[w]` with a freshly spawned worker (new Pipe), and print ONE line to stdout, flush=True:
   `env worker {w} timed out after {secs:.0f} s on '{cmd}' ({n} items): respawned, items scored as failed`.
   Its share gets per-command failure values, the same shapes the worker already uses for a per-item exception:
   - step   -> `{"report_text": "error=WorkerTimeout", "done": True, "score_breakdown": {"error": "worker timeout"}}`
     (plus `"table": None`)
   - final  -> `-1.0`
   - table, lenses -> `None`
   - render -> `"render failed: worker timeout"`
   - close  -> `False`
   - reset  -> raise `RuntimeError` (after respawning) — there is no sensible failed reset; the run's driver resumes.
   The envs that lived in the killed worker are gone; later calls for those hids already fall into the worker's
   existing per-item `except` (KeyError) and return failure values — confirm this with a test, do not add code for it.
4. A worker that DIES (EOFError / process not alive) during the gather is handled the same way as a timeout
   (respawn + failure values; reset raises), with the line saying `died` instead of `timed out after ...`.
5. Existing error path unchanged: a worker replying `("err", tb)` still raises RuntimeError after every worker is read.
6. `trainer/scripts/smoke_grpo.py`: add `--env-item-timeout` (float seconds, default 300; 0 = no deadline) and pass it
   as `item_timeout_s` (None when 0) where `EnvPool(factory, n_workers=args.workers)` is built. 300 s = 2 x the gym's
   120 s per-polish budget plus margin, per item in a worker's share.

## Scope
Edit ONLY: `trainer/src/optivibe_trainer/env_pool.py`, `trainer/scripts/smoke_grpo.py`, and a NEW test file
`trainer/tests/test_pool_deadline.py` (plus, if needed for a picklable hanging env, a small addition to
`trainer/src/optivibe_trainer/fake_env.py` that changes no existing behaviour). Another session is editing `gym/`
in this same repo right now: touch nothing outside these paths. Do not run git add/commit/stash/reset/checkout.

## Tests (CPU, fast; each must be shown to go RED under a mutation that breaks it)
- a hanging step in one worker: `step_batch` returns within ~deadline, the hung items get the failure dict, the other
  worker's items are normal; the respawned worker then serves a fresh reset+step normally.
- `final_batch` / `table_batch` on a hid from the killed worker returns -1.0 / None (existing except path).
- a hanging `reset` raises RuntimeError and the pool is still usable afterwards.
- a worker killed from outside (os.kill) mid-batch -> failure values + respawn (the `died` path).
- `item_timeout_s=None`: behaviour identical to before (the existing test_pool tests still pass; they need the real
  gym, so if they cannot run on CPU here, run what can and say which were skipped).
- the timeout line is printed exactly once per timed-out worker.
Keep test wall time small (deadlines of ~1-2 s).
Run: `cd trainer && python -m pytest tests/test_pool_deadline.py tests/test_episode.py tests/test_grpo_cpu.py -q`
in the `optivibe-rl:fla` image if host Python lacks deps:
`docker run --rm -v /media/linuxmachine/SSDVolume1/optivibe-gym:/repo -w /repo/trainer -e PYTHONPATH=/repo/trainer/src:/repo/gym/src:/repo -e QWEN_TOKENIZER=/models/Qwen3.8-27B -v /media/linuxmachine/SSDVolume1/models:/models:ro optivibe-rl:fla python3 -m pytest ...`

## Mutations to report (restore by sha256-verified byte snapshot, never git checkout)
- deadline ignored (gather blocks without timeout) -> hang test RED (use pytest-timeout or a subprocess wrapper so a
  mutation hang shows as RED, not a stuck run).
- no respawn -> the "respawned worker serves a fresh reset" test RED.
- reset failure returned instead of raised -> reset test RED.

Consult the advisor before choosing the approach and before reporting done. Report: diff summary, exact pytest output,
mutation results, and what the change now permits (what happens to a slow-but-honest worker near the deadline).
