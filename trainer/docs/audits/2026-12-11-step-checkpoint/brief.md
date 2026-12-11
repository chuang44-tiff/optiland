# Build brief: per-step checkpoint to the hard drive, plus resume (2026-12-11)

Owner request: save a checkpoint after every GRPO step, on the spinning disk if possible. Today
`smoke_grpo.py` sets `save_strategy="no"` and saves the adapter only at the end, so a crash or a hard stop
mid-run loses every finished step. Lane: small fix (brief + coder + tests + a mutation for the new behaviour).

Out of scope: the episode token cap (owner: leave the soft cap as is). Do not touch `episode.py`'s cap logic.

## Files in scope
- `trainer/scripts/smoke_grpo.py`
- `~/optivibe-training/bin/grpo-smoke.sh` (the docker wrapper; outside the repo, edit in place)
- `trainer/tests/` (add or extend a CPU test)

## Spec
1. New flag `--ckpt-dir PATH` (default None = no per-step checkpoints, today's behaviour). When set, the
   trainer saves a full Trainer checkpoint after every optimizer step into PATH: LoRA adapter, optimizer,
   scheduler, RNG and trainer_state. Prefer the stock mechanism: `save_strategy="steps", save_steps=1`
   with the checkpoints going to PATH (e.g. GRPOConfig `output_dir=PATH`), keep all of them
   (no `save_total_limit`). Check what TRL 1.19 / transformers 5.x actually writes for a PEFT model and
   that it is enough to resume; do not hand-roll a saver unless the stock one is not.
2. New flag `--resume PATH_OR_last`: pass to `trainer.train(resume_from_checkpoint=...)`; `last` means the
   newest `checkpoint-*` in `--ckpt-dir`. Verify the resumed run (a) continues at the next global step,
   (b) uses the next tasks in order, not step 1's again (`shuffle_dataset=False`, task keys come from
   `task_keys(...)` sized by `--steps`), and (c) the vLLM swap generator samples from the resumed adapter
   weights, not the base model (read `vllm_gen.py`'s weight sync and state what you found; if it only
   syncs on a hook that runs before the resume loads, fix that).
3. The final `model.save_pretrained(<out>/adapter)` stays.
4. Wrapper `grpo-smoke.sh`: when env `CKPT` is set, mount it read-write at `/ckpt` (create the host dir
   first). The run script will pass `--ckpt-dir /ckpt`. Host location for real runs:
   `/media/linuxmachine/Dataset1/optivibe-ckpt/<run name>/` (5.5 TB HDD, ext4, writable by this user).
5. Print one line per save: `ckpt step N -> <path> (<size> MB, <seconds> s)` so the save cost on the HDD is
   visible in run.log.

## Tests (CPU, dev image; the fla image fails on CPU)
Run as the earlier dry tests did: `optivibe-rl:dev`, `--dry`, `--model /models/Qwen3.5-9B` with the models
mount (see the existing test_grpo_cpu.py and the 2026-12-11-unpadded-scoring audit dir for the exact
command). Required:
- a 2-step dry run with `--ckpt-dir` writes `checkpoint-1` and `checkpoint-2`, each with adapter + optimizer
  state;
- a resume from `checkpoint-1` with `--steps 2` runs exactly one more step, and its final adapter equals
  (within a stated tolerance; the rollouts are seeded) the adapter of the uninterrupted 2-step run, or, if
  exact equality cannot hold, state why and assert what does hold;
- a mutation: drop `resume_from_checkpoint` and show the resume test goes red. Restore by sha256 snapshot,
  never `git checkout --`.

## Rules
- No GPU use. CPU only. Do not start vLLM on the GPU.
- Do not commit or push; report the diff and exact test output.
- Consult the advisor before choosing the approach and before reporting done; when it says skip a read,
  read the source anyway.

## Round 2 (owner, 2026-12-11 ~09:00): fall back instead of refusing
Owner decision: when `--resume last` finds the newest `checkpoint-*` incomplete (any of the five required
files missing), fall back to the newest COMPLETE checkpoint, printing one line
`resume: checkpoint-N incomplete (missing <file>), falling back to checkpoint-M`. If none is complete,
`ap.error`. An explicit `--resume PATH` to an incomplete checkpoint still refuses (the user named it).
Do not use `get_last_checkpoint` alone for this (it picks the newest regardless). Update
`test_resume_refuses_an_incomplete_checkpoint` accordingly and add: newest incomplete -> resumes from the
previous one (assert the log line and that it runs step 2 again); all incomplete -> error; explicit PATH
incomplete -> error. Mutation: make the fallback return the newest regardless, show red; restore by sha256.
