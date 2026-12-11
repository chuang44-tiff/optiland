# Audit: unpadded log-prob scoring (2026-12-11, lean team-dev, owner-requested)

The change is `UnpaddedGRPOTrainer` and `--memtest` in `trainer/scripts/smoke_grpo.py`. It fixes the OOM in RL run 1: TRL's attention mask forced SDPA's math kernel.

- `brief.md` holds the 6 audit questions.
- `auditor.md` is the Claude brutal-auditor's report: PASS-WITH-FIX.
- `codex.md` is the Codex external audit: PASS-WITH-FIX. Its 58,904-config indexing check passed. It left the tree unchanged.
- `fix-brief.md` lists the dispositions:
  - the silent fallback now raises;
  - an assertion checks that each row starts in the prompt;
  - the "exact" claim is replaced by the measured figures;
  - the memtest has input bounds, synchronizes before timing and reports reserved memory.
- Coder proof:
  - CPU EXACTNESS against TRL: 1.91e-06 logp, 9.54e-07 entropy.
  - Mutation of the label offset gives EXACTNESS 1.28e+01. Restored by sha256 to 1.91e-06.
- GPU memtest at 82k tokens, before the fixes: peak allocated 68.2 GiB (excludes vLLM and optimizer), 125 s forward+backward.
- Known gap: there is no long-context bf16 agreement check against TRL's padded path. The padded path OOMs at that length, so the check would need a shorter row.

## Round 2 (03:20–03:41): run 2 OOMed in the step-1 backward on rows up to 121,663 tokens
- `fix2-brief.md`:
  - `--offload-activations` wraps the grad-enabled forward in `save_on_cpu(pin_memory=True)`;
  - `--memtest` now loads vLLM and puts it to sleep, as training does;
  - `--reentrant-ckpt` is an alternative.
- `codex2.md`: no bug found. By source, the checkpoint inputs go through the outer pack hook. The memtest is evidence, not proof: it has no optimizer state or accumulated grads.
- `memtest-122k-vllm-loaded.txt` (GPU, 122k-token row, vLLM asleep, 76.2 GiB free):
  - plain: OOM;
  - offload: passes, 158 s;
  - offload + reentrant: passes, 162 s.

  The torch "allocated" figures include vLLM's cumem pool (91.4 GiB before the test), so read them as deltas: about +48 GiB.
- Run 3 uses `--offload-activations` with non-reentrant checkpointing.
