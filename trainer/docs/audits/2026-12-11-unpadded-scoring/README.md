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
