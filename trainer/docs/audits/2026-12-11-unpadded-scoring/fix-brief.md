# Fix brief (round 1 dispositions): trainer/scripts/smoke_grpo.py, class UnpaddedGRPOTrainer and --memtest

Repo: /media/linuxmachine/SSDVolume1/optivibe-gym (fork, branch optivibe-gym). Edit ONLY trainer/scripts/smoke_grpo.py.
Do NOT commit. Do NOT touch the GPU (a training run is live): CPU dry test only, via the dev image.
Audits: /tmp/claude-1000/s/477206765196/scratchpad/audit-unpadded/auditor.md and codex.md (both PASS-WITH-FIX).

Apply exactly these, nothing else:
1. Delete the silent `super()` fallback in `_get_per_token_logps_and_entropies`. If `sampling_mask is not None`,
   `compute_aux_loss`, or any extra kwarg is not None, raise `NotImplementedError` naming the argument
   (re-entering TRL's padded path is the known OOM).
2. Replace the `if L - logits_to_keep > a:` guard with an assertion that the row's first real token is a prompt
   token (`a < L - logits_to_keep`), message saying a row starting in the completion would drop its first score;
   then mask unconditionally.
3. Docstring: replace the "is exact" claim with the measured particular: mathematically equivalent (RoPE offset is
   relative; linear-attention pad states are zeroed), matched TRL to 1.9e-6 logp / 9.5e-7 entropy on a tiny CPU
   model (2026-12-11); bf16/GPU kernels may differ by rounding.
4. --memtest: on GPU require N >= 8000 (ap.error otherwise; on --dry require N >= 40); add
   `torch.cuda.synchronize()` before taking the elapsed time; print `max_memory_reserved` next to the allocated
   peak; say in the print line that the peak excludes vLLM and optimizer state.

Test (must run and paste the exact output lines EXACTNESS and MEMTEST):
D=/tmp/claude-1000/s/477206765196/scratchpad/dry-mem; R=/media/linuxmachine/SSDVolume1/optivibe-gym;
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v /media/linuxmachine/SSDVolume1/models:/models:ro \
 -v $HOME/optivibe-training/data/patent_gym_agy_stable:/data:ro -v $R/trainer/scripts:/scripts:ro -v $D:/out \
 optivibe-rl:dev python3 /scripts/smoke_grpo.py --dry --memtest 200 --model /models/Qwen3.5-9B --env gym --data /data \
 --out /out --job-file /out/job.json --steps 1 --tasks 1 --group 2 --check-n 0 --workers 1
Also show the guard fires: run the same with `--memtest 20` (expect the argparse error), and one mutation: temporarily
change the slice `lp[:, a:b - 1]` to `lp[:, a + 1:b]`... (shape error is fine) -- instead, mutate the label offset
`L - logits_to_keep - a` to `L - logits_to_keep` and show EXACTNESS goes large; restore from a sha256-verified byte
copy, and show the final sha256 differs from the mutated one and EXACTNESS is back to ~1e-6.
Report: the diff, the exact output lines, and the sha256 restore proof.
