# MTP speculative decoding: shelved (owner, 2026-12-11 ~17:20)

Owner: "keep as is ... don't get fancy here. Shelf mtp". Run 4 runs without MTP.

Bench b1211-9e05 (one sample per cell, Qwen3.5-9B bf16, vLLM 0.33, RTX PRO 6000, k=3), tok/s:

| case | plain | MTP k=3 |
|---|---|---|
| single, 1k ctx | 90 | 149 |
| single, 32k ctx | 79 | 91 |
| single, 80k ctx | 69 | 55 |
| batch 8 | 683 | 904 |
| batch 48 | 2949 | 3057 |

- MTP loses at 80k context, where run 3's round-holding answers spend their time.
- The swap path failed: `'GPUModelRunner' object has no attribute 'drafter'` in vLLM 0.33, so the
  shelved code (`shelved.patch`, `shelved_test_mtp_flag.py`) would raise on the first `begin()`.
- Plain single-stream decode at 1k (90 tok/s) is near the bandwidth ceiling for ~18 GB of bf16 weights
  at 1.8 TB/s: generation is memory-bandwidth bound on this card.

To resume: find the drafter in vLLM 0.33's runner, re-bench 32k/80k with repeats and k=1/2.
