"""GPU gate for the runtime-LoRA swap (run inside the rl image, once per mode; see swap_gate.sh).

Loads base + a trained adapter as a PEFT policy on CPU, builds VLLMSwapGenerator with --mode, generates n sequences,
ends (policy back on the GPU), then teacher-forces the same token ids through the policy and compares its logprobs
with vLLM's. Then a second begin()/generate/end() cycle. Writes <out>/gate-<mode>.json and prints one verdict line.
The pass/fail call is the orchestrator's, not the script's.
"""
import argparse
import json
import math
import os
import sys
import time

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def stats(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return (sum(xs) / len(xs), max(xs)) if xs else (float("nan"), float("nan"))


def score(policy, prompt, comps, dev):
    """Per-token logprobs of each completion given the prompt: token j is scored by the logits at P + j - 1."""
    import torch
    P, out = len(prompt), []
    with torch.no_grad():
        for ids in comps:
            x = torch.tensor([prompt + ids], device=dev)
            logits = policy(input_ids=x).logits[0, P - 1:P - 1 + len(ids)].float()
            lp = torch.log_softmax(logits, dim=-1).gather(1, torch.tensor(ids, device=dev)[:, None])[:, 0]
            out.append(lp.cpu().tolist())
            del logits
            torch.cuda.empty_cache()
    return out


def score_base(policy, prompt, comps, dev):
    """Same, with the adapter switched off: tells an applied adapter from an ignored one."""
    with policy.disable_adapter():
        return score(policy, prompt, comps, dev)

def compare(vllm_lps, policy_lps):
    d, a, b = [], [], []
    for v, p in zip(vllm_lps, policy_lps):
        for x, y in zip(v, p):
            d.append(abs(x - y)), a.append(x), b.append(y)
    mean_d, max_d = stats(d)
    return {"mean_abs_dlp": mean_d, "max_abs_dlp": max_d, "mean_vllm_lp": stats(a)[0], "mean_policy_lp": stats(b)[0],
            "n_tokens": len(d), "n_nan": sum(math.isnan(x) for x in a + b + d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["merged", "lora"], required=True)
    ap.add_argument("--model", default="/models/Qwen3.5-9B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--new", type=int, default=512)
    ap.add_argument("--ctx", type=int, default=2000)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from optivibe_trainer.vllm_gen import VLLMSwapGenerator

    log(f"mode={args.mode} model={args.model} adapter={args.adapter}")
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cpu"})
    policy = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    n_lora = sum(1 for n, _ in policy.named_parameters() if "lora_B" in n)
    nonzero = sum(1 for n, p in policy.named_parameters() if "lora_B" in n and bool((p != 0).any()))
    log(f"policy ready: {n_lora} lora_B tensors, {nonzero} nonzero")
    if n_lora == 0 or nonzero == 0:
        raise SystemExit("adapter did not attach or is all zeros: the gate would measure nothing")

    import random
    rng = random.Random(7)
    glasses = ["N-BK7", "N-SF11", "N-LAK9", "F2", "N-SK16", "N-BAF10", "SF5", "N-FK51A"]
    rows, text = [], ""
    while True:
        rows.append(f"S{len(rows) + 1}: radius {rng.uniform(-80, 80):.3f} mm, thickness {rng.uniform(0.8, 9):.2f} mm, "
                    f"glass {rng.choice(glasses)}, semi-diameter {rng.uniform(3, 12):.2f} mm")
        text = ("Here is a microscope objective prescription, NA 0.65, wavelengths 486/587/656 nm. Analyse its "
                "aberrations, say which surfaces to change and why, then give a revised prescription with every "
                "element thickness above 0.8 mm.\n" + "\n".join(rows))
        chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok(chat, add_special_tokens=False)["input_ids"]
        if len(ids) >= args.ctx:
            break
    # keep the template head and the generation-prompt tail intact: trim table rows, not the ends
    while len(ids) > args.ctx:
        rows.pop()
        text = ("Here is a microscope objective prescription, NA 0.65, wavelengths 486/587/656 nm. Analyse its "
                "aberrations, say which surfaces to change and why, then give a revised prescription with every "
                "element thickness above 0.8 mm.\n" + "\n".join(rows))
        chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok(chat, add_special_tokens=False)["input_ids"]
    prompts = [ids] * args.n
    log(f"prompt {len(ids)} tokens x {args.n}")

    gen = VLLMSwapGenerator(args.model, policy, max_new_tokens=args.new, temperature=1.0, gpu_util=args.gpu_util,
                            max_model_len=args.ctx + args.new + 64, max_num_seqs=args.n, seed=1234,
                            device="cuda:0", swap=args.mode, lora_rank=args.rank, log=log)
    log("generator ready (asleep)")
    result = {"mode": args.mode, "n": args.n, "new": args.new, "ctx": len(ids), "cycles": []}
    for cycle in (1, 2):
        log(f"cycle {cycle}: begin")
        t = time.time()
        gen.begin()
        swap_s = time.time() - t
        log(f"cycle {cycle}: begin took {swap_s:.1f}s; generating")
        t = time.time()
        res = gen(prompts)
        gen_s = time.time() - t
        n_tok = sum(len(r[0]) for r in res)
        log(f"cycle {cycle}: {n_tok} tokens in {gen_s:.1f}s = {n_tok / gen_s:.1f} tok/s")
        gen.end()
        log(f"cycle {cycle}: end; scoring with the policy")
        t = time.time()
        pol = score(policy, ids, [r[0] for r in res], "cuda:0")
        cmp = compare([r[1] for r in res], pol)
        bas = score_base(policy, ids, [r[0] for r in res], "cuda:0")
        cmp["mean_abs_vllm_minus_base"] = compare([r[1] for r in res], bas)["mean_abs_dlp"]
        cmp["mean_abs_policy_minus_base"] = compare(pol, bas)["mean_abs_dlp"]
        cmp.update(cycle=cycle, tok_s=n_tok / gen_s, gen_s=gen_s, begin_s=swap_s, score_s=time.time() - t,
                   adapter=(gen._lora.lora_name if gen._lora is not None else None))
        log(f"cycle {cycle}: {cmp}")
        result["cycles"].append(cmp)
        result.setdefault("raw", []).append({"cycle": cycle, "tokens": [r[0] for r in res],
                                             "vllm_lp": [r[1] for r in res], "policy_lp": pol, "base_lp": bas})
        if args.mode == "lora" and cmp["adapter"] != f"policy-v{cycle}":
            raise SystemExit(f"cycle {cycle} used adapter {cmp['adapter']}, expected policy-v{cycle}")
    with open(os.path.join(args.out, f"gate-{args.mode}.json"), "w") as f:
        json.dump(result, f, indent=1)
    c1, c2 = result["cycles"]
    print(f"VERDICT mode={args.mode} dlp_mean c1={c1['mean_abs_dlp']:.5f} c2={c2['mean_abs_dlp']:.5f} "
          f"|vllm-base| c1={c1['mean_abs_vllm_minus_base']:.5f} c2={c2['mean_abs_vllm_minus_base']:.5f} "
          f"|policy-base| c1={c1['mean_abs_policy_minus_base']:.5f} mean_vllm_lp={c1['mean_vllm_lp']:.3f} "
          f"dlp_max c1={c1['max_abs_dlp']:.4f} c2={c2['max_abs_dlp']:.4f} tok/s c1={c1['tok_s']:.1f} "
          f"c2={c2['tok_s']:.1f} nan={c1['n_nan'] + c2['n_nan']}", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)   # vLLM's sleep-mode allocator raises a CUDA error at interpreter teardown


if __name__ == "__main__":
    main()
