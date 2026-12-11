# MTP bench for run 4 (owner 12-11: "set mtp k=3"). Run in optivibe-rl:rl4-b9f5d68f on the GPU.
import os, sys, json, time, glob, math, gc
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
from safetensors import safe_open

M = "/models/Qwen3.5-9B"; K = int(os.environ.get("MTP_K", "3"))
tok = AutoTokenizer.from_pretrained(M)
out = open("/out/bench.jsonl", "a")
def log(**kw):
    kw["t"] = time.strftime("%H:%M:%S"); print(json.dumps(kw), flush=True); out.write(json.dumps(kw) + "\n"); out.flush()

# realistic context: a gym-style request plus filler from a real run-3 episode (model's own thinking + reports)
ep = [json.loads(l) for l in open("/run3/episodes.jsonl")]
filler = "\n\n".join(t.get("answer", "") for e in ep for t in (e.get("turns") or []))
filler_ids = tok(filler, add_special_tokens=False)["input_ids"]
q = ("You are an optical designer. A camera lens prescription failed its MTF target. Think it through step by step, "
     "then propose surface edits to restore performance within a 1.10x track limit.")
def prompt(ctx):
    head = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok(head, add_special_tokens=False)["input_ids"]
    pad = filler_ids[: max(0, ctx - len(ids))]
    if pad:  # context goes in the user turn before the question
        body = tok.decode(pad)
        head = tok.apply_chat_template([{"role": "user", "content": body + "\n\n" + q}], tokenize=False, add_generation_prompt=True)
        ids = tok(head, add_special_tokens=False)["input_ids"]
    return ids

def spec_counts(llm):
    try:
        acc = drafted = 0
        for m in llm.get_metrics():
            if m.name.endswith("spec_decode_num_accepted_tokens"): acc += m.value
            if m.name.endswith("spec_decode_num_draft_tokens"): drafted += m.value
        return acc, drafted
    except Exception as e:
        return None, None

def run(llm, label, ctx, n, new):
    p = prompt(ctx)
    sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=new, min_tokens=new, logprobs=0,
                        skip_special_tokens=False, seed=None)
    a0, d0 = spec_counts(llm)
    t = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p)] * n, sp, use_tqdm=False)
    dt = time.time() - t
    a1, d1 = spec_counts(llm)
    gen = sum(len(o.outputs[0].token_ids) for o in outs)
    lps = [d[t].logprob if d and t in d else float("nan") for o in outs for t, d in zip(o.outputs[0].token_ids, o.outputs[0].logprobs or [])]
    nan = sum(1 for x in lps if not math.isfinite(x)) + (gen - len(lps))
    acc = None if a0 is None else round((a1 - a0) / max(1, d1 - d0), 3)
    log(label=label, ctx=len(p), n=n, new=new, s=round(dt, 1), tok_s=round(gen / dt, 1), per_seq_tok_s=round(gen / n / dt, 1),
        accept=acc, mean_lp=round(sum(x for x in lps if math.isfinite(x)) / max(1, len(lps)), 3), nan_lps=nan)

def engine(spec):
    kw = dict(model=M, dtype="bfloat16", enable_sleep_mode=True, gpu_memory_utilization=0.80, max_model_len=147456,
              max_num_seqs=48, enable_prefix_caching=True, seed=0)
    if spec: kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": K}
    t = time.time(); llm = LLM(**kw); log(label="load", spec=spec, s=round(time.time() - t, 1)); return llm

def suite(llm, tag):
    run(llm, tag + " warm", 1000, 1, 256)
    for ctx in (1000, 32000, 80000):
        run(llm, tag + " single", ctx, 1, 2048)
    run(llm, tag + " batch8", 1000, 8, 2048)
    run(llm, tag + " batch48", 1000, 48, 1024)

which = sys.argv[1]
if which in ("plain", "mtp"):
    llm = engine(which == "mtp"); suite(llm, which)
elif which == "swap":
    # the run-4 swap path: sleep level 2, wake weights, reload target from host tensors, reload (or not) the drafter
    llm = engine(True)
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    host = {}
    for f in sorted(glob.glob(M + "/*.safetensors")):
        with safe_open(f, "pt") as fh:
            for k in fh.keys(): host[k] = fh.get_tensor(k)
    drafter_keys = [k for k in host if k.startswith("mtp.") or k.endswith("language_model.embed_tokens.weight")]
    log(label="host weights", n=len(host), drafter=len(drafter_keys))
    run(llm, "swap before-sleep", 1000, 1, 2048)
    for reload_drafter in (True, False):
        llm.sleep(level=2); torch.cuda.empty_cache()
        llm.wake_up(tags=["weights"])
        with torch.no_grad():
            runner.model.load_weights(iter(host.items()))
            if reload_drafter:
                loaded = runner.drafter.model.load_weights((k, host[k]) for k in drafter_keys)
                log(label="drafter reload", loaded=len(loaded))
        llm.wake_up(tags=["kv_cache"]); llm.reset_prefix_cache()
        run(llm, f"swap after-wake drafter_reload={reload_drafter}", 1000, 1, 2048)
