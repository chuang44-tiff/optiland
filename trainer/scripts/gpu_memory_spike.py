"""10-minute GPU spike: can vLLM (generation) and the HF training copy of Qwen3.8-27B take turns on one 96 GB card?

Timeline (each stage logs time and free GPU memory):
  1. vLLM in-process, bf16, sleep mode on; greedy-generate a probe (reference output); time a 16-way batch.
  2. vLLM sleep(level=2): weights and KV cache discarded. How much GPU memory comes back?
  3. Load the HF model (bf16) onto the GPU: does it fit next to the sleeping engine? (this is the training phase)
  4. Move the HF model to CPU (the swap a step would do before generation): how long?
  5. vLLM wake_up(weights), push the weights from the CPU HF model with load_weights: how long?
  6. wake_up(kv_cache), greedy-generate the probe again: must match step 1 (weights arrived intact).
A watchdog kills the process after --budget seconds so the GPU is always handed back.

Run: PYTHONNOUSERSITE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 python gpu_memory_spike.py --out <dir>
"""
import argparse
import json
import os
import threading
import time

T0 = time.time()
LOG = []


def free_gb():
    import torch
    f, t = torch.cuda.mem_get_info()
    return round(f / 2**30, 2), round(t / 2**30, 2)


def mark(stage, **kv):
    rec = {"t": round(time.time() - T0, 1), "stage": stage, "free_total_gb": free_gb(), **kv}
    LOG.append(rec)
    print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/media/linuxmachine/SSDVolume1/models/Qwen3.8-27B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=540)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--max-len", type=int, default=16384)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def watchdog():
        time.sleep(args.budget)
        mark("WATCHDOG: budget exhausted, exiting")
        with open(os.path.join(args.out, "spike.json"), "w") as fh:
            json.dump(LOG, fh, indent=1)
        os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from vllm import LLM, SamplingParams

    mark("start")
    llm = LLM(model=args.model, dtype="bfloat16", trust_remote_code=True, enable_sleep_mode=True,
              gpu_memory_utilization=args.gpu_util, max_model_len=args.max_len, enforce_eager=True,
              enable_prefix_caching=False, max_num_seqs=16)
    mark("vllm loaded")
    tok = llm.get_tokenizer()
    probe = tok.apply_chat_template([{"role": "user", "content": "Name the three Seidel aberrations that depend "
                                      "on field. One line."}], tokenize=False, add_generation_prompt=True)
    greedy = SamplingParams(temperature=0.0, max_tokens=64, logprobs=0)
    ref = llm.generate([probe], greedy, use_tqdm=False)[0].outputs[0]
    mark("probe generated", text=ref.text[:120])
    t = time.time()
    outs = llm.generate([probe] * 16, SamplingParams(temperature=1.0, max_tokens=512, logprobs=0), use_tqdm=False)
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    mark("16-way batch", tokens=ntok, tok_per_s=round(ntok / (time.time() - t), 1))

    llm.sleep(level=2)
    torch.cuda.empty_cache()
    mark("vllm asleep (level 2)")

    from transformers import AutoModelForImageTextToText
    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    mark("hf model on gpu", load_s=round(time.time() - t, 1),
         hf_gb=round(torch.cuda.memory_allocated() / 2**30, 2))

    t = time.time()
    model.to("cpu")
    torch.cuda.empty_cache()
    mark("hf model moved to cpu", offload_s=round(time.time() - t, 1))

    t = time.time()
    llm.wake_up(tags=["weights"])
    runner_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    runner_model.load_weights(((n, p.data) for n, p in model.named_parameters()))
    mark("weights pushed from cpu", push_s=round(time.time() - t, 1))
    llm.wake_up(tags=["kv_cache"])
    again = llm.generate([probe], greedy, use_tqdm=False)[0].outputs[0]
    same = list(again.token_ids) == list(ref.token_ids)
    mark("probe after push", identical=same, text=again.text[:120])

    with open(os.path.join(args.out, "spike.json"), "w") as fh:
        json.dump(LOG, fh, indent=1)
    os._exit(0 if same else 2)


if __name__ == "__main__":
    main()
