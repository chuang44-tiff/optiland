"""Per-step checkpoint and resume of smoke_grpo.py, on CPU with the tiny random model (--dry, toy env).

Runs inside the dev image (the fla image fails on CPU), models mounted read-only:

    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v /media/linuxmachine/SSDVolume1/models:/models:ro \
      -v <repo>/trainer:/trainer:ro optivibe-rl:dev python3 -m pytest /trainer/tests/test_step_checkpoint.py \
      -p no:cacheprovider -s

What it proves (3 dry runs, ~15 s each):
- a 2-step run with --ckpt-dir writes checkpoint-1 and checkpoint-2, each with adapter, optimizer, scheduler, RNG
  and trainer_state;
- --resume last from a directory holding only checkpoint-1 runs exactly ONE more step (global step 2, the task keys
  of step 2, not step 1's);
- the resumed run trains from the checkpoint's adapter, not from a fresh one. The dry toy task gives every episode
  the same reward (std 0), so advantages and gradients are exactly zero and the adapter cannot move. That is why
  equality with the uninterrupted run is exact, and also why a plain "adapters equal" check would be blind to a
  dropped resume (both would be the fresh init). So lora_B in the checkpoint is overwritten with seeded nonzero
  values first: a run that really loads the checkpoint ends with exactly those values (zero gradient, zero Adam
  update); a run that ignores it ends with lora_B == 0. lora_A is NOT evidence: its init is seeded, so a fresh run
  has the same lora_A. For the same reason (zero gradient) the optimizer/scheduler/RNG state is only checked to
  exist, not to be restored.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "smoke_grpo.py")
MODEL = os.environ.get("QWEN_TOKENIZER_DIR", "/models/Qwen3.5-9B")
NEEDED = ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")

pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL), reason=f"{MODEL} not mounted (run in the dev image)")


def run(out, ckpt, *extra):
    cmd = [sys.executable, SCRIPT, "--dry", "--model", MODEL, "--env", "toy", "--out", str(out),
           "--job-file", os.path.join(str(out), "job.json"), "--steps", "2", "--tasks", "1", "--group", "2",
           "--check-n", "0", "--workers", "1", "--max-new", "8", "--ckpt-dir", str(ckpt), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    log = r.stdout + r.stderr
    assert r.returncode == 0, log[-3000:]
    return log


def rows(out):
    return [json.loads(x) for x in open(os.path.join(str(out), "episodes.jsonl"))]


def keys(rs):
    return [(r["task"], r["mode"], r["seed"]) for r in rs]


def lora(path):
    from safetensors.torch import load_file
    return load_file(path)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    import torch
    from safetensors.torch import save_file
    t = tmp_path_factory.mktemp("ckpt")
    A_ck, A_out = t / "A", t / "Ao"
    logA = run(A_out, A_ck)
    # B: a fresh checkpoint dir holding only checkpoint-1, with lora_B made nonzero (see module docstring)
    B_ck, B_out = t / "B", t / "Bo"
    os.makedirs(B_ck)
    shutil.copytree(A_ck / "checkpoint-1", B_ck / "checkpoint-1")
    f = B_ck / "checkpoint-1" / "adapter_model.safetensors"
    w = lora(str(f))
    g = torch.Generator().manual_seed(1)
    marked = {k: (torch.randn(v.shape, generator=g) * 0.1).to(v.dtype) if "lora_B" in k else v for k, v in w.items()}
    save_file(marked, str(f), metadata={"format": "pt"})
    logB = run(B_out, B_ck, "--resume", "last")
    return dict(A_ck=A_ck, A_out=A_out, B_ck=B_ck, B_out=B_out, logA=logA, logB=logB, marked=marked)


def test_each_step_checkpoint_is_complete(runs):
    for n in (1, 2):
        d = runs["A_ck"] / f"checkpoint-{n}"
        for f in NEEDED:
            assert (d / f).is_file() and (d / f).stat().st_size > 0, f"{d}/{f}"
        assert json.load(open(d / "trainer_state.json"))["global_step"] == n
    assert "ckpt step 1 -> " in runs["logA"] and "ckpt step 2 -> " in runs["logA"]
    assert (runs["A_out"] / "adapter" / "adapter_model.safetensors").is_file()  # the final save stays


def test_resume_runs_exactly_one_more_step_on_the_next_task(runs):
    logB = runs["logB"]
    assert " step 2: " in logB and " step 1: " not in logB, "resume must run only step 2"
    a, b = rows(runs["A_out"]), rows(runs["B_out"])
    assert len(b) == len(a) // 2 > 0, "one step's worth of episodes"
    assert keys(b) == keys(a)[len(a) // 2:], "the resumed step must use step 2's tasks, in order"
    assert keys(b) != keys(a)[:len(a) // 2]
    assert json.load(open(runs["B_ck"] / "checkpoint-2" / "trainer_state.json"))["global_step"] == 2


def test_resumed_adapter_comes_from_the_checkpoint(runs):
    import torch
    fin = lora(str(runs["B_out"] / "adapter" / "adapter_model.safetensors"))
    ref = lora(str(runs["A_out"] / "adapter" / "adapter_model.safetensors"))
    assert fin.keys() == ref.keys() and any("lora_B" in k for k in fin)
    for k, v in fin.items():
        if "lora_B" in k:   # exactly the injected values: loaded from the checkpoint, untouched by a zero-grad step
            assert torch.equal(v, runs["marked"][k]), k
            assert float(v.abs().max()) > 0
        else:               # lora_A: equals the uninterrupted run's (same seed, same checkpoint, zero gradient)
            assert torch.equal(v, ref[k]), k


def _resume_cmd(tmp_path, ck, resume, out="o"):
    return [sys.executable, SCRIPT, "--dry", "--model", MODEL, "--env", "toy", "--out", str(tmp_path / out),
            "--job-file", str(tmp_path / out / "job.json"), "--steps", "2", "--tasks", "1", "--group", "2",
            "--check-n", "0", "--workers", "1", "--max-new", "8", "--ckpt-dir", str(ck), "--resume", resume]


def test_resume_last_falls_back_from_an_incomplete_newest_checkpoint(runs, tmp_path):
    """A save cut short (trainer_state.json is written last): fall back to the previous complete checkpoint."""
    ck = tmp_path / "ck"
    shutil.copytree(runs["A_ck"], ck)
    os.remove(ck / "checkpoint-2" / "trainer_state.json")
    os.makedirs(tmp_path / "o")
    r = subprocess.run(_resume_cmd(tmp_path, ck, "last"), capture_output=True, text=True, timeout=900)
    log = r.stdout + r.stderr
    assert r.returncode == 0, log[-3000:]
    assert "resume: checkpoint-2 incomplete (missing trainer_state.json), falling back to checkpoint-1" in log, log[-1500:]
    assert " step 2: " in log and " step 1: " not in log, "must run step 2 again, not restart from step 0"
    assert json.load(open(ck / "checkpoint-2" / "trainer_state.json"))["global_step"] == 2


def test_resume_last_errors_when_every_checkpoint_is_incomplete(runs, tmp_path):
    ck = tmp_path / "ck"
    shutil.copytree(runs["A_ck"], ck)
    os.remove(ck / "checkpoint-1" / "optimizer.pt")
    os.remove(ck / "checkpoint-2" / "trainer_state.json")
    r = subprocess.run(_resume_cmd(tmp_path, ck, "last"), capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "no complete checkpoint" in r.stderr, r.stderr[-1500:]


def test_explicit_resume_path_to_an_incomplete_checkpoint_refuses(runs, tmp_path):
    ck = tmp_path / "ck"
    shutil.copytree(runs["A_ck"], ck)
    os.remove(ck / "checkpoint-2" / "trainer_state.json")
    r = subprocess.run(_resume_cmd(tmp_path, ck, str(ck / "checkpoint-2")), capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "incomplete" in r.stderr and "trainer_state.json" in r.stderr, r.stderr[-1500:]


def test_resume_last_errors_without_a_checkpoint(tmp_path):
    base = [sys.executable, SCRIPT, "--dry", "--model", MODEL, "--env", "toy", "--out", str(tmp_path / "o"),
            "--resume", "last"]
    r = subprocess.run(base, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "--ckpt-dir" in r.stderr
    r = subprocess.run(base + ["--ckpt-dir", str(tmp_path / "empty")], capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "no checkpoint-*" in r.stderr


def test_default_is_unchanged_without_ckpt_dir(tmp_path):
    cmd = [sys.executable, SCRIPT, "--dry", "--model", MODEL, "--env", "toy", "--out", str(tmp_path),
           "--job-file", str(tmp_path / "job.json"), "--steps", "1", "--tasks", "1", "--group", "2",
           "--check-n", "0", "--workers", "1", "--max-new", "8"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    assert not list((tmp_path / "trainer").glob("checkpoint-*")) and "ckpt step" not in r.stdout
