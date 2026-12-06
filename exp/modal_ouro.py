"""RFC 238 cross-loop KV sharing experiments for Ouro-1.4B on Modal.

Usage (from the worktree root):
    modal run exp/modal_ouro.py::setup          # download the model, prepare protocols (CPU)
    modal run exp/modal_ouro.py::smoke          # driver check + 2 train questions (GPU)
    modal run exp/modal_ouro.py::full --policy per_pass   # GSM8K-87, 256-token cap (GPU)
    modal run exp/modal_ouro.py::kvsim          # pass-to-pass KV similarity (GPU)
    modal run exp/modal_ouro.py::tf --limit 2   # teacher-forced policy comparison (GPU)
    modal run exp/modal_ouro.py::tf --group full   # plus one row per cache entry (A100-80GB)
    modal run exp/modal_ouro.py::tf --group chunk128   # prompt sharing, 128-token prefill chunks
"""

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

VLLM_SHA = "6b013f57739fd3d7d3d009921b5391b27825cc49"  # tag v0.35.0rc0
VLLM_WHEEL = (
    f"https://wheels.vllm.ai/{VLLM_SHA}/vllm-0.35.0rc0-cp38-abi3-manylinux_2_28_x86_64.whl"
)
PLUGIN_REPO = "https://github.com/XinhaoTheo/vllm-rlt.git"
PLUGIN_SHA = "b26eaeb595bfd5267feede55e3a47cde64eaa0ae"  # vllm-rlt-plugin2 cf7e2bb + empty plan commit
MODEL_REPO = "ByteDance/Ouro-1.4B"
MODEL_REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
MODEL_DIR = "/models/ouro-1.4b"
RESULTS = "/results"
REPO = "/root/vllm-rlt"
GPU = "L40S"
# Per-pass outputs of GSM8K-87 from the native engine (59/87), the reference token histories.
REFERENCE = f"{RESULTS}/20261205-005558-gsm8k87-per_pass/eval/samples.jsonl"

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .run_commands("python -m pip install -U uv && uv --version")
    .run_commands(f"uv pip install --system --torch-backend=cu132 '{VLLM_WHEEL}'")
    .run_commands(
        "uv venv /opt/eval --python 3.12",
        "uv pip install --python /opt/eval/bin/python torch==2.13.0 triton==3.7.1 "
        "transformers==4.55.0 tokenizers==0.21.4 lm-eval==0.4.9.2 datasets==3.6.0 "
        "accelerate==1.10.1 peft==0.17.1 pyyaml requests huggingface_hub",
    )
    .run_commands(
        f"git clone {PLUGIN_REPO} {REPO} && cd {REPO} && git checkout -q {PLUGIN_SHA}",
        f"uv pip install --system --no-deps -e {REPO}",
    )
    .add_local_dir(ROOT / "vllm_rlt", "/root/overlay/vllm_rlt", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "benchmarks", "/root/overlay/benchmarks", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "exp", "/root/exp", ignore=["**/__pycache__", "*.log"])
)

app = modal.App("rfc238-kv-sharing", image=image)
models = modal.Volume.from_name("rfc238-models", create_if_missing=True)
results = modal.Volume.from_name("rfc238-results", create_if_missing=True)
volumes = {"/models": models, RESULTS: results}


def apply_overlay():
    """Copy local edits over the pinned clone, so `git diff HEAD` records them."""
    for name in ("vllm_rlt", "benchmarks"):
        shutil.copytree(f"/root/overlay/{name}", f"{REPO}/{name}", dirs_exist_ok=True)
    diff = subprocess.run(["git", "diff", "--stat", "HEAD"], cwd=REPO, text=True,
                          capture_output=True).stdout
    print("overlay diff:\n" + (diff or "(none)"), flush=True)


def eval_py(*args):
    subprocess.run(["/opt/eval/bin/python", "-m", "benchmarks.gsm8k", *args], cwd=REPO,
                   check=True)


@app.function(volumes=volumes, timeout=60 * 60)
def download_and_prepare():
    from huggingface_hub import snapshot_download

    apply_overlay()
    if not Path(MODEL_DIR, "config.json").exists():
        snapshot_download(MODEL_REPO, revision=MODEL_REV, local_dir=MODEL_DIR)
        models.commit()
    print(sorted(p.name for p in Path(MODEL_DIR).iterdir()), flush=True)
    for name, extra in (("protocol-87.json", []),
                        ("protocol-smoke.json", ["--split", "train", "--limit", "2"])):
        out = Path(RESULTS, name)
        if out.exists():
            print(f"{name} exists", flush=True)
            continue
        eval_py("prepare", "--model", MODEL_DIR, "--model-repo", MODEL_REPO,
                "--model-revision", MODEL_REV, "--output", str(out), *extra)
        results.commit()
        print(f"prepared {name}", flush=True)


def start_server(log_path, policy):
    env = dict(os.environ, VLLM_PLUGINS="rlt", RLT_EXP_KV_POLICY=policy)
    cmd = [
        "vllm", "serve", MODEL_DIR, "--served-model-name", "ouro", "--trust-remote-code",
        "--dtype", "bfloat16", "--max-model-len", "2048", "--max-num-seqs", "1",
        "--max-num-batched-tokens", "128", "--no-enable-prefix-caching", "--enforce-eager",
        "--attention-backend", "TRITON_ATTN", "--generation-config", "vllm",
        "--no-async-scheduling",
        "--scheduler-cls", "vllm_rlt.core.scheduler.LoopScheduler",
        "--worker-cls", "vllm_rlt.worker.gpu_worker.LoopWorker",
        "--additional-config", json.dumps({"rlt_trace_steps": True}),
    ]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    deadline = time.monotonic() + 15 * 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log.flush()
            print(Path(log_path).read_text()[-6000:], flush=True)
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            print(f"server ready after {time.monotonic() - deadline + 15 * 60:.0f}s", flush=True)
            return proc
        except OSError:
            time.sleep(5)
    proc.kill()
    print(Path(log_path).read_text()[-6000:], flush=True)
    raise RuntimeError("server did not become healthy in 15 minutes")


def run_gsm8k(protocol, policy, tag):
    apply_overlay()
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                    "--format=csv"], check=True)
    run_dir = Path(RESULTS, f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{policy}")
    run_dir.mkdir(parents=True)
    log_path = run_dir / "server.log"
    proc = start_server(log_path, policy)
    try:
        eval_py("run", "--backend", "native", "--endpoint", "http://localhost:8000",
                "--served-model", "ouro", "--step-log", str(log_path),
                "--protocol", f"{RESULTS}/{protocol}", "--output", str(run_dir / "eval"))
    finally:
        proc.terminate()
        proc.wait(timeout=60)
        results.commit()
    summary = json.loads((run_dir / "eval" / "summary.json").read_text())
    return {k: summary.get(k) for k in ("correct", "examples", "accuracy", "unparseable",
                                        "length_limited", "generated_tokens_per_question_mean",
                                        "generation_and_scoring_seconds", "baseline_comparison")}


@app.function(volumes=volumes, gpu=GPU, timeout=30 * 60)
def gsm8k_smoke(policy: str):
    return run_gsm8k("protocol-smoke.json", policy, "smoke")


# protocol-87-cap256.json is protocol-87.json with max_new_tokens 256 and no frozen
# baseline. The longest per-pass output is 187 tokens, so the cap does not change the
# baseline, and an output that does not stop costs at most 256 tokens. The worst case
# is 87 x 256 x 53 ms = 20 minutes, so 45 minutes stops a hung run.
@app.function(volumes=volumes, gpu=GPU, timeout=45 * 60)
def gsm8k_full(policy: str, protocol: str):
    return run_gsm8k(protocol, policy, "gsm8k" + Path(protocol).stem.removeprefix("protocol-"))


def run_script(script, tag, limit, *extra):
    """Run an exp/ script on the per-pass reference outputs, in the eval venv."""
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                    "--format=csv"], check=True)
    run_dir = Path(RESULTS, f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{limit or 87}")
    # The KV of each cache layer grows by one token per step; expandable segments stop the
    # freed smaller blocks from fragmenting GPU memory.
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run(["/opt/eval/bin/python", f"/root/exp/{script}", "--model", MODEL_DIR,
                        "--protocol", f"{RESULTS}/protocol-87.json", "--reference", REFERENCE,
                        "--limit", str(limit), "--output", str(run_dir), *extra], check=True,
                       env=env)
    finally:
        results.commit()
    return run_dir.name


@app.function(volumes=volumes, gpu=GPU, timeout=20 * 60)
def kv_similarity(limit: int):
    return run_script("kv_similarity.py", "kvsim", limit)


# Teacher forcing feeds about 9,000 decode steps for the 87 questions, 8 batch rows each.
# 60 minutes stops a hung run.
@app.function(volumes=volumes, gpu=GPU, timeout=60 * 60)
def teacher_forced(limit: int):
    return run_script("tf_compare.py", "tf", limit)


@app.local_entrypoint()
def kvsim(limit: int = 0):
    print("run dir:", kv_similarity.remote(limit))


# The full group has 86 batch rows. Their KV is 34 GiB at the longest question (541 tokens),
# which leaves too little of an L40S for the activations, so it runs on an 80 GB GPU.
@app.function(volumes=volumes, gpu="A100-80GB", timeout=90 * 60)
def teacher_forced_full(limit: int):
    return run_script("tf_compare.py", "tf-full", limit, "--policies", "full")


# The engine runs prefill in chunks of 128 tokens (--max-num-batched-tokens 128). With
# prompt sharing, later chunks then read the copy of earlier chunks. The control and
# decode-only B must not change with chunking; they tie this run to E7 (one chunk).
CHUNKED = (
    "per_pass_control,decode_keep_first,"
    "share_3_4+prompt,decode_keep_first+prompt,keep_first_l0+prompt"
)


@app.function(volumes=volumes, gpu="A100-80GB", timeout=60 * 60)
def teacher_forced_chunked(limit: int):
    return run_script("tf_compare.py", "tf-chunk128", limit, "--policies", CHUNKED,
                      "--prefill-chunk", "128")


@app.local_entrypoint()
def tf(limit: int = 0, group: str = "policies"):
    function = {"policies": teacher_forced, "full": teacher_forced_full,
                "chunk128": teacher_forced_chunked}[group]
    print("run dir:", function.remote(limit))


@app.local_entrypoint()
def setup():
    download_and_prepare.remote()


@app.local_entrypoint()
def smoke(policy: str = "per_pass"):
    print(json.dumps(gsm8k_smoke.remote(policy), indent=2))


@app.local_entrypoint()
def full(policy: str = "per_pass", protocol: str = "protocol-87-cap256.json"):
    print(json.dumps(gsm8k_full.remote(policy, protocol), indent=2))
