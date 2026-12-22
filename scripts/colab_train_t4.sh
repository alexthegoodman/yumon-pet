#!/usr/bin/env bash
# Standardized T4 training workflow on Google Colab via google-colab-cli (run inside WSL).
#
# One-time setup in WSL Ubuntu:
#   uv tool install google-colab-cli   # or: pip install google-colab-cli
#   colab auth login
#   # Upload training-cache/massive-512-4x/pretrain/samples.bin to MyDrive/yumon/samples.bin
#
# Usage (from repo root, e.g. /mnt/d/projects/common/yumon-pet):
#   bash scripts/colab_train_t4.sh start       # create T4 session, mount Drive, stage code + local samples.bin
#   bash scripts/colab_train_t4.sh preflight   # verify GPU, Drive, local data, and run 3-step FP16 smoke test
#   bash scripts/colab_train_t4.sh train       # run/resume training into Drive checkpoint dir
#   bash scripts/colab_train_t4.sh stop        # wait for FUSE sync, flush Drive, stop session
#   bash scripts/colab_train_t4.sh all         # start -> preflight -> train
#   bash scripts/colab_train_t4.sh upload-data # one-time upload of samples.bin into mounted Drive
#
# Optional overrides:
#   SESSION=yumon-t4
#   GPU=T4
#   DRIVE_CKPT_DIR=/content/drive/MyDrive/checkpoints/yumon-t4-130m
#   DRIVE_SAMPLES=/content/drive/MyDrive/yumon/samples.bin
#   BATCH_SIZE=32          # drop to 16 with GRAD_ACCUM=4 if T4 hits OOM
#   GRAD_ACCUM=2           # 32 * 2 = 64 effective batch size (matches config)
#   GRAD_CHECKPOINT=loop   # none | loop | all (loop = layers 4-11)
#   PRECISION=fp16         # FP16 + GradScaler for Turing T4 (do NOT use bf16)
#   SAVE_EVERY=500
#   VAL_EVERY=2000
#   GEN_EVERY=500
#   LOG_EVERY=50
#   MAX_STEPS=             # optional cap for timed sessions

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-yumon-t4}"
GPU="${GPU:-T4}"
REMOTE_ROOT="${REMOTE_ROOT:-/content/yumon-pet}"
CONFIG_REL="configs/decoder-base/yumon-newbird-t4.json"
CACHE_REL="training-cache/massive-512-4x/pretrain/samples.bin"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/checkpoints/yumon-t4-130m}"
DRIVE_SAMPLES="${DRIVE_SAMPLES:-/content/drive/MyDrive/yumon/samples.bin}"

BATCH_SIZE="${BATCH_SIZE:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-loop}"
PRECISION="${PRECISION:-fp16}"
SAVE_EVERY="${SAVE_EVERY:-500}"
VAL_EVERY="${VAL_EVERY:-2000}"
GEN_EVERY="${GEN_EVERY:-500}"
LOG_EVERY="${LOG_EVERY:-50}"
MAX_STEPS="${MAX_STEPS:-}"
BUNDLE_PATH="/tmp/yumon-colab-bundle.tar.gz"

require_colab() {
  if ! command -v colab >/dev/null 2>&1; then
    echo "ERROR: 'colab' CLI not found." >&2
    echo "Install in WSL Ubuntu with:  uv tool install google-colab-cli   (or: pip install google-colab-cli)" >&2
    echo "Then authenticate once with: colab auth login" >&2
    exit 1
  fi
}

build_bundle() {
  echo "[local] Packaging lightweight code/config/tokenizer bundle -> ${BUNDLE_PATH}"
  tar -czf "${BUNDLE_PATH}" -C "${REPO_ROOT}" \
    python-train/dec_data.py \
    python-train/dec_model.py \
    python-train/train_dec.py \
    python-train/generate_dec.py \
    python-train/test_dec.py \
    python-train/requirements.txt \
    "${CONFIG_REL}" \
    yumon_bpe/tokenizer.json
  ls -lh "${BUNDLE_PATH}"
}

remote_py() {
  colab exec -s "${SESSION}"
}

cmd_start() {
  require_colab
  build_bundle

  echo "[colab] Creating/provisioning session '${SESSION}' (--gpu ${GPU})..."
  colab new -s "${SESSION}" --gpu "${GPU}"

  echo "[colab] Mounting Google Drive (complete consent prompt if shown)..."
  colab drivemount -s "${SESSION}"

  echo "[colab] Verifying Drive mount & creating checkpoint folder..."
  remote_py <<PY
import os, subprocess
assert os.path.isdir("/content/drive/MyDrive"), "Google Drive not mounted at /content/drive/MyDrive"
print("MyDrive entries:", sorted(os.listdir("/content/drive/MyDrive"))[:20])
os.makedirs("${DRIVE_CKPT_DIR}", exist_ok=True)
assert os.path.isdir("${DRIVE_CKPT_DIR}"), "Failed to create checkpoint dir"
print("Checkpoint dir ready: ${DRIVE_CKPT_DIR}")
subprocess.run(["df", "-h", "/content", "/content/drive"], check=True)
PY

  echo "[colab] Uploading code bundle..."
  colab upload -s "${SESSION}" "${BUNDLE_PATH}" /content/yumon-colab-bundle.tar.gz

  echo "[colab] Unpacking bundle and installing requirements..."
  remote_py <<PY
import os, subprocess
os.makedirs("${REMOTE_ROOT}", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/yumon-colab-bundle.tar.gz", "-C", "${REMOTE_ROOT}"], check=True)
# Install via requirements.txt (pyproject.toml requires Python >=3.13, Colab uses 3.10-3.12).
subprocess.run(["pip", "install", "-q", "-r", "${REMOTE_ROOT}/python-train/requirements.txt"], check=True)
print("Dependencies installed.")
PY

  echo "[colab] Copying samples.bin from Drive to local SSD (if present in Drive)..."
  remote_py <<PY
import os, shutil, subprocess
dst = "${REMOTE_ROOT}/${CACHE_REL}"
os.makedirs(os.path.dirname(dst), exist_ok=True)
src = "${DRIVE_SAMPLES}"
if os.path.exists(src):
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
        print(f"Copying {src} -> {dst} ...")
        shutil.copyfile(src, dst)
    subprocess.run(["ls", "-lh", dst], check=True)
else:
    print(f"WARNING: {src} not found in Drive yet.")
    print("Upload it once via: bash scripts/colab_train_t4.sh upload-data")
PY
}

cmd_upload_data() {
  require_colab
  local src="${REPO_ROOT}/${CACHE_REL}"
  if [[ ! -f "${src}" ]]; then
    echo "ERROR: Local cache not found: ${src}" >&2
    exit 1
  fi
  echo "[colab] Uploading ${src} -> ${DRIVE_SAMPLES} (one-time)..."
  remote_py <<PY
import os
os.makedirs(os.path.dirname("${DRIVE_SAMPLES}"), exist_ok=True)
PY
  colab upload -s "${SESSION}" "${src}" "${DRIVE_SAMPLES}"
  remote_py <<PY
import os, shutil, subprocess
dst = "${REMOTE_ROOT}/${CACHE_REL}"
os.makedirs(os.path.dirname(dst), exist_ok=True)
shutil.copyfile("${DRIVE_SAMPLES}", dst)
subprocess.run(["ls", "-lh", "${DRIVE_SAMPLES}", dst], check=True)
PY
}

cmd_preflight() {
  require_colab
  echo "[colab] Running GPU/RAM/data preflight + 3-step FP16 smoke test..."
  remote_py <<PY
import os, subprocess, torch
subprocess.run(["nvidia-smi"], check=True)
subprocess.run(["free", "-h"], check=True)
name = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
print(f"Torch {torch.__version__}, device={name}, SM={cap[0]}.{cap[1]}")
if torch.cuda.is_available() and cap[0] < 8 and "${PRECISION}" == "bf16":
    raise RuntimeError("Refusing bf16 on pre-Ampere GPU (T4 falls back to FP32). Use PRECISION=fp16.")
cache = "${REMOTE_ROOT}/${CACHE_REL}"
assert os.path.exists(cache), f"Missing local cache {cache}; copy from Drive or run upload-data"
subprocess.run(["ls", "-lh", cache], check=True)
ckpt = os.path.join("${DRIVE_CKPT_DIR}", "checkpoint.pt")
print("Existing checkpoint:", f"YES ({os.path.getsize(ckpt)/1e9:.2f} GB)" if os.path.exists(ckpt) else "NO (fresh run)")

smoke_cmd = [
    "python3", "${REMOTE_ROOT}/python-train/train_dec.py",
    "--config", "${REMOTE_ROOT}/${CONFIG_REL}",
    "--root", "${REMOTE_ROOT}",
    "--out", "/tmp/yumon-smoke",
    "--precision", "${PRECISION}",
    "--batch-size", "${BATCH_SIZE}",
    "--grad-accum", "${GRAD_ACCUM}",
    "--grad-checkpoint", "${GRAD_CHECKPOINT}",
    "--limit-samples", "512",
    "--max-steps", "3",
    "--log-every", "1",
    "--val-every", "999",
    "--gen-every", "999",
    "--save-every", "999",
]
print("Smoke cmd:", " ".join(smoke_cmd))
subprocess.run(smoke_cmd, check=True)
subprocess.run(["rm", "-rf", "/tmp/yumon-smoke"], check=True)
print("Preflight PASSED.")
PY
}

cmd_train() {
  require_colab
  echo "[colab] Starting/resuming training on session '${SESSION}'..."
  local max_steps_arg=""
  if [[ -n "${MAX_STEPS}" ]]; then
    max_steps_arg="\"--max-steps\", \"${MAX_STEPS}\","
  fi
  remote_py <<PY
import subprocess, time
cmd = [
    "python3", "-u", "${REMOTE_ROOT}/python-train/train_dec.py",
    "--config", "${REMOTE_ROOT}/${CONFIG_REL}",
    "--root", "${REMOTE_ROOT}",
    "--out", "${DRIVE_CKPT_DIR}",
    "--precision", "${PRECISION}",
    "--batch-size", "${BATCH_SIZE}",
    "--grad-accum", "${GRAD_ACCUM}",
    "--grad-checkpoint", "${GRAD_CHECKPOINT}",
    "--save-every", "${SAVE_EVERY}",
    "--val-every", "${VAL_EVERY}",
    "--gen-every", "${GEN_EVERY}",
    "--log-every", "${LOG_EVERY}",
    ${max_steps_arg}
]
print("Training cmd:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
print("Waiting 20s for Google Drive FUSE cache upload...", flush=True)
time.sleep(20)
PY
}

cmd_status() {
  require_colab
  remote_py <<PY
import os, subprocess
subprocess.run(["nvidia-smi"], check=True)
ckpt_dir = "${DRIVE_CKPT_DIR}"
if os.path.isdir(ckpt_dir):
    subprocess.run(["ls", "-lh", ckpt_dir], check=True)
csv_path = os.path.join(ckpt_dir, "train.csv")
if os.path.exists(csv_path):
    with open(csv_path) as f:
        lines = f.readlines()
    print("--- train.csv (tail 5) ---")
    print("".join(lines[-5:]))
PY
}

cmd_stop() {
  require_colab
  echo "[colab] Waiting 20s and flushing Google Drive before stopping '${SESSION}'..."
  remote_py <<PY || true
import time
time.sleep(20)
try:
    from google.colab import drive
    drive.flush_and_unmount()
    print("Google Drive flushed and unmounted cleanly.")
except Exception as e:
    print("Flush note:", e)
PY
  colab stop -s "${SESSION}"
  echo "[colab] Session '${SESSION}' stopped."
}

case "${1:-}" in
  start)       cmd_start ;;
  upload-data) cmd_upload_data ;;
  preflight)   cmd_preflight ;;
  train)       cmd_train ;;
  status)      cmd_status ;;
  stop)        cmd_stop ;;
  all)         cmd_start; cmd_preflight; cmd_train ;;
  *)
    echo "Usage: bash scripts/colab_train_t4.sh {start|upload-data|preflight|train|status|stop|all}" >&2
    exit 1
    ;;
esac
