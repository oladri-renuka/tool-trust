#!/usr/bin/env bash
# Login-node preparation for the Qwen2.5-7B-Instruct reproduction (run once, ~15 GB download).
# Reuses an existing vLLM 0.33.0 virtualenv at $ENV_ROOT/venv (with llguidance installed).
#   export ENV_ROOT=/path/on/scratch/vllm-env            # holds venv/, models/, caches
#   export TT_REPO=/path/on/scratch/tool-trust            # this repo, copied to scratch
#   bash slurm/prep_qwen.sh
set -euo pipefail
: "${ENV_ROOT:?export ENV_ROOT (the directory that holds venv/)}"
: "${TT_REPO:?export TT_REPO (path of this repo on scratch)}"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1 HF_HOME="$ENV_ROOT/hf" PIP_CACHE_DIR="$ENV_ROOT/cache/pip" TMPDIR="$ENV_ROOT/tmp"

QWEN_REPO=Qwen/Qwen2.5-7B-Instruct
QWEN_REV=a09a35458c702b33eeacc393d103063234e8bc28   # HF main as of 2025-01-12, predates the paper (May 2025)
DEST="$ENV_ROOT/models/qwen2.5-7b-instruct-${QWEN_REV:0:7}"

say() { echo "[$(date +%H:%M:%S)] == $*"; }
say "[1/4] venv check"
source "$ENV_ROOT/venv/bin/activate"
# Read versions from package metadata: importing vllm/torch on the shared login node takes minutes.
python -c "from importlib.metadata import version as v; print('vllm', v('vllm'), '| llguidance', v('llguidance'), '| httpx', v('httpx'), '| numpy', v('numpy'))"

say "[2/4] data (pinned commits, checksummed)"
[ -f "$TT_REPO/data/raw/SHA256SUMS" ] || bash "$TT_REPO/scripts/fetch_data.sh"
( cd "$TT_REPO/data/raw" && shasum -a 256 -c SHA256SUMS --quiet 2>/dev/null || sha256sum -c SHA256SUMS --quiet )
echo "data checksums OK"

say "[3/4] model $QWEN_REPO @ ${QWEN_REV:0:7} -> $DEST (~15 GB; hf shows per-file progress)"
if [ ! -f "$DEST/config.json" ]; then
  hf download "$QWEN_REPO" --revision "$QWEN_REV" --local-dir "$DEST"
fi
say "[4/4] verifying model shards"
python - "$DEST" <<'EOF'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
idx = json.loads((d / "model.safetensors.index.json").read_text())
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not (d / s).exists()]
assert not missing, f"missing shards: {missing}"
print("model OK:", len(shards), "shards,", json.loads((d / "config.json").read_text())["architectures"])
EOF
echo "ready. Submit:  sbatch -A <account> $TT_REPO/slurm/qwen_repro.sbatch"
