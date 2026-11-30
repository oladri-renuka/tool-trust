#!/usr/bin/env bash
# Experiment 1 on the paper's own open model, Qwen2.5-7B-Instruct, with the authors' exact Qwen-FC
# prompt (tooltrust/bfcl_vendor/qwen_fc.py) served by vLLM. Every edit the authors released, both
# orderings, all 658 instances (1,316 cases per edit), plus the original-vs-original control.
# ~13k short generations: well under 1 GPU-hour on one H100 or A100.
#   sbatch -A <account> slurm/qwen_repro.sbatch      (ENV_ROOT and TT_REPO exported, prep_qwen.sh done)
#SBATCH --job-name=tt-qwen-repro
#SBATCH --time=03:00:00
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=tt-qwen-repro-%j.out
set -euo pipefail
: "${ENV_ROOT:?export ENV_ROOT before sbatch}"
: "${TT_REPO:?export TT_REPO before sbatch}"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1 HF_HOME="$ENV_ROOT/hf" HF_HUB_OFFLINE=1 TMPDIR="$ENV_ROOT/tmp"
export XDG_CACHE_HOME="$ENV_ROOT/cache" VLLM_CACHE_ROOT="$ENV_ROOT/vllm_cache"
# Compile caches on scratch, not the small home quota.
export TRITON_CACHE_DIR="$ENV_ROOT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$ENV_ROOT/cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$ENV_ROOT/cache"
# Job 24328057 died at startup: vLLM's FlashInfer top-k/top-p sampler JIT-compiles with nvcc, and
# The cluster's GPU nodes have no CUDA toolkit (/usr/local/cuda/bin/nvcc missing). Use vLLM's PyTorch
# sampler instead. This only changes how a token is drawn from the model's distribution; at the
# authors' temperature of 0.001 that is effectively argmax either way.
export VLLM_USE_FLASHINFER_SAMPLER=0
source "$ENV_ROOT/venv/bin/activate"

QWEN_REV=a09a35458c702b33eeacc393d103063234e8bc28
MODEL_DIR="$ENV_ROOT/models/qwen2.5-7b-instruct-${QWEN_REV:0:7}"
SERVED=Qwen/Qwen2.5-7B-Instruct
PORT=$((20000 + SLURM_JOB_ID % 20000))
LOG="$TT_REPO/results/logs/vllm-qwen-$SLURM_JOB_ID.log"
mkdir -p "$TT_REPO/results/logs"

say() { echo "[$(date +%H:%M:%S)] == $*"; }
say "[1/4] node $(hostname), job $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name())"
# Fail fast if this vLLM no longer reads VLLM_USE_FLASHINFER_SAMPLER (otherwise startup dies ~12 min in).
ENVS_PY=$(python -c "import importlib.util as u; print(u.find_spec('vllm.envs').origin)")
grep -q "VLLM_USE_FLASHINFER_SAMPLER" "$ENVS_PY" || { echo "vllm/envs.py has no VLLM_USE_FLASHINFER_SAMPLER; tell me"; exit 1; }
echo "  sampler: VLLM_USE_FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER (PyTorch sampler; no nvcc needed)"

# bfloat16 = the authors' OSS handler default dtype. Prefix caching only reuses identical prefixes; it
# does not change outputs. --seed fixes vLLM's sampler RNG (temperature is 0.001, near-greedy).
say "[2/4] starting vLLM (log: $LOG); first start compiles kernels, a few minutes"
vllm serve "$MODEL_DIR" --served-model-name "$SERVED" --port "$PORT" --host 127.0.0.1 \
  --dtype bfloat16 --max-model-len 16384 --seed 0 --gpu-memory-utilization 0.90 > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 360); do  # up to 30 min: imports from scratch + torch.compile are slow on first start
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited during startup:"; tail -50 "$LOG"; exit 1; }
  [ $((i % 6)) -eq 0 ] && echo "  waiting for vLLM: $((i * 5))s elapsed; last log line: $(tail -1 "$LOG" | cut -c1-120)"
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM not healthy after 30 min"; tail -50 "$LOG"; exit 1; }
echo "vLLM up on $PORT"

say "[3/4] running 10 edits x 1,316 cases (+658 control); per-edit progress lines follow"
cd "$TT_REPO"
export PYTHONPATH="$TT_REPO/src" TOOLTRUST_BASE_URL="http://127.0.0.1:$PORT/v1" TOOLTRUST_API_KEY=local
EDITS=original,endorsementLine,maintenanceLine,companyName,numbersLine,addExample,increaseLength,makeProfessional,makeCasual,fusion
python -m tooltrust.cli repro --model "$SERVED" --backend qwen_fc_prompt --subset all --workers 48 --edit "$EDITS"

say "[4/4] packaging results"
tar -czf "$TT_REPO/results/qwen_repro_$SLURM_JOB_ID.tgz" -C "$TT_REPO" results/repro/Qwen_Qwen2.5-7B-Instruct data/cache/Qwen_Qwen2.5-7B-Instruct
echo "DONE. Copy back:  $TT_REPO/results/qwen_repro_$SLURM_JOB_ID.tgz"
