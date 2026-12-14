#!/bin/bash
#SBATCH --job-name=3BEE-tsfmcov
#SBATCH --partition=scavenger-gpu
#SBATCH --requeue
#SBATCH --exclude=dcc-majoroslab-gpu-ferc-a-r32-34,dcc-carlsonlab-gpu-ferc-s-h36-24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/project/3bee-tsfm/logs/%x_%j.out
# Usage: sbatch [--job-name=3BEE-tsfm_smoke] run_tsfm.sbatch <outdir> [extra args]
set -euo pipefail
OUT=$1; shift
export HF_HOME=/path/to/project/.cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/path/to/project/miniconda3/envs/3bee-tsfm/bin/python
cd /path/to/project/3bee-tsfm/scripts
echo "host $(hostname)"; nvidia-smi -L
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version(),'gpu',torch.cuda.is_available())"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "CUDA unavailable on $(hostname), stopping"; exit 3; }
mkdir -p "$OUT"; echo ok > "$OUT/.write_check"; cat "$OUT/.write_check"
$PY -u run_tsfm_cov.py --out "$OUT" "$@"
echo "done $(date)"
