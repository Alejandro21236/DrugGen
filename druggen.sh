#!/bin/bash
#SBATCH --job-name=drug_anchor_vae
#SBATCH --account=
#SBATCH --partition=
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=300G
#SBATCH --time=160:00:00
#SBATCH --array=0-4
#SBATCH --output=drug_anchor_vae_fold%A_%a.out
#SBATCH --error=drug_anchor_vae_fold%A_%a.err
#SBATCH --export=NONE

set -euo pipefail

WORKDIR=""
SCRIPT="druggen.py"

MANIFEST_DIR="/BRCA_manifest_folds"
SMILES_DIR="/SMILES"
TARGET_MAP="/checken.csv"
OUTDIR="/"


cd "$WORKDIR"
mkdir -p "$OUTDIR"

echo "[INFO] Host: $(hostname)"
echo "[INFO] Job ID: ${SLURM_JOB_ID:-unset}"
echo "[INFO] Array job ID: ${SLURM_ARRAY_JOB_ID:-unset}"
echo "[INFO] Fold: ${SLURM_ARRAY_TASK_ID}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[INFO] CONDA_PREFIX=$CONDA_PREFIX"
echo "[INFO] Running script: $WORKDIR/$SCRIPT"
echo "[INFO] Manifest dir: $MANIFEST_DIR"
echo "[INFO] SMILES dir: $SMILES_DIR"
echo "[INFO] Target map: $TARGET_MAP"
echo "[INFO] Output base: $OUTDIR"

echo "[INFO] Loaded modules:"
module list || true

if [[ ! -f "$SCRIPT" ]]; then
  echo "[ERROR] Missing script: $WORKDIR/$SCRIPT"
  exit 1
fi

if [[ ! -d "$MANIFEST_DIR" ]]; then
  echo "[ERROR] Missing manifest directory: $MANIFEST_DIR"
  exit 1
fi

if [[ ! -d "$SMILES_DIR" ]]; then
  echo "[ERROR] Missing SMILES directory: $SMILES_DIR"
  exit 1
fi

if [[ ! -f "$TARGET_MAP" ]]; then
  echo "[ERROR] Missing target map: $TARGET_MAP"
  exit 1
fi

echo "[INFO] GPU status:"
nvidia-smi || true

echo "[INFO] Searching active library paths for cuDNN:"
echo "$LD_LIBRARY_PATH" | tr ':' '\n' | while read -r d; do
  if [[ -d "$d" ]]; then
    find "$d" -maxdepth 1 -name "libcudnn.so*" 2>/dev/null || true
  fi
done

echo "[INFO] Searching conda env for cuDNN:"
find "$CONDA_PREFIX" -name "libcudnn.so*" 2>/dev/null || true

echo "[INFO] Torch import test:"
python - <<'PY'
import os
import torch

print("[INFO] python:", os.sys.executable, flush=True)
print("[INFO] torch version:", torch.__version__, flush=True)
print("[INFO] torch cuda version:", torch.version.cuda, flush=True)
print("[INFO] torch cuda available:", torch.cuda.is_available(), flush=True)
print("[INFO] torch cuda device count:", torch.cuda.device_count(), flush=True)

if torch.cuda.is_available():
    print("[INFO] torch device name:", torch.cuda.get_device_name(0), flush=True)
PY

echo "[INFO] Starting fold ${SLURM_ARRAY_TASK_ID}"

python -u "$SCRIPT" \
  --manifest-dir "$MANIFEST_DIR" \
  --smiles-dir "$SMILES_DIR" \
  --target-map "$TARGET_MAP" \
  --outdir "$OUTDIR" \
  --fold "$SLURM_ARRAY_TASK_ID" \
  --seed 1337 \
  --epochs 80 \
  --batch-size 1 \
  --num-workers 0 \
  --rna-pca 256 \
  --var-quantile 0.25 \
  --max-patches 256 \
  --max-cells 16 \
  --topk-targets 3 \
  --gen-per-target 24 \
  --sample-noise 0.35 \
  --prepass-min-qed 0.35 \
  --prepass-max-sa 6.0 \
  --prepass-min-mw 120 \
  --prepass-max-mw 750 \
  --prepass-min-logp -2 \
  --prepass-max-logp 6 \
  --prepass-max-hbd 6 \
  --prepass-max-hba 14 \
  --prepass-max-rot-bonds 14 \
  --prepass-min-tanimoto 0.25 \
  --prepass-max-tanimoto 0.90 \
  --prepass-drop-duplicate-smiles

echo "[OK] Drug target-anchor VAE prepass fold ${SLURM_ARRAY_TASK_ID} complete."
