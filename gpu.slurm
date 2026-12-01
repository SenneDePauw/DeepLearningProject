#!/bin/bash -l
#SBATCH --job-name=gpu_session_hr
#SBATCH --output=output/gpusession%j.out
#SBATCH --error=output/gpusession%j.err
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:55:00

set -euo pipefail

DATA_DIR="$SLURM_SUBMIT_DIR/data/Free_ST_English"

if [[ ! -d "$DATA_DIR" ]]; then
    echo "Fout: datasetmap bestaat niet: $DATA_DIR" >&2
    echo "Voer eerst 'python download_data.py' uit vanuit de projectmap." >&2
    exit 1
fi
if [[ ! -f "$DATA_DIR/.download_complete" ]]; then
    echo "Fout: download/extractie is niet volledig: $DATA_DIR" >&2
    echo "Voer eerst 'python download_data.py' uit vanuit de projectmap." >&2
    exit 1
fi

cd "$SLURM_SUBMIT_DIR"
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
module load SciPy-bundle/2025.06-gfbf-2025a
module load matplotlib/3.10.3-gfbf-2025a
module load tqdm/4.67.1-GCCcore-14.2.0

echo "Dataset: $DATA_DIR"
echo "GPU beschikbaar: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
python -u train.py \
    --data "$DATA_DIR" \
    --label_from parent \
    --require_cuda \
    "$@"