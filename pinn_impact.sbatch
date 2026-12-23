#!/bin/bash
#SBATCH --job-name=impact_pinn
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=logs/impact_pinn_%x_%j.out
#SBATCH --error=logs/impact_pinn_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH -A es_chatzi

set -euo pipefail

# Usage:
#   sbatch pinn_impact.sbatch low
#   sbatch pinn_impact.sbatch medium
#   sbatch pinn_impact.sbatch high
#   sbatch pinn_impact.sbatch all
# Default: high
CASE=${1:-high}

module purge
module load stack/2024-06
module load gcc/12.2.0
module load python_cuda/3.11.6

source ~/venvs/pinn_impact_gpu/bin/activate

cd ~/PINN_Impact_Damper

echo "Running impact PINN case: ${CASE}"
echo "Start time: $(date)"

python -u PINN/pinn_impact_chain_simulation_cli_revised.py --case "${CASE}"

echo "End time: $(date)"

