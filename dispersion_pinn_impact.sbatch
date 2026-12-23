#!/bin/bash
#SBATCH --job-name=impact_dispersion
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/dispersion_impact_pinn_%x_%j.out
#SBATCH --error=logs/dispersion_impact_pinn_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH -A es_chatzi

set -euo pipefail

# Usage:
#   sbatch dispersion_pinn_impact.sbatch low
#   sbatch dispersion_pinn_impact.sbatch medium
#   sbatch dispersion_pinn_impact.sbatch high
#   sbatch dispersion_pinn_impact.sbatch all
# Default: all
CASE=${1:-all}

module purge
module load stack/2024-06
module load gcc/12.2.0
module load python_cuda/3.11.6

source ~/venvs/pinn_impact_gpu/bin/activate

cd ~/PINN_Impact_Damper

echo "Running dispersion analysis, case: ${CASE}"
echo "Start time: $(date)"

python -u PINN/dispersion_pinn_impact_fields_transmission.py --case "${CASE}"

echo "End time: $(date)"
