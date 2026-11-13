#!/bin/bash

WORKSPACE="/petrobr/parceirosbr/home/victor.setti/workspace"
PROJECT_ROOT="$WORKSPACE/Seismic-Transforms"

# Point to your setup script
SCRIPT_PATH="$PROJECT_ROOT/deeprock/deeprock/utils/setup_bsds.py"
export SIF="/petrobr/parceirosbr/spfm/singularity/amd64/deeprock/ngc/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif"

# Create a folder for the SLURM logs
LOG_DIR="$PROJECT_ROOT/outputs/setup_bsds"
mkdir -p "${LOG_DIR}/jobs_out"

sbatch <<EOT
#!/bin/bash
#SBATCH --job-name=setup_bsds
#SBATCH --nodes=1
#SBATCH --partition=cpu_amd
#SBATCH --account=spfm
#SBATCH --time=00:15:00
#SBATCH --output=${LOG_DIR}/jobs_out/%j.out
#SBATCH --error=${LOG_DIR}/jobs_out/%j.err

cd "\$SLURM_SUBMIT_DIR"

echo "Allocated nodes: \$SLURM_JOB_NODELIST"
echo "Installing py-bsds500"

singularity exec \
    --bind "$WORKSPACE":"$WORKSPACE" \
    --bind /petrobr/parceirosbr/home/vinicius.soares/workspace:/petrobr/parceirosbr/home/vinicius.soares/workspace \
    --bind /petrobr/parceirosbr/spfm:/petrobr/parceirosbr/spfm \
    "$SIF" bash -c "python3 $SCRIPT_PATH"
EOT

echo "✅ Submitted SLURM job to build py-bsds500 backend."
