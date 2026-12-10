#!/usr/bin/env bash
#SBATCH --job-name=latxa-omni-snac-duplex
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=64GB
#SBATCH --time=08:00:00
#SBATCH --output=.slurm/latxa-omni-snac-duplex-%j.out.log
#SBATCH --error=.slurm/latxa-omni-snac-duplex-%j.err.log

# Hands-free demo with barge-in (duplex_demo.py) on one GPU.
#   MODEL_PATH=<stage2 ckpt> sbatch omni_speech/serve/run_duplex_demo.slurm [duplex_demo.py flags]
# Then tunnel to the node and open http://localhost:7861 in Chrome (the microphone needs localhost):
#   ssh -N -L 7861:<node>:7861 <login node>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a Stage 2 checkpoint}"
PORT="${PORT:-7861}"
echo "Duplex demo on http://$(hostname):$PORT"
${CONDA_ENVS:-$HOME/.conda/envs}/${CONDA_ENV:-omni-snac}/bin/python omni_speech/serve/duplex_demo.py \
    --model-path "$MODEL_PATH" --port "$PORT" "$@"
