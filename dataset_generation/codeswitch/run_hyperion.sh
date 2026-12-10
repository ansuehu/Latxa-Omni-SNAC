#!/usr/bin/env bash
# Text and TTS of the code-switching data on hyperion (user asudupe); ASR, filtering and the Stage 2
# build run on the other cluster after copying the audio back (hyperion has no NeMo env).
# At most 4 GPUs at once: the text job takes 2, then the 12 TTS tasks run 4 at a time.
#   cd ~/Latxa-Omni-SNAC && bash dataset_generation/codeswitch/run_hyperion.sh
# Needs $ROOT/mined_entities.json (generate_text.py --mine) and ~/Latxa-Omni/dataset_generation/omnivoice.
set -euo pipefail
cd "$HOME/Latxa-Omni-SNAC"
mkdir -p .slurm
ROOT=${ROOT:-/scratch/asudupe/latxa-omni-snac/codeswitch_30k}
SHARDS=${SHARDS:-4}
N_EU=${N_EU:-21000} N_ES=${N_ES:-6000} N_EN=${N_EN:-3000}
ENVS=/scratch/asudupe/conda-env
REFS=$ROOT/refs.tsv
printf 'speaker\twav\ttext\nmaider\t/scratch/asudupe/latxa-omni-snac/followups_v3/refs/maider.wav\tZeintzuk dira arreta zerbitzurik okerrena eskaintzen dituzten telefono konpainiak?\n' > "$REFS"
E="export HF_HOME=/scratch/asudupe/hf_home HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 LATXA_OMNI_DIR=$HOME/Latxa-Omni"
SB="sbatch --parsable --account=hitz-exclusive --partition=hitz-exclusive --constraint=a100-sxm4"
text=$($SB --job-name=cs-text --gres=gpu:2 --cpus-per-gpu=8 --mem=256G --time=12:00:00 \
  --output=.slurm/cs-text-%j.log --wrap "set -e; $E TOKENIZERS_PARALLELISM=true VLLM_WORKER_MULTIPROC_METHOD=spawn
$ENVS/latxa-txat/bin/python dataset_generation/codeswitch/generate_text.py --out-dir $ROOT \
  --model HiTZ/Latxa-Llama-3.1-70B-Instruct --tensor-parallel-size 2 --max-model-len 2048 \
  --n-eu $N_EU --n-es $N_ES --n-en $N_EN --per-category 50 --mined-share 0.25 --num-shards $SHARDS")
tts=$($SB --dependency=afterok:$text --job-name=cs-tts --array=0-$((3 * SHARDS - 1))%4 --gres=gpu:1 --cpus-per-gpu=8 \
  --mem-per-gpu=64G --time=12:00:00 --output=.slurm/cs-tts-%A_%a.log --wrap "set -e; $E
LANGS=(eu es en); L=\${LANGS[\$((SLURM_ARRAY_TASK_ID / $SHARDS))]}; K=\$((SLURM_ARRAY_TASK_ID % $SHARDS))
$ENVS/omnivoice/bin/python dataset_generation/synthesize_answers.py --out-dir $ROOT/\$L \
  --num-shards $SHARDS --shard-index \$K --language \$L --refs-tsv $REFS")
echo "text=$text tts=$tts"
