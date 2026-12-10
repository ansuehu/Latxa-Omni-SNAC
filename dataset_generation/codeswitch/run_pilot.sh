#!/usr/bin/env bash
# Code-switching pilot chain: Latxa-70B text -> OmniVoice (maider) -> ASR -> report.
#   OUT_DIR=/scratch/$USER/datasets/codeswitch_pilot bash dataset_generation/codeswitch/run_pilot.sh
# Run generate_text.py --mine first (CPU).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
OUT_DIR="${OUT_DIR:-/scratch/$USER/datasets/codeswitch_pilot}"
LISTEN="${LISTEN:-$HOME/codeswitch_pilot_listen}"
ENVS=${CONDA_ENVS:-$HOME/.conda/envs}
REFS=/scratch/$USER/datasets/InstructS2S-200K/refs_eu/refs.tsv
SB="sbatch --parsable"
E="export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 LATXA_OMNI_DIR=$PWD/../Latxa-Omni"
text=$($SB --job-name=cs-text --gres=gpu:2 --cpus-per-gpu=4 --mem=192G --time=02:00:00 \
  --output=.slurm/cs-text-%j.log --wrap "$E VLLM_WORKER_MULTIPROC_METHOD=spawn
$ENVS/latxa-txat/bin/python dataset_generation/codeswitch/generate_text.py --out-dir $OUT_DIR \
  --tensor-parallel-size 2 --quantization fp8 ${TEXT_ARGS:-}")
tts=$($SB --dependency=afterok:$text --job-name=cs-tts --gres=gpu:1 --cpus-per-gpu=8 --mem=48G --time=02:00:00 \
  --output=.slurm/cs-tts-%j.log --wrap "set -e; $E
for L in eu es en; do $ENVS/omnivoice/bin/python dataset_generation/synthesize_answers.py \
  --out-dir $OUT_DIR/\$L --num-shards 1 --shard-index 0 --language \$L --refs-tsv $REFS; done")
asr=$($SB --dependency=afterok:$tts --job-name=cs-asr --gres=gpu:1 --cpus-per-gpu=8 --mem=48G --time=01:00:00 \
  --output=.slurm/cs-asr-%j.log --wrap "set -e; $E
$ENVS/nemo/bin/python ../Latxa-Omni/dataset_generation/omnivoice/asr_wer.py \
  --metadata-file $OUT_DIR/eu/metadata/shard00-of-01.speech.jsonl --output-dir $OUT_DIR/eu/asr_wer
for L in es en; do $ENVS/omni-snac/bin/python dataset_generation/codeswitch/asr_whisper.py $OUT_DIR/\$L \$L; done
$ENVS/omni-snac/bin/python dataset_generation/codeswitch/report.py $OUT_DIR $LISTEN | tee $OUT_DIR/report.txt")
echo "text=$text tts=$tts asr=$asr"
