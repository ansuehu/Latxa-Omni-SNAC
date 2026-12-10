#!/usr/bin/env bash
# Re-synthesize the answers whose Roman numerals OmniVoice read letter by letter, then patch Stage 2.
# Run select_turns.py first (CPU). Then, from the repo root:
#   bash dataset_generation/roman_fix/run.sh
# Writes $FIX/{wav,metadata,asr_wer,snac} and $SRC/dataset_snac_tts_roman; nothing old is changed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
DS=/scratch/$USER/datasets
SRC=$DS/latxa70b_answers_short_tts
FIX=${FIX:-$DS/latxa70b_answers_roman}
ENVS=${CONDA_ENVS:-$HOME/.conda/envs}
E="export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONPATH=$PWD LATXA_OMNI_DIR=$PWD/../Latxa-Omni"
SB="sbatch --parsable"
tts=$($SB --job-name=roman-tts --gres=gpu:1 --cpus-per-gpu=8 --mem=48G --time=04:00:00 \
  --output=.slurm/roman-tts-%j.log --wrap "set -e; $E
$ENVS/omnivoice/bin/python dataset_generation/synthesize_answers.py --out-dir $FIX --num-shards 1 --shard-index 0 \
  --language eu --refs-tsv $DS/InstructS2S-200K/refs_eu/refs.tsv")
asr=$($SB --dependency=afterok:$tts --job-name=roman-asr --gres=gpu:1 --cpus-per-gpu=8 --mem=48G --time=02:00:00 \
  --output=.slurm/roman-asr-%j.log --wrap "set -e; $E
$ENVS/nemo/bin/python ../Latxa-Omni/dataset_generation/omnivoice/asr_wer.py \
  --metadata-file $FIX/metadata/shard00-of-01.speech.jsonl --output-dir $FIX/asr_wer")
patch=$($SB --dependency=afterok:$asr --job-name=roman-patch --gres=gpu:1 --cpus-per-gpu=8 --mem=96G --time=02:00:00 \
  --output=.slurm/roman-patch-%j.log --wrap "set -e; $E
$ENVS/omni-snac/bin/python dataset_generation/roman_fix/encode_patch.py --fix-dir $FIX \
  --dataset $SRC/dataset_snac_tts --output-dataset $SRC/dataset_snac_tts_roman")
echo "tts=$tts asr=$asr patch=$patch"
