#!/usr/bin/env bash
# Code-switching talker data, full run: Latxa-70B text -> OmniVoice (maider) -> ASR -> filter + SNAC
# -> Stage 2 rows, merged into dataset_snac_tts_roman. Run generate_text.py --mine first (CPU).
#   bash dataset_generation/codeswitch/run_full.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
DS=/scratch/$USER/datasets
OUT=${OUT:-$DS/codeswitch_30k}
SHARDS=${SHARDS:-4}
N_EU=${N_EU:-21000} N_ES=${N_ES:-6000} N_EN=${N_EN:-3000}
ENVS=${CONDA_ENVS:-$HOME/.conda/envs}
REFS=$DS/InstructS2S-200K/refs_eu/refs.tsv
E="export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONPATH=$PWD LATXA_OMNI_DIR=$PWD/../Latxa-Omni"
SB="sbatch --parsable"
text=$($SB --job-name=cs-text --gres=gpu:2 --cpus-per-gpu=4 --mem=192G --time=06:00:00 \
  --output=.slurm/cs-text-%j.log --wrap "$E VLLM_WORKER_MULTIPROC_METHOD=spawn
$ENVS/latxa-txat/bin/python dataset_generation/codeswitch/generate_text.py --out-dir $OUT \
  --tensor-parallel-size 2 --quantization fp8 --n-eu $N_EU --n-es $N_ES --n-en $N_EN \
  --per-category 50 --mined-share 0.25 --num-shards $SHARDS")
# One task per (language, shard).
tts=$($SB --dependency=afterok:$text --job-name=cs-tts --array=0-$((3 * SHARDS - 1)) --gres=gpu:1 --cpus-per-gpu=8 \
  --mem=48G --time=06:00:00 --output=.slurm/cs-tts-%A_%a.log --wrap "set -e; $E
LANGS=(eu es en); L=\${LANGS[\$((SLURM_ARRAY_TASK_ID / $SHARDS))]}; K=\$((SLURM_ARRAY_TASK_ID % $SHARDS))
$ENVS/omnivoice/bin/python dataset_generation/synthesize_answers.py --out-dir $OUT/\$L \
  --num-shards $SHARDS --shard-index \$K --language \$L --refs-tsv $REFS")
asr=$($SB --dependency=afterok:$tts --job-name=cs-asr --gres=gpu:1 --cpus-per-gpu=8 --mem=64G --time=04:00:00 \
  --output=.slurm/cs-asr-%j.log --wrap "set -e; $E
for M in $OUT/eu/metadata/*.speech.jsonl; do
  $ENVS/nemo/bin/python ../Latxa-Omni/dataset_generation/omnivoice/asr_wer.py --metadata-file \$M --output-dir $OUT/eu/asr_wer
done
for L in es en; do $ENVS/omni-snac/bin/python dataset_generation/codeswitch/asr_whisper.py $OUT/\$L \$L; done
$ENVS/omni-snac/bin/python dataset_generation/codeswitch/report.py $OUT \$HOME/codeswitch_30k_listen | tee $OUT/report.txt")
build=$($SB --dependency=afterok:$asr --job-name=cs-build --gres=gpu:1 --cpus-per-gpu=8 --mem=128G --time=04:00:00 \
  --output=.slurm/cs-build-%j.log --wrap "set -e; $E
$ENVS/omni-snac/bin/python dataset_generation/codeswitch/build_stage2.py --root $OUT --output-dataset $OUT/dataset_snac \
  --merge-into $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman \
  --merged-dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman_cs")
echo "text=$text tts=$tts asr=$asr build=$build"
