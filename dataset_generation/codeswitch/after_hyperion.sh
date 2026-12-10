#!/usr/bin/env bash
# Waits for the hyperion code-switching jobs (run_hyperion.sh), copies text and audio here, rewrites the
# audio paths in the metadata, then submits the ASR -> filter/SNAC/Stage 2 build jobs on this cluster.
# Run with nohup on the login node:
#   JOBS=<text>,<tts> nohup bash dataset_generation/codeswitch/after_hyperion.sh > .slurm/cs-after-hyperion.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS=${JOBS:?set JOBS to the hyperion job ids, comma-separated}
REMOTE=${REMOTE:-/scratch/asudupe/latxa-omni-snac/codeswitch_30k}
DS=/scratch/$USER/datasets
OUT=${OUT:-$DS/codeswitch_30k}
ENVS=${CONDA_ENVS:-$HOME/.conda/envs}
hyperion() { ssh -o BatchMode=yes hyperion "$@" 2> >(grep -v "module: command" >&2); }

while true; do
  states="$(hyperion "sacct -j $JOBS -n -X -o State" | tr -d ' ' | sort -u | tr '\n' ' ')" || states="ssh-failed"
  echo "$(date) hyperion jobs: $states"
  [[ -n "${states// /}" && ! "$states" =~ PENDING|RUNNING|REQUEUED|ssh-failed ]] && break
  sleep 300
done
[[ "$states" =~ ^(COMPLETED\ )+$ ]] || { echo "hyperion jobs did not all complete: $states"; exit 1; }

echo "$(date) copying"
mkdir -p "$OUT"
rsync -a "hyperion:$REMOTE/sentences.jsonl" "hyperion:$REMOTE/entities.json" "$OUT/"
for L in eu es en; do
  mkdir -p "$OUT/$L"
  rsync -a "hyperion:$REMOTE/$L/input" "hyperion:$REMOTE/$L/metadata" "hyperion:$REMOTE/$L/wav" "$OUT/$L/"
  sed -i "s#$REMOTE#$OUT#g" "$OUT/$L"/metadata/*.jsonl
done
sentences=$(wc -l < "$OUT/sentences.jsonl")
clips=$(find "$OUT"/{eu,es,en}/wav -name '*.flac' | wc -l)
echo "$(date) $sentences sentences, $clips clips"
# A few texts can fail TTS; many missing means a broken run.
(( clips >= sentences * 98 / 100 )) || { echo "too many clips missing, not building"; exit 1; }

E="export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONPATH=$PWD LATXA_OMNI_DIR=$PWD/../Latxa-Omni"
SB="sbatch --parsable"
asr=$($SB --job-name=cs-asr --gres=gpu:1 --cpus-per-gpu=8 --mem=64G --time=04:00:00 \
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
echo "$(date) submitted asr=$asr build=$build"
