#!/usr/bin/env bash
# Waits for the hyperion jobs of run_hyperion.sh, copies the SNAC tokens and Antton's answers here,
# then builds the multi-speaker Stage 2 dataset (build_rows.py, CPU only). Run with nohup on the login node:
#   JOBS=<rec>,<tts>,<asr>,<enc> nohup bash dataset_generation/speakers/after_hyperion.sh > .slurm/spk-after-hyperion.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS=${JOBS:?set JOBS to the hyperion job ids, comma-separated}
REMOTE=${REMOTE:-/scratch/asudupe/latxa-omni-snac/speakers}
DS=/scratch/$USER/datasets
OUT=${OUT:-$DS/speakers}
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
rsync -a "hyperion:$REMOTE/snac/" "$OUT/snac/"
A=antton_answers
rsync -a "hyperion:$REMOTE/$A/wav" "hyperion:$REMOTE/$A/metadata" "hyperion:$REMOTE/$A/asr_wer" \
  "hyperion:$REMOTE/$A/kept.tsv" "$OUT/$A/"
sed -i "s#$REMOTE#$OUT#g" "$OUT/$A"/metadata/*.jsonl "$OUT/$A"/asr_wer/*.jsonl "$OUT/$A/kept.tsv"
for d in "$OUT"/snac/*/; do echo "$(basename "$d"): $(ls "$d" | wc -l) clips"; done

echo "$(date) building"
HF_HUB_OFFLINE=1 PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES="" nice "$ENVS/omni-snac/bin/python" \
  dataset_generation/speakers/build_rows.py --base "$DS/latxa70b_answers_short_tts/dataset_snac_tts_roman_cs" \
  --root "$OUT" --output "$DS/latxa70b_answers_short_tts/dataset_snac_multispk"
echo "$(date) done"
