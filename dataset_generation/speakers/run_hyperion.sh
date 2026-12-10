#!/usr/bin/env bash
# Extra talker voices on hyperion (user asudupe), at most 4 GPUs at once:
#  * spk-rec: SNAC tokens of the studio recordings in recordings.tsv (list_recordings.py; audio copied to $R/aholab).
#  * spk-tts: OmniVoice speaks the answers chosen by select_answers.py in Antton's voice (one GPU per shard).
#  * spk-asr: Basque ASR of those answers (NeMo), then spk-enc: SNAC tokens of the answers with WER <= 30%.
# The Stage 2 rows are built on the other cluster after copying $R/snac and the answers back (build_rows.py).
#   cd ~/Latxa-Omni-SNAC && bash dataset_generation/speakers/run_hyperion.sh
# PARTS=answers or PARTS=rec submits only one of the two (default: both).
set -euo pipefail
cd "$HOME/Latxa-Omni-SNAC"
mkdir -p .slurm
R=${R:-/scratch/asudupe/latxa-omni-snac/speakers}
A=$R/antton_answers
SHARDS=$(ls "$A"/input/*.jsonl | wc -l)
ENVS=/scratch/asudupe/conda-env
printf 'speaker\twav\ttext\nantton\t%s\tZeintzuk dira arreta zerbitzurik okerrena eskaintzen dituzten telefono konpainiak?\n' \
  "$A/refs/antton.wav" > "$A/refs.tsv"
PARTS=${PARTS:-rec,answers}
E="export HF_HOME=/scratch/asudupe/hf_home HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONPATH=$PWD LATXA_OMNI_DIR=$HOME/Latxa-Omni"
SB="sbatch --parsable --account=hitz-exclusive --partition=hitz-exclusive --constraint=a100-sxm4"
rec=- tts=- asr=- enc=-
if [[ $PARTS == *rec* ]]; then
rec=$($SB --job-name=spk-rec --gres=gpu:1 --cpus-per-gpu=8 --mem-per-gpu=64G --time=12:00:00 \
  --output=.slurm/spk-rec-%j.log --wrap "set -e; $E
$ENVS/omni-snac/bin/python dataset_generation/speakers/encode_list.py --list $R/recordings.tsv --audio-root $R/aholab \
  --out $R/snac")
fi
if [[ $PARTS == *answers* ]]; then
tts=$($SB --job-name=spk-tts --array=0-$((SHARDS - 1)) --gres=gpu:1 --cpus-per-gpu=8 --mem-per-gpu=64G \
  --time=24:00:00 --output=.slurm/spk-tts-%A_%a.log --wrap "set -e; $E
$ENVS/omnivoice/bin/python dataset_generation/synthesize_answers.py --out-dir $A --num-shards $SHARDS \
  --shard-index \$SLURM_ARRAY_TASK_ID --language eu --refs-tsv $A/refs.tsv --answer-speaker antton")
asr=$($SB --dependency=afterok:$tts --job-name=spk-asr --gres=gpu:1 --cpus-per-gpu=8 --mem-per-gpu=64G \
  --time=12:00:00 --output=.slurm/spk-asr-%j.log --wrap "set -e; $E
for M in $A/metadata/*.speech.jsonl; do
  $ENVS/nemo/bin/python \$HOME/Latxa-Omni/dataset_generation/omnivoice/asr_wer.py --metadata-file \$M --output-dir $A/asr_wer
done")
enc=$($SB --dependency=afterok:$asr --job-name=spk-enc --gres=gpu:1 --cpus-per-gpu=8 --mem-per-gpu=64G \
  --time=12:00:00 --output=.slurm/spk-enc-%j.log --wrap "set -e; $E
$ENVS/omni-snac/bin/python - <<'PY'
import glob, json
kept = total = 0
with open('$A/kept.tsv', 'w', encoding='utf-8') as out:
    out.write('speaker\tid\taudio\n')
    for path in sorted(glob.glob('$A/asr_wer/*.asr.jsonl')):
        for line in open(path, encoding='utf-8'):
            r = json.loads(line)
            if r.get('role', 'assistant') != 'assistant':
                continue
            total += 1
            if r['word_errors'] / max(r['ref_words'], 1) <= 0.3:
                kept += 1
                out.write(f\"antton_answers\t{r['id']}\t{r['audio']}\n\")
print(kept, 'of', total, 'answers kept (WER <= 30%)')
PY
$ENVS/omni-snac/bin/python dataset_generation/speakers/encode_list.py --list $A/kept.tsv --out $R/snac")
fi
echo "rec=$rec tts=$tts asr=$asr enc=$enc"
