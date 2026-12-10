"""SNAC-encode the re-synthesized Roman-numeral answers and write a patched Stage 2 dataset.

Every row of ``--dataset`` whose spoken answer (last turn's audio) is an affected clip gets the
new clip and its SNAC tokens; that covers the chat rows and the tts rows that reuse the same
answer. A new clip whose ASR WER is above ``--wer-threshold`` drops its rows, as the original
filter would have. Answers the original filter had dropped stay out (their rows were never built).
The original dataset and .npy files are not touched.

    python dataset_generation/roman_fix/encode_patch.py --fix-dir $DS/latxa70b_answers_roman \
        --dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts \
        --output-dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import DatasetDict, load_from_disk

from omni_speech.model.speech_generator.snac_codec import SnacCodec

p = argparse.ArgumentParser()
p.add_argument("--fix-dir", type=Path, required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--output-dataset", required=True)
p.add_argument("--wer-threshold", type=float, default=0.3)
args = p.parse_args()

affected = [json.loads(line) for line in open(args.fix_dir / "affected.jsonl", encoding="utf-8")]
asr = {}
for path in (args.fix_dir / "asr_wer").glob("*.asr.jsonl"):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        asr[r["audio"]] = r
wer = {a["new_audio"]: (asr[a["new_audio"]]["word_errors"] / max(asr[a["new_audio"]]["ref_words"], 1)
                        if a["new_audio"] in asr else None) for a in affected}
missing = [a for a in affected if wer[a["new_audio"]] is None]
print(f"{len(affected)} affected answers; {len(missing)} without new audio or ASR "
      f"(e.g. {[a['new_audio'] for a in missing[:3]]})")

codec = SnacCodec()
new = {}  # old audio -> (new audio, npy, length)
dropped = 0
for a in affected:
    w = wer[a["new_audio"]]
    if w is None or w > args.wer_threshold:
        dropped += 1
        continue
    npy = args.fix_dir / "snac" / a["id"] / f"{a['id']}-{a['turn']}.npy"
    if npy.exists():
        tokens = np.load(npy)
    else:
        audio, rate = sf.read(a["new_audio"], dtype="float32", always_2d=True)
        tokens = codec.encode(audio.T, rate)
        npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy, tokens)
    new[a["old_audio"]] = (a["new_audio"], str(npy), len(tokens))
bad = {a["old_audio"] for a in affected} - set(new)
print(f"kept {len(new)}, dropped {dropped} above WER {args.wer_threshold:.0%} or missing")

ds = load_from_disk(args.dataset)


def patch(row):
    spoken = row["turns"][-1].get("audio") or ""
    if spoken in new:
        audio, npy, n = new[spoken]
        row["turns"] = row["turns"][:-1] + [{**row["turns"][-1], "audio": audio}]
        row["answer_snac"], row["answer_snac_len"] = npy, n
    return row


out = {}
for name, split in ds.items():
    spoken = [t[-1].get("audio") or "" for t in split["turns"]]
    kinds = collections.Counter("patched" if s in new else "dropped" for s in spoken if s in new or s in bad)
    split = split.filter(lambda turns: (turns[-1].get("audio") or "") not in bad, input_columns="turns")
    out[name] = split.map(patch, desc=f"patching {name}")
    print(f"{name}: {len(ds[name])} -> {len(out[name])} rows", dict(kinds))
DatasetDict(out).save_to_disk(args.output_dataset)
print("saved", args.output_dataset)
