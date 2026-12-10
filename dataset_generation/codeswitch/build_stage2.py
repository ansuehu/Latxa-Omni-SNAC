"""Filter the code-switching clips by ASR, SNAC-encode them and build Stage 2 tts rows.

Keeps a Basque clip when at most ``--max-native-miss`` of its non-entity words are missing from
the Basque ASR transcript (that ASR spells foreign names by sound, so they are not scored), and a
Spanish/English clip when its Whisper WER is at most ``--max-wer``, with numbers left out
(the texts spell them, Whisper writes digits). Each kept clip becomes a row in
the format of add_tts_rows.py: a written "read this aloud" turn (one of the tts instructions) and
the same text as the spoken answer. ``--dev-size`` rows go to a ``dev_cs`` split.

With ``--merge-into``, also writes that Stage 2 dataset plus these rows (train shuffled in, the
``dev_cs`` split added, other splits unchanged) to ``--merged-dataset``.

    python dataset_generation/codeswitch/build_stage2.py --root $DS/codeswitch_30k \
        --output-dataset $DS/codeswitch_30k/dataset_snac \
        --merge-into $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman \
        --merged-dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman_cs
"""
import argparse
import collections
import json
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

from omni_speech.model.speech_generator.snac_codec import SnacCodec

INSTRUCTIONS = Path(__file__).resolve().parents[1] / "multitask_instructions.json"

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
p.add_argument("--output-dataset", required=True)
p.add_argument("--max-native-miss", type=int, default=1)
p.add_argument("--max-wer", type=float, default=0.2)
p.add_argument("--dev-size", type=int, default=300)
p.add_argument("--speaker", default="maider")
p.add_argument("--seed", type=int, default=3407)
p.add_argument("--merge-into")
p.add_argument("--merged-dataset")
args = p.parse_args()

sents = {}
for line in open(args.root / "sentences.jsonl", encoding="utf-8"):
    s = json.loads(line)
    sents[s["id"]] = s


def native_misses(rec, entities):
    ents = " ".join(entities).lower().split()
    hyp = set(rec["hyp"].split())
    return sum(w not in hyp for w in rec["ref"].split() if not any(w.startswith(e[:4]) for e in ents))


# Whisper writes digits for the spelled numbers, so numbers are left out of the es/en score.
NUMBER_WORDS = set("""
zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million
billion and first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth twentieth
hundredth thousandth eighty-eighth
cero uno una un dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis
diecisiete dieciocho diecinueve veinte veintiuno veintiún veintidós veintitrés veinticuatro veinticinco
veintiséis veintisiete veintiocho veintinueve treinta cuarenta cincuenta sesenta setenta ochenta noventa
cien ciento doscientos doscientas trescientos trescientas cuatrocientos cuatrocientas quinientos quinientas
seiscientos seiscientas setecientos setecientas ochocientos ochocientas novecientos novecientas mil millón
millones y
""".split())


def edits(ref, hyp):
    """Word-level Levenshtein distance."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer_without_numbers(rec):
    ref = [w for w in rec["ref"].replace("-", " ").split() if w not in NUMBER_WORDS]
    hyp = [w for w in rec["hyp"].replace("-", " ").split() if w not in NUMBER_WORDS and not any(c.isdigit() for c in w)]
    return edits(ref, hyp) / max(len(ref), 1)


kept, stats = [], collections.Counter()
for lang in ("eu", "es", "en"):
    for path in sorted((args.root / lang / "asr_wer").glob("*.asr.jsonl")):
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("role", "assistant") != "assistant" or rec["id"] not in sents:
                continue
            s = sents[rec["id"]]
            if lang == "eu":
                ok = native_misses(rec, s["entities"]) <= args.max_native_miss
            else:
                ok = wer_without_numbers(rec) <= args.max_wer
            stats[f"{lang} {'kept' if ok else 'dropped'}"] += 1
            if ok:
                kept.append((s, rec["audio"]))
print(dict(sorted(stats.items())))

codec = SnacCodec()
instructions = json.load(open(INSTRUCTIONS, encoding="utf-8"))["tts"]
rng = random.Random(args.seed)
rows = []
for s, audio_path in kept:
    npy = args.root / "snac" / s["lang"] / f"{s['id']}.npy"
    if npy.exists():
        tokens = np.load(npy)
    else:
        audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        tokens = codec.encode(audio.T, rate)
        npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy, tokens)
    rows.append({
        "id": f"tts_{s['id']}",
        "turns": [
            {"audio": "", "instruction": rng.choice(instructions), "role": "user", "speaker": "",
             "text": s["text"], "text_orig": ""},
            {"audio": audio_path, "instruction": "", "role": "assistant", "speaker": args.speaker,
             "text": s["text"], "text_orig": ""},
        ],
        "answer_snac": str(npy),
        "answer_snac_len": len(tokens),
    })

rng.shuffle(rows)
features = load_from_disk(args.merge_into)["train"].features if args.merge_into else None
cs = DatasetDict({
    "train": Dataset.from_list(rows[args.dev_size:], features=features),
    "dev_cs": Dataset.from_list(rows[: args.dev_size], features=features),
})
cs.save_to_disk(args.output_dataset)
print(cs)
print("hours of audio:", round(sum(r["answer_snac_len"] for r in rows) / 7 / (24000 / 2048) / 3600, 1))

if args.merge_into:
    base = load_from_disk(args.merge_into)
    merged = {name: split for name, split in base.items()}
    merged["train"] = concatenate_datasets([base["train"], cs["train"]]).shuffle(seed=args.seed).flatten_indices()
    merged["dev_cs"] = cs["dev_cs"]
    DatasetDict(merged).save_to_disk(args.merged_dataset)
    print({k: len(v) for k, v in merged.items()}, "->", args.merged_dataset)
