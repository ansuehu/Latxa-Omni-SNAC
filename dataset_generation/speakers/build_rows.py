"""Build the multi-speaker Stage 2 dataset: the base dataset plus rows for the extra voices.

* Studio recordings (list_recordings.py, tokens in <snac-dir>/<speaker>/<id>.npy) become tts rows in
  the format of add_tts_rows.py: a written "read this aloud" turn and the same text spoken by that speaker.
* Antton's answers (select_answers.py + synthesize_answers.py, tokens in <snac-dir>/antton_answers/<conv>.npy,
  only those that passed the ASR filter) become copies of their Stage 2 rows with the answer audio,
  speaker and SNAC tokens replaced. The text is unchanged.
* In the base dataset the stale answer speaker label "aintzane" (that audio is maider) and empty labels
  become "maider", so the Spanish speaker aintzane_es is not confused with it.

--dev-per-speaker rows of each new speaker go to a ``dev_spk`` split; the rest is shuffled into train.

    python dataset_generation/speakers/build_rows.py --base $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman_cs \
        --root $DS/speakers --output $DS/latxa70b_answers_short_tts/dataset_snac_multispk
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

INSTRUCTIONS = Path(__file__).resolve().parents[1] / "multitask_instructions.json"
SPEAKERS = ["maider", "antton", "aintzane_es", "mikel_es", "cori_en", "phil_en"]

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--root", type=Path, required=True, help="has recordings.tsv, snac/ and antton_answers/")
p.add_argument("--audio-root", type=Path, default=Path("/data/aholab/tts"))
p.add_argument("--output", required=True)
p.add_argument("--dev-per-speaker", type=int, default=50)
p.add_argument("--seed", type=int, default=3407)
args = p.parse_args()

base = load_from_disk(args.base)
features = base["train"].features
instructions = json.load(open(INSTRUCTIONS, encoding="utf-8"))["tts"]
rng = random.Random(args.seed)
new = collections.defaultdict(list)

csv.field_size_limit(1 << 24)
with open(args.root / "recordings.tsv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"):
        npy = args.root / "snac" / r["speaker"] / f"{r['id']}.npy"
        if not npy.exists():
            continue
        new[r["speaker"]].append({
            "id": f"tts_{r['id']}",
            "turns": [
                {"audio": "", "instruction": rng.choice(instructions), "role": "user", "speaker": "",
                 "text": r["text"], "text_orig": ""},
                {"audio": str(args.audio_root / r["audio"]), "instruction": "", "role": "assistant",
                 "speaker": r["speaker"], "text": r["text"], "text_orig": ""},
            ],
            "answer_snac": str(npy),
            "answer_snac_len": len(np.load(npy, mmap_mode="r")),
        })

answers = args.root / "antton_answers"
selected = [json.loads(line) for line in open(answers / "selected.jsonl", encoding="utf-8")]
selected = {s["row_id"]: s["conv"] for s in selected
            if (args.root / "snac" / "antton_answers" / f"{s['conv']}.npy").exists()}
train = base["train"]
for index, row_id in enumerate(train["id"]):
    if row_id not in selected:
        continue
    row, conv = train[index], selected[row_id]
    npy = args.root / "snac" / "antton_answers" / f"{conv}.npy"
    last = dict(row["turns"][-1], audio=str(answers / "wav" / conv / f"{conv}-1-assistant.flac"), speaker="antton")
    row.update(id=f"{row_id}_antton", turns=row["turns"][:-1] + [last], answer_snac=str(npy),
               answer_snac_len=len(np.load(npy, mmap_mode="r")))
    new["antton"].append(row)

print({k: len(v) for k, v in new.items()})
print("hours:", {k: round(sum(r["answer_snac_len"] for r in v) / 7 / (24000 / 2048) / 3600, 1) for k, v in new.items()})
dev, extra = [], []
for speaker in SPEAKERS[1:]:
    rows = new[speaker]
    rng.shuffle(rows)
    dev += rows[: args.dev_per_speaker]
    extra += rows[args.dev_per_speaker:]


def relabel(turns):
    return {"turns": [dict(t, speaker="maider") if t["role"] == "assistant" and t.get("speaker") in ("aintzane", "")
                      else t for t in turns]}


out = {name: split.map(relabel, input_columns="turns", desc=f"relabel {name}") for name, split in base.items()}
out["train"] = concatenate_datasets([out["train"], Dataset.from_list(extra, features=features)]) \
    .shuffle(seed=args.seed).flatten_indices()
out["dev_spk"] = Dataset.from_list(dev, features=features)
DatasetDict(out).save_to_disk(args.output)
print({k: len(v) for k, v in out.items()}, "->", args.output)
print("train with --talker-speakers", ",".join(SPEAKERS))
