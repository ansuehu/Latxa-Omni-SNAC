"""Pick single-turn chat answers of the Stage 2 dataset for a second Basque voice.

Writes ``<out>/input/shardKK-of-NN.jsonl`` (synthesize_answers.py input: the user turn and the
answer, text unchanged) and ``<out>/selected.jsonl`` (the Stage 2 row id and conversation id of
each). Only rows whose spoken answer is the first assistant turn are taken, so each conversation
is one user turn and one answer and nothing else has to be synthesized.

    python dataset_generation/speakers/select_answers.py \
        --dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman_cs --out $DS/speakers/antton_answers
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_from_disk

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--n", type=int, default=40000)
p.add_argument("--num-shards", type=int, default=4)
p.add_argument("--seed", type=int, default=3407)
args = p.parse_args()

train = load_from_disk(args.dataset)["train"]
candidates = {}
for index, (row_id, turns) in enumerate(zip(train["id"], train["turns"])):
    audio = turns[-1].get("audio") or ""
    if row_id.startswith("tts_") or len(turns) != 2 or not audio.endswith("-1-assistant.flac"):
        continue
    conv = Path(audio).parent.name
    candidates.setdefault(conv, (row_id, turns))
convs = sorted(candidates)
random.Random(args.seed).shuffle(convs)
convs = convs[: args.n]

(args.out / "input").mkdir(parents=True, exist_ok=True)
shards = [open(args.out / "input" / f"shard{k:02d}-of-{args.num_shards:02d}.jsonl", "w", encoding="utf-8")
          for k in range(args.num_shards)]
with open(args.out / "selected.jsonl", "w", encoding="utf-8") as selected:
    for i, conv in enumerate(convs):
        row_id, turns = candidates[conv]
        record = {"split": "train", "id": conv, "turns": [
            {"role": "user", "text": turns[0].get("text") or ""},
            {"role": "assistant", "text": turns[1]["text"]},
        ]}
        shards[i % args.num_shards].write(json.dumps(record, ensure_ascii=False) + "\n")
        selected.write(json.dumps({"row_id": row_id, "conv": conv}) + "\n")
for f in shards:
    f.close()
print(f"{len(candidates)} single-turn answers, {len(convs)} selected -> {args.out}")
