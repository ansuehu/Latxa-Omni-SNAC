"""Pick the answers whose Basque Roman numerals were read letter by letter, for re-synthesis.

Reads ``<src>/input/*.jsonl`` (the synthesize_answers.py input of the original run) and writes
``<out>/input/shard00-of-01.jsonl`` with every conversation that has an affected assistant turn.
The audio of its other assistant turns is hard-linked from ``<src>/wav``, so synthesize_answers.py
only synthesizes the affected turns. ``<out>/affected.jsonl`` lists them with old and new paths.

    python dataset_generation/roman_fix/select_turns.py --src $DS/latxa70b_answers_short_tts \
        --out $DS/latxa70b_answers_roman
"""
import argparse, csv, glob, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basque_roman import spell_roman

p = argparse.ArgumentParser()
p.add_argument("--src", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()

high_wer = set()
with open(args.src / "asr_wer" / "high_wer_turns.tsv", encoding="utf-8") as f:
    high_wer = {r["audio"] for r in csv.DictReader(f, delimiter="\t")}

(args.out / "input").mkdir(parents=True, exist_ok=True)
records = affected = linked = was_excluded = 0
with open(args.out / "input" / "shard00-of-01.jsonl", "w", encoding="utf-8") as rec_out, \
        open(args.out / "affected.jsonl", "w", encoding="utf-8") as aff_out:
    for path in sorted(glob.glob(str(args.src / "input" / "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            hits = [i for i, t in enumerate(rec["turns"]) if t["role"] == "assistant" and spell_roman(t["text"]) != t["text"]]
            if not hits:
                continue
            records += 1
            item = rec["id"]  # ids are already file-safe (instruct_en_N)
            for i, t in enumerate(rec["turns"]):
                if t["role"] != "assistant":
                    continue
                name = f"{item}-{i // 2 + 1}-assistant.flac"
                old, new = args.src / "wav" / item / name, args.out / "wav" / item / name
                if i in hits:
                    affected += 1
                    was_excluded += str(old) in high_wer
                    aff_out.write(json.dumps({"id": item, "turn": i // 2 + 1, "text": t["text"],
                                              "tts_text": spell_roman(t["text"]), "old_audio": str(old),
                                              "new_audio": str(new), "old_excluded": str(old) in high_wer},
                                             ensure_ascii=False) + "\n")
                elif old.exists() and not new.exists():
                    new.parent.mkdir(parents=True, exist_ok=True)
                    os.link(old, new)
                    linked += 1
            rec_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"{records} conversations, {affected} affected answers ({was_excluded} had been dropped as high-WER), "
      f"{linked} other answers linked")
