"""List the studio recordings used as extra talker voices: speaker, lang, id, audio, text (TSV).

Audio paths are relative to --root (/data/aholab/tts), so the same list works on another cluster.

* antton (eu): Sonora, every clip.
* aintzane_es, mikel_es (es): every clip.
* cori_en (Hi-Fi TTS 92, female), phil_en (Hi-Fi TTS 6097, male): --per-english clips of 2-15 s
  from the clean train manifests, with the normalized (numbers spelled) text.

    python dataset_generation/speakers/list_recordings.py --out $DS/speakers/recordings.tsv
"""
import argparse
import csv
import json
import random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=Path("/data/aholab/tts"))
p.add_argument("--out", type=Path, required=True)
p.add_argument("--per-english", type=int, default=10000)
p.add_argument("--seed", type=int, default=3407)
args = p.parse_args()

HIFI = "en/hi_fi_tts/slr109/hi_fi_tts_v0/hi_fi_tts_v0"
rows = []
for speaker, lang, folder in [("antton", "eu", "eu/sonora/antton"), ("aintzane_es", "es", "es/female/aintzane"),
                              ("mikel_es", "es", "es/male/mikel")]:
    for wav in sorted((args.root / folder).glob("*_24k.wav")):
        stem = wav.name[: -len("_24k.wav")]
        txt = wav.with_name(stem + ".txt")
        text = " ".join(txt.read_text(encoding="utf-8", errors="replace").split()) if txt.exists() else ""
        if text:
            rows.append((speaker, lang, f"{speaker}_{stem}", str(wav.relative_to(args.root)), text))
rng = random.Random(args.seed)
for speaker, reader in [("cori_en", "92"), ("phil_en", "6097")]:
    manifest = [json.loads(line) for line in open(args.root / HIFI / f"{reader}_manifest_clean_train.json")]
    manifest = [m for m in manifest if 2 <= m["duration"] <= 15 and m["text_normalized"].strip()]
    for m in rng.sample(manifest, min(args.per_english, len(manifest))):
        stem = Path(m["audio_filepath"]).stem
        rows.append((speaker, "en", f"{speaker}_{stem}", f"{HIFI}/{m['audio_filepath']}", m["text_normalized"].strip()))

args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
    w.writerow(["speaker", "lang", "id", "audio", "text"])
    w.writerows(rows)
counts = {}
for r in rows:
    counts[r[0]] = counts.get(r[0], 0) + 1
print(counts, "->", args.out)
