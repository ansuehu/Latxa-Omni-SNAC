"""SNAC-encode the clips of a TSV (columns speaker, id, audio) to <out>/<speaker>/<id>.npy.

Relative audio paths are taken under --audio-root. Existing .npy files are kept, so it resumes;
--num-shards/--shard-index split the list across GPUs.

    python dataset_generation/speakers/encode_list.py --list recordings.tsv --audio-root /data/aholab/tts \
        --out $DS/speakers/snac
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from omni_speech.model.speech_generator.snac_codec import SnacCodec

p = argparse.ArgumentParser()
p.add_argument("--list", type=Path, required=True)
p.add_argument("--audio-root", type=Path, default=Path("."))
p.add_argument("--out", type=Path, required=True)
p.add_argument("--num-shards", type=int, default=1)
p.add_argument("--shard-index", type=int, default=0)
args = p.parse_args()

csv.field_size_limit(1 << 24)
with open(args.list, encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
rows = rows[args.shard_index :: args.num_shards]
codec = SnacCodec()
done = failed = 0
for row in rows:
    out = args.out / row["speaker"] / f"{row['id']}.npy"
    if out.exists():
        continue
    try:
        audio, rate = sf.read(args.audio_root / row["audio"], dtype="float32", always_2d=True)
        tokens = codec.encode(audio.T, rate)
    except Exception as exc:  # a broken file should not stop the rest
        print(f"failed {row['audio']}: {exc}", flush=True)
        failed += 1
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, tokens)
    done += 1
    if done % 2000 == 0:
        print(f"{done} encoded", flush=True)
print(f"shard {args.shard_index}/{args.num_shards}: {len(rows)} clips, {done} encoded, {failed} failed")
