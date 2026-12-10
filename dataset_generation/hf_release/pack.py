"""Stage the new Latxa-Omni-SNAC data for the Hugging Face dataset repo (see README.md next to this file).

Only data made for this project is staged. Audio that already lives on the Hub is left out and rebuilt by
prepare.py: the composite_corpus_eu ASR clips, the English emotion corpora (CREMA-D, RAVDESS, ESD) and the
reference voices. The Aholab studio recordings and Hi-Fi TTS (extra talker voices) are left out too.

Layout of --out:
  stage1_multitask_v3/<split>.parquet     latxa_omni_multitask_v3_hf, file paths relative to the datasets root
  stage2_snac_multispk/<split>.parquet    latxa70b_answers_short_tts/dataset_snac_multispk, same
  answers_short/<split>.parquet           latxa70b_answers_short_hf, same
  raw/<path>                              generation outputs (jsonl/json), at their path under the datasets root
  audio/<name>/<name>-NNNNN.tar           audio and SNAC .npy files, tar members relative to the datasets root

    python dataset_generation/hf_release/pack.py --out /scratch/andoni.sudupe/hf_upload/Latxa-Omni-SNAC-data
"""

import argparse
import os
import shutil
import tarfile
from pathlib import Path

DS_ROOT = "/scratch/andoni.sudupe/datasets"
DATASETS = {
    "stage1_multitask_v3": "latxa_omni_multitask_v3_hf",
    "stage2_snac_multispk": "latxa70b_answers_short_tts/dataset_snac_multispk",
    "answers_short": "latxa70b_answers_short_hf",
}
AUDIO = {
    "questions": ["InstructS2S-200K/synthesized_omnivoice_eu/wav", "InstructS2S-200K/multiturn_augment/wav"],
    "answers_wav": ["latxa70b_answers_short_tts/wav"],
    "answers_snac": ["latxa70b_answers_short_tts/snac"],
    "roman": ["latxa70b_answers_roman/wav", "latxa70b_answers_roman/snac"],
    "antton_answers": ["speakers/antton_answers/wav", "speakers/snac/antton_answers"],
    "codeswitch": ["codeswitch_30k/eu/wav", "codeswitch_30k/es/wav", "codeswitch_30k/en/wav", "codeswitch_30k/snac"],
    "followups": ["followups_v3/wav"],
}
RAW = [
    "latxa70b_answers/*.jsonl",
    "st_en_latxa/en.*.jsonl", "st_en_latxa/es.*.jsonl", "st_en_latxa/sources.jsonl",
    "st_en_latxa/instructions_expanded.json",
    "followups_v3/*.jsonl",
    "paralinguistic_v3/*.jsonl",
    "latxa70b_answers_roman/affected.jsonl",
    "codeswitch_30k/sentences.jsonl", "codeswitch_30k/*entities.json", "codeswitch_30k/report.txt",
    "speakers/antton_answers/selected.jsonl", "speakers/antton_answers/kept.tsv",
]


def relative(path, root):
    return path[len(root) + 1:] if path.startswith(root + "/") else path


def export_datasets(root, out):
    from datasets import load_from_disk

    def rewrite(row):
        row["turns"] = [{**turn, "audio": relative(turn["audio"], root)} for turn in row["turns"]]
        if "answer_snac" in row:
            row["answer_snac"] = relative(row["answer_snac"], root)
        return row

    for name, path in DATASETS.items():
        for split, data in load_from_disk(f"{root}/{path}").items():
            target = out / name / f"{split}.parquet"
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            data.map(rewrite, num_proc=8).to_parquet(f"{target}.tmp")
            os.replace(f"{target}.tmp", target)
            print(name, split, len(data), flush=True)


def copy_raw(root, out):
    for pattern in RAW:
        for path in sorted(Path(root).glob(pattern)):
            target = out / "raw" / path.relative_to(root)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)


def files_under(folder):
    stack = [folder]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file():
                    yield entry.path, entry.stat().st_size


def pack_audio(root, out, shard_bytes, only):
    for name, folders in AUDIO.items():
        if only and name not in only:
            continue
        files = sorted(item for folder in folders for item in files_under(f"{root}/{folder}"))
        shards, current, size = [], [], 0
        for path, length in files:
            if current and size + length > shard_bytes:
                shards.append(current)
                current, size = [], 0
            current.append(path)
            size += length
        shards.append(current)
        (out / "audio" / name).mkdir(parents=True, exist_ok=True)
        print(f"{name}: {len(files)} files, {sum(n for _, n in files) / 1e9:.1f} GB, {len(shards)} shards", flush=True)
        for index, members in enumerate(shards):
            target = out / "audio" / name / f"{name}-{index:05d}.tar"
            if target.exists():
                continue
            with tarfile.open(f"{target}.tmp", "w") as tar:
                for path in members:
                    tar.add(path, arcname=relative(path, root), recursive=False)
            os.replace(f"{target}.tmp", target)


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).with_name("README.md"), out / "README.md")
    export_datasets(args.ds_root, out)
    copy_raw(args.ds_root, out)
    pack_audio(args.ds_root, out, int(args.shard_gb * 1e9), args.only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ds-root", default=DS_ROOT)
    parser.add_argument("--shard-gb", type=float, default=5.0)
    parser.add_argument("--only", nargs="*", help="pack only these audio groups")
    main(parser.parse_args())
