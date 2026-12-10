"""Turn a download of Ansu/Latxa-Omni-SNAC-data back into the training folders (see README.md next to this file).

  1. Unpacks audio/**/*.tar and copies raw/ into --ds-root.
  2. Rebuilds the audio that was not uploaded because it is already on the Hub:
     - ASR / speech-translation clips from HiTZ/composite_corpus_eu_v2.1 (--composite-dir),
     - emotion clips from mteb/crema-d, birgermoell/ravdess and AbstractTTS/ESD_english (--emotion-dir).
  3. Writes the load_from_disk datasets with absolute paths under --ds-root:
       latxa_omni_multitask_v3_hf                          (Stage 1)
       latxa70b_answers_short_tts/dataset_snac_multispk    (Stage 2)
       latxa70b_answers_short_hf
     Rows whose user audio or answer_snac file is missing are dropped and counted.

    python dataset_generation/hf_release/prepare.py --repo-dir hf/Latxa-Omni-SNAC-data --ds-root data \
        --composite-dir hf/composite_corpus_eu_v2.1/data --emotion-dir hf/emotion
"""

import argparse
import io
import os
import shutil
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

DATASETS = {
    "stage1_multitask_v3": "latxa_omni_multitask_v3_hf",
    "stage2_snac_multispk": "latxa70b_answers_short_tts/dataset_snac_multispk",
    "answers_short": "latxa70b_answers_short_hf",
}
ASR_DIR = "latxa_omni_multitask/audio/asr/"
EMOTION_DIR = "paralinguistic_v3/wav/"


def unpack(repo, root):
    for tar_path in sorted(repo.glob("audio/*/*.tar")):
        done = root / ".unpacked" / tar_path.name
        if done.exists():
            continue
        with tarfile.open(tar_path) as tar:
            tar.extractall(root, filter="data")
        done.parent.mkdir(parents=True, exist_ok=True)
        done.touch()
        print("unpacked", tar_path.name, flush=True)
    if (repo / "raw").is_dir():
        shutil.copytree(repo / "raw", root, dirs_exist_ok=True)


def wanted_paths(repo, prefix):
    """Relative user-audio paths under `prefix` that the Stage 1 rows point to."""
    paths = set()
    for parquet in sorted((repo / "stage1_multitask_v3").glob("*.parquet")):
        for turns in pq.read_table(parquet, columns=["turns"]).column("turns").to_pylist():
            paths.update(t["audio"] for t in turns if t["audio"].startswith(prefix))
    return paths


def rebuild_asr(repo, root, composite_dir):
    by_name = {}
    for path in wanted_paths(repo, ASR_DIR):
        if not (root / path).exists():
            by_name[Path(path).stem] = root / path
    print(f"asr clips to rebuild: {len(by_name)}", flush=True)
    for parquet in sorted(Path(composite_dir).rglob("*.parquet")):
        if not by_name:
            break
        for batch in pq.ParquetFile(parquet).iter_batches(columns=["audio"], batch_size=256):
            for audio in batch.column("audio").to_pylist():
                target = by_name.pop(Path(audio["path"]).stem, None)
                if target is None:
                    continue
                waveform, rate = sf.read(io.BytesIO(audio["bytes"]))
                target.parent.mkdir(parents=True, exist_ok=True)
                sf.write(target, waveform, rate, format="FLAC")
    if by_name:
        print(f"asr clips not found in {composite_dir}: {len(by_name)}", flush=True)


def rebuild_emotion(repo, root, emotion_dir, workers):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paralinguistics"))
    import prepare_clips

    prepare_clips.DATASETS = Path(emotion_dir)
    wanted = {p for p in wanted_paths(repo, EMOTION_DIR) if not (root / p).exists()}
    print(f"emotion clips to rebuild: {len(wanted)}", flush=True)
    jobs = []
    for corpus in (prepare_clips.crema, prepare_clips.ravdess, prepare_clips.esd):
        for meta, data in corpus():
            path = f"{EMOTION_DIR}{meta['corpus']}/{meta['id']}.wav"
            if path in wanted:
                jobs.append((meta, data, root / path))
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(prepare_clips.process, jobs, chunksize=16):
            pass
    print(f"emotion clips written: {len(jobs)} of {len(wanted)}", flush=True)


def absolute(path, root):
    return path if not path or os.path.isabs(path) else str(root / path)


def write_datasets(repo, root, workers):
    from datasets import Dataset, DatasetDict

    def rewrite(row):
        row["turns"] = [{**turn, "audio": absolute(turn["audio"], root)} for turn in row["turns"]]
        needed = [t["audio"] for t in row["turns"] if t["role"] == "user" and t["audio"]]
        if "answer_snac" in row:
            row["answer_snac"] = absolute(row["answer_snac"], root)
            needed.append(row["answer_snac"])
        row["_missing"] = next((p for p in needed if not os.path.exists(p)), "")
        return row

    for name, target in DATASETS.items():
        splits = {}
        for parquet in sorted((repo / name).glob("*.parquet")):
            data = Dataset.from_parquet(str(parquet)).map(rewrite, num_proc=workers)
            missing = Counter("/".join(p.split("/")[:-2]) for p in data["_missing"] if p)
            splits[parquet.stem] = data.filter(lambda p: not p, input_columns="_missing",
                                               num_proc=workers).remove_columns("_missing")
            dropped = len(data) - len(splits[parquet.stem])
            print(f"{name}/{parquet.stem}: {len(splits[parquet.stem])} rows, dropped {dropped}"
                  + (f" (missing under {dict(missing.most_common(5))})" if dropped else ""), flush=True)
        DatasetDict(splits).save_to_disk(str(root / target))


def main(args):
    repo, root = Path(args.repo_dir).resolve(), Path(args.ds_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    unpack(repo, root)
    if args.composite_dir:
        rebuild_asr(repo, root, args.composite_dir)
    if args.emotion_dir:
        rebuild_emotion(repo, root, args.emotion_dir, args.workers)
    write_datasets(repo, root, args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-dir", required=True, help="local download of Ansu/Latxa-Omni-SNAC-data")
    parser.add_argument("--ds-root", required=True, help="where the training folders are written")
    parser.add_argument("--composite-dir", help="HiTZ/composite_corpus_eu_v2.1 download (parquet files)")
    parser.add_argument("--emotion-dir", help="folder with crema_d_mteb/, birgermoell_ravdess/, "
                                              "AbstractTTS_ESD_english/")
    parser.add_argument("--workers", type=int, default=16)
    main(parser.parse_args())
