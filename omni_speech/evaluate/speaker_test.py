"""Speak the same answers in every voice of a multi-speaker talker.

Takes one dev_spk row per language (eu, es, en), speaks its reference answer
(teacher-forced text) with each speaker in talker_speakers, and writes
<out>/<lang>-<speaker>.wav plus summary.tsv with each clip's length and median
F0 (a quick check that male and female voices come out as such), and texts.json with the full texts.
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import load_from_disk

from omni_speech.model.builder import QWEN3_5_MODEL_TYPES, load_pretrained_model
from omni_speech.model.speech_generator.snac_codec import SNAC_SAMPLE_RATE, SnacCodec
from omni_speech.train.stage2 import Stage2Dataset, synthesize_reference

# Which dev_spk speaker gives the text for each language.
TEXT_FROM = {"eu": "antton", "es": "mikel_es", "en": "cori_en"}


def pick_rows(dataset, min_units, max_units):
    picked = {}
    for index in range(len(dataset)):
        speaker = dataset.speaker(index)
        length = int(dataset.rows[index]["answer_snac_len"])
        for lang, source in TEXT_FROM.items():
            if lang not in picked and speaker == source and min_units <= length <= max_units:
                picked[lang] = index
    return picked


def median_f0(wav):
    wav = librosa.resample(wav, orig_sr=SNAC_SAMPLE_RATE, target_sr=16000)
    f0, voiced, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=16000)
    return float(np.nanmedian(f0[voiced])) if voiced.any() else float("nan")


def main(args):
    with open(Path(args.model_path) / "config.json", encoding="utf-8") as stream:
        model_type = json.load(stream)["model_type"]
    conv_mode = "qwen3_5" if model_type in QWEN3_5_MODEL_TYPES else "llama_3"
    tokenizer, model, _ = load_pretrained_model(args.model_path, None, s2s=True)
    model.eval()
    speakers = model.speech_generator.speakers
    if not speakers:
        raise ValueError(f"{args.model_path} has a single-speaker talker")
    dataset = Stage2Dataset(load_from_disk(args.dataset)["dev_spk"], tokenizer, model.config,
                            "mel", 128, None, conv_mode)
    rows = pick_rows(dataset, args.min_units, args.max_units)
    codec = SnacCodec()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["lang\tspeaker\tseconds\tf0_hz\ttext"]
    texts = {}
    for lang, index in rows.items():
        text = texts[lang] = dataset.turns(index)[-1]["text"]
        for speaker in speakers:
            torch.manual_seed(args.seed)
            wav = synthesize_reference(model, dataset, index, codec, speaker=speaker,
                                       temperature=args.temperature, max_tokens=2048)
            sf.write(out / f"{lang}-{speaker}.wav", wav, SNAC_SAMPLE_RATE)
            line = f"{lang}\t{speaker}\t{len(wav) / SNAC_SAMPLE_RATE:.1f}\t{median_f0(wav):.0f}\t{text[:80]}"
            print(line, flush=True)
            lines.append(line)
    (out / "texts.json").write_text(json.dumps(texts, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", required=True, help="a multi-speaker Stage 2 checkpoint")
    parser.add_argument("--dataset", required=True, help="a dataset with a dev_spk split")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-units", type=int, default=300)
    parser.add_argument("--max-units", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
