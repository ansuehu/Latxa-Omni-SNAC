"""Whisper-large-v3 ASR (language forced) of the Spanish/English pilot clips, in asr_wer.py's output format."""
import json, re, sys, unicodedata
from pathlib import Path
import torch
from transformers import pipeline

def edits(ref, hyp):
    """Word-level Levenshtein distance."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def normalize(text):
    text = unicodedata.normalize("NFKC", text.lower())
    return " ".join(re.sub(r"[^\w\s']", " ", text).split())

lang_dir, language = Path(sys.argv[1]), sys.argv[2]
turns = []
for path in sorted((lang_dir / "metadata").glob("*.speech.jsonl")):
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        for t in rec["turns"]:
            if t.get("speech"):
                turns.append({"id": rec["id"], "audio": t["speech"], "ref": normalize(t.get("tts_text") or t["text"])})
asr = pipeline("automatic-speech-recognition", "openai/whisper-large-v3", torch_dtype=torch.float16, device="cuda")
outs = asr([t["audio"] for t in turns], batch_size=16, generate_kwargs={"language": language, "task": "transcribe"})
(lang_dir / "asr_wer").mkdir(exist_ok=True)
with open(lang_dir / "asr_wer" / "whisper.asr.jsonl", "w", encoding="utf-8") as f:
    for t, o in zip(turns, outs):
        t["hyp"] = normalize(o["text"])
        t["ref_words"] = len(t["ref"].split()); t["word_errors"] = edits(t["ref"].split(), t["hyp"].split())
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print(len(turns), "clips transcribed")
