"""Pilot report: WER per language (Basque: also on non-entity words only) and a listening sample."""
import json, re, shutil, sys, random, difflib
from pathlib import Path

root, listen = Path(sys.argv[1]), Path(sys.argv[2])
sents = {json.loads(l)["id"]: json.loads(l) for l in open(root / "sentences.jsonl", encoding="utf-8")}
listen.mkdir(parents=True, exist_ok=True)
lines, rng = [], random.Random(0)
for lang, n_listen in (("eu", 25), ("es", 10), ("en", 8)):
    paths = sorted((root / lang / "asr_wer").glob("*.asr.jsonl"))
    if not paths:
        print(lang, "no ASR output"); continue
    recs = [json.loads(l) for path in paths for l in open(path, encoding="utf-8")]
    recs = [r for r in recs if r.get("role", "assistant") == "assistant"]
    errs = sum(r["word_errors"] for r in recs); words = sum(r["ref_words"] for r in recs)
    msg = f"{lang}: {len(recs)} clips of {sum(1 for s in sents.values() if s['lang'] == lang)} sentences, WER {errs / max(words, 1):.1%}"
    if lang == "eu":
        # Basque ASR spells foreign words by sound, so also score the other words only.
        ok = tot = 0
        for r in recs:
            ents = " ".join(sents.get(r["id"], {}).get("entities", [])).lower().split()
            ref, hyp = r["ref"].split(), set(r["hyp"].split())
            native = [w for w in ref if not any(w.startswith(e[:4]) for e in ents)]
            tot += len(native); ok += sum(w in hyp for w in native)
            r["native_miss"] = len(native) - sum(w in hyp for w in native)
        msg += f"; non-entity words found in ASR {ok / max(tot, 1):.1%}"
        bad = sum(r["native_miss"] > 1 for r in recs)
        msg += f"; clips with >1 non-entity miss: {bad}"
    print(msg)
    for r in rng.sample(recs, min(n_listen, len(recs))):
        name = f"{lang}_{Path(r['audio']).stem}.flac"
        shutil.copy(r["audio"], listen / name)
        s = sents.get(r["id"], {})
        lines.append(f"{name}\t{', '.join(s.get('entities', []))}\t{s.get('text', r['ref'])}\tASR: {r['hyp']}")
(listen / "index.tsv").write_text("file\tentities\ttext\tasr\n" + "\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(lines)} clips for listening in {listen}")
