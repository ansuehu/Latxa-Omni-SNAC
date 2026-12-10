"""Talker-only TTS text with foreign (Spanish/English) names and terms, written by Latxa-70B.

Two steps:

  --mine (CPU): collect capitalised foreign-looking words from the Latxa answers
      (``<answers-tts>/input/*.jsonl``) with their counts -> ``<out-dir>/mined_entities.json``.
  default (vLLM): Latxa-70B lists Spanish/English entities per category, then writes one
      sentence per prompt: Basque sentences that use 1-2 entities ("eu"), and plain Spanish
      ("es") and English ("en") sentences. Writes ``<out-dir>/<lang>/input/shard00-of-01.jsonl``
      in the layout ``synthesize_answers.py`` reads, plus ``<out-dir>/sentences.jsonl``.

    python dataset_generation/codeswitch/generate_text.py --mine --out-dir <dir>
    python dataset_generation/codeswitch/generate_text.py --out-dir <dir> --n-eu 350 --n-es 100 --n-en 50 \
        --model <Latxa-70B> --tensor-parallel-size 2 --quantization fp8
"""

import argparse
import collections
import glob
import json
import random
import re
from pathlib import Path

FOREIGN = re.compile(r"[cqvwyáéíóúàèìòùüçñ]|th|sh|ph|oo", re.I)
# A capitalised name of up to four words, allowing "of the", "de la", "&" inside (New York, Harry Potter).
CAP = r"[A-ZÁÉÍÓÚÑ][\w'’-]*"
WORD = re.compile(rf"\b{CAP}(?:\s+(?:(?:of|the|de|del|la|los|las|y|and|&)\s+)*{CAP}){{0,3}}")
ROMAN = re.compile(r"[IVXLC]+")
# Longest first, so "Googlerekin" loses "rekin" rather than "n".
SUFFIXES = sorted("k ek ak a ra ri ren rekin rentzat tik n en ean ko eko etik era ari aren arekin ean ekin "
                  "ena eko-a -k -ek -en -ren -ko -a -ak -ri -rekin -n -era".split(), key=len, reverse=True)

# {where} is filled with each of COUNTRIES[lang]; categories without it are asked once.
CATEGORIES = {
    "es": [
        "{where} pertsona ospetsuak (izen-abizenak)",
        "{where} hiriak, herriak, eskualdeak eta leku ezagunak",
        "{where} enpresak eta markak",
        "{where} filmak, telesailak, liburuak eta abestiak (jatorrizko izenburuarekin)",
        "{where} janari eta edariak",
        "{where} kirol-taldeak, kirolariak eta txapelketak",
    ],
    "en": [
        "{where} pertsona ospetsuak (izen-abizenak)",
        "{where} hiriak, eskualdeak eta leku ezagunak",
        "{where} enpresak eta markak",
        "{where} filmak, telesailak, liburuak, abestiak eta musika-taldeak (jatorrizko izenburuarekin)",
        "{where} janari eta edariak",
        "{where} kirol-taldeak, kirolariak eta txapelketak",
        "teknologia-produktuak, aplikazioak, sare sozialak eta bideo-jokoak",
        "zientzia eta teknologiako ingelesezko terminoak (adibidez machine learning edo cloud computing)",
        "euskaraz ere erabiltzen diren ingelesezko hitzak (adibidez feedback, marketing edo streaming)",
    ],
}
COUNTRIES = {
    "es": ["Espainiako", "Mexikoko", "Argentinako", "Kolonbiako", "Txileko", "Peruko", "Kubako", "Venezuelako"],
    "en": ["AEBetako", "Erresuma Batuko", "Irlandako", "Kanadako", "Australiako"],
}
LIST_PROMPT = ("Idatzi {n} adibide kategoria honetakoak: {cat}. Bakoitza lerro batean, jatorrizko grafiarekin, "
               "zenbakirik, azalpenik eta zerrenda-markarik gabe.")
EU_SYSTEM = ("Euskarazko testu-sortzailea zara. Esaldiak ozen irakurriko dira, beraz idatzi hizketa-erregistroan, "
             "markdown-ik eta emojirik gabe, eta zenbakiak hitzez.")
EU_PROMPT = ("Idatzi esaldi bakar bat euskaraz, {lo}-{hi} hitzekoa, honako hauek naturalki erabiliz: {ents}. "
             "Idatzi izenak jatorrizko grafiarekin eta deklinatu euskaraz behar denean. Erantzun esaldiarekin bakarrik.")
ES_PROMPT = ("Escribe una sola frase natural en castellano, de {lo} a {hi} palabras, que mencione {ents}. "
             "Escribe los números con letras y sin números romanos. No añadas muletillas. Responde solo con la frase.")
EN_PROMPT = ("Write a single natural English sentence of {lo} to {hi} words that mentions {ents}. "
             "Write numbers as words, with no Roman numerals. Do not add filler words such as \"somehow\". "
             "Reply with the sentence only.")
ROMAN_WORD = re.compile(r"\b[IVXLC]{2,}\b|\b[IVX]\.")
TOPICS = ["eguneroko bizitza", "lana", "bidaiak", "kirola", "musika", "zinema", "teknologia", "janaria",
          "albisteak", "ikasketak", "lagunekin elkarrizketa", "erosketak", "historia", "zientzia"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--answers-tts", type=Path, default=Path("/scratch/andoni.sudupe/datasets/latxa70b_answers_short_tts"))
    p.add_argument("--mine", action="store_true")
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--n-eu", type=int, default=350)
    p.add_argument("--n-es", type=int, default=100)
    p.add_argument("--n-en", type=int, default=50)
    p.add_argument("--per-category", type=int, default=40)
    p.add_argument("--mined-share", type=float, default=0.25, help="share of Basque prompts that use mined words")
    p.add_argument("--model", default="/scratch/andoni.sudupe/models/Latxa-Llama-3.1-70B-Instruct")
    p.add_argument("--tensor-parallel-size", type=int, default=2)
    p.add_argument("--quantization", choices=("fp8",))
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--id-prefix", default="cs")
    p.add_argument("--num-shards", type=int, default=1, help="input shards per language (one TTS task each)")
    return p.parse_args()


def mine(args):
    counts, lower = collections.Counter(), collections.Counter()
    for path in sorted(glob.glob(str(args.answers_tts / "input" / "*.jsonl"))):
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                for turn in json.loads(line)["turns"]:
                    if turn["role"] != "assistant":
                        continue
                    text = turn["text"]
                    lower.update(w for w in re.findall(r"\b[a-zà-ÿ][\w'’-]*", text) if FOREIGN.search(w))
                    for m in WORD.finditer(text):
                        before = text[: m.start()].rstrip()
                        if before and before[-1] not in ".!?:\"«“" and FOREIGN.search(m[0]):
                            counts[m[0]] += 1  # capitalised mid-sentence
    # Base form: drop a Basque case ending when the shorter form is itself frequent (Googlek -> Google).
    base = collections.Counter()
    for word, n in counts.items():
        if any(c.isdigit() for c in word) or any(ROMAN.fullmatch(w) for w in word.split()):
            continue
        stem = word
        for suffix in SUFFIXES:
            if word.endswith(suffix) and counts.get(word[: -len(suffix)], 0) >= args.min_count:
                stem = word[: -len(suffix)]
                break
        base[stem] += n
    kept = {w: n for w, n in base.most_common()
            if n >= args.min_count and len(w) >= 3 and (" " in w or lower[w.lower()] < n)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mined_entities.json").write_text(json.dumps(kept, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(counts)} capitalised foreign-looking words, {len(kept)} base forms with count >= {args.min_count}")
    print(list(kept)[:60])


def clean_list(text):
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip(".,;\"'")
        if 1 < len(line) <= 40 and not any(c.isdigit() for c in line):
            out.append(line)
    return out


def clean_sentence(text):
    text = text.strip().strip('"“”«»').strip()
    if "\n" in text or any(c.isdigit() for c in text) or not (4 <= len(text.split()) <= 35):
        return None
    return text


def mentions(sentence, entity):
    # Basque inflects names (Google -> Googlek), so match the start of each word of the entity.
    s = sentence.lower()
    return all(re.search(r"(?<!\w)" + re.escape(w.lower()), s) for w in entity.split()[:2])


def generate(args):
    from vllm import LLM, SamplingParams

    rng = random.Random(args.seed)
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size, quantization=args.quantization,
              max_model_len=args.max_model_len, seed=args.seed)
    chat = lambda msgs, **kw: [o.outputs[0].text for o in llm.chat(msgs, SamplingParams(**kw), use_tqdm=False)]

    # 1. Entity lists per language and category.
    cats = [(lang, cat.format(where=where)) for lang, cs in CATEGORIES.items() for cat in cs
            for where in (COUNTRIES[lang] if "{where}" in cat else [""])]
    lists = chat([[{"role": "user", "content": LIST_PROMPT.format(n=args.per_category, cat=c)}] for _, c in cats],
                 temperature=0.7, top_p=0.95, max_tokens=1024)
    listed = {"es": [], "en": []}
    for (lang, cat), text in zip(cats, lists):
        listed[lang] += [(e, cat) for e in clean_list(text)]
    for lang in listed:
        listed[lang] = list(dict(listed[lang]).items())
    mined = json.loads((args.out_dir / "mined_entities.json").read_text(encoding="utf-8"))
    mined_words = list(mined)
    (args.out_dir / "entities.json").write_text(json.dumps(listed, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in listed.items()}, "listed;", len(mined_words), "mined")

    # 2. One sentence per prompt; a few spare prompts make up for rejected outputs.
    jobs = []
    for _ in range(int(args.n_eu * 1.3)):
        src = rng.random()
        if src < args.mined_share:   # mined from the answers, frequent and rare alike
            ents = rng.sample(mined_words, rng.choice((1, 2)))
        else:
            lang = "es" if rng.random() < 0.5 else "en"
            ents = [e for e, _ in rng.sample(listed[lang], rng.choice((1, 2)))]
        lo, hi = rng.choice(((6, 12), (10, 20), (15, 25)))
        prompt = EU_PROMPT.format(lo=lo, hi=hi, ents=", ".join(ents)) + f" Gaia: {rng.choice(TOPICS)}."
        jobs.append(("eu", ents, [{"role": "system", "content": EU_SYSTEM}, {"role": "user", "content": prompt}]))
    for lang, n, template in (("es", args.n_es, ES_PROMPT), ("en", args.n_en, EN_PROMPT)):
        for _ in range(int(n * 1.3)):
            ents = [e for e, _ in rng.sample(listed[lang], 1)]
            lo, hi = rng.choice(((6, 12), (10, 20)))
            jobs.append((lang, ents, [{"role": "user", "content": template.format(lo=lo, hi=hi, ents=ents[0])}]))
    texts = chat([m for *_, m in jobs], temperature=0.8, top_p=0.95, max_tokens=120)

    want = {"eu": args.n_eu, "es": args.n_es, "en": args.n_en}
    rows, rejected = {k: [] for k in want}, collections.Counter()
    for (lang, ents, _), text in zip(jobs, texts):
        s = clean_sentence(text)
        if s is None:
            rejected["format"] += 1
        elif lang != "eu" and ROMAN_WORD.search(s):  # only Basque Roman numerals are spelled out
            rejected["roman numeral"] += 1
        elif not all(mentions(s, e) for e in ents):
            rejected["entity missing"] += 1
        elif len(rows[lang]) < want[lang]:
            rows[lang].append({"lang": lang, "entities": ents, "text": s})
    print("kept", {k: len(v) for k, v in rows.items()}, "rejected", dict(rejected))
    with open(args.out_dir / "sentences.jsonl", "w", encoding="utf-8") as all_out:
        for lang, items in rows.items():
            n = args.num_shards
            (args.out_dir / lang / "input").mkdir(parents=True, exist_ok=True)
            outs = [open(args.out_dir / lang / "input" / f"shard{k:02d}-of-{n:02d}.jsonl", "w", encoding="utf-8")
                    for k in range(n)]
            for k, item in enumerate(items):
                item["id"] = f"{args.id_prefix}_{lang}_{k:06d}"
                all_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                outs[k % n].write(json.dumps({"split": "train", "id": item["id"], "turns": [
                    {"role": "user", "text": ""}, {"role": "assistant", "text": item["text"]}]},
                    ensure_ascii=False) + "\n")
            for out in outs:
                out.close()


if __name__ == "__main__":
    a = parse_args()
    mine(a) if a.mine else generate(a)
