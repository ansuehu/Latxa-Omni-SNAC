# Data guide

2026-12-10. Reference for every dataset Latxa-Omni-SNAC uses: what it is, which script builds it, with which command, what a row looks like, how big each split is, and which training stage reads it. Both stages are built on one set of answers: Latxa-Llama-3.1-70B-Instruct's spoken-register answers to the InstructS2S-200K questions, which were translated to Basque and spoken by OmniVoice in the predecessor repo `../Latxa-Omni`. Stage 1 (thinker) mixes those spoken chats with ASR, speech translation, read-aloud, typed and text-replay rows (`latxa_omni_multitask_v2_hf`), plus spoken follow-ups and emotion tasks in v3 (`latxa_omni_multitask_v3_hf`). Stage 2 (talker) uses the same answers spoken by OmniVoice, filtered by ASR and encoded as flat SNAC tokens, extended in six steps up to `latxa70b_answers_short_tts/dataset_snac_multispk` (602,016 train rows, 2,745.6 h, six voices). Every count below was checked on 2026-12-10 against the files on disk, the scripts and the SLURM logs. Anything that could not be checked is listed under [Open questions](#14-open-questions).

> **The Latxa-70B answers are frozen.** `$DS/latxa70b_answers/*.jsonl` and `$DS/latxa70b_answers_short_hf` are the targets of both stages. Never generate them again, never "improve" them and never replace them with another model's answers (self-distillation with the Qwen thinker was rejected on 2026-11-10). Rebuilds reuse them. Only `generate_latxa_answers.py --build`, which merges the existing JSONL files, is safe to rerun.

The design behind the data is in [`plans/MULTITASK.md`](../plans/MULTITASK.md), [`plans/PARALINGUISTICS.md`](../plans/PARALINGUISTICS.md) and [`plans/IDEAL_SETUP.md`](../plans/IDEAL_SETUP.md). The dated history of every build is in [`logs/MULTITASK_LOG.md`](../logs/MULTITASK_LOG.md). The Stage 2 dataset is also described in [Latxa-Omni SNAC dataset.pdf](https://drive.google.com/file/d/1yzeQTuBL-H0oOKNu_PBr4NJaM6GgHNCj/view) (2026-11-30); everything this guide takes from it was checked against the data.

## Contents

1. [Conventions and environments](#1-conventions-and-environments)
2. [Everything under `$DS`](#2-everything-under-ds)
3. [Upstream: the spoken InstructS2S questions](#3-upstream-the-spoken-instructs2s-questions)
4. [Answer generation with Latxa-70B (frozen)](#4-answer-generation-with-latxa-70b-frozen)
5. [Stage 1 multi-task data v2](#5-stage-1-multi-task-data-v2)
6. [Stage 1 multi-task data v3: follow-ups and paralinguistics](#6-stage-1-multi-task-data-v3-follow-ups-and-paralinguistics)
7. [Speech synthesis, text normalization and the ASR filter](#7-speech-synthesis-text-normalization-and-the-asr-filter)
8. [SNAC tokens](#8-snac-tokens)
9. [Stage 2 talker data: the six-step build](#9-stage-2-talker-data-the-six-step-build)
10. [The final Stage 2 dataset](#10-the-final-stage-2-dataset)
11. [Which run used which data](#11-which-run-used-which-data)
12. [How to rebuild everything, in order](#12-how-to-rebuild-everything-in-order)
13. [Known data issues](#13-known-data-issues)
14. [Open questions](#14-open-questions)

## 1. Conventions and environments

**Paths.** `$DS` = `/scratch/andoni.sudupe/datasets`, `$CK` = `/scratch/andoni.sudupe/checkpoints`. Every dataset is a Hugging Face `save_to_disk` folder, read with `datasets.load_from_disk`. Audio and SNAC tokens are separate files that the rows point to with absolute paths.

**The `data/` link.** Several scripts default to paths under `data/` in the repo root (`build_multitask.py`, `build_multitask_v3.py`, `add_tts_rows.py`, `synthesize_answers.py`'s `--refs-tsv`, `followups/export_sources.py`, `paralinguistics/prepare_clips.py`). The v3 build (job 57615) and `add_tts_rows.py` (job 57367) ran with those defaults, so `data` was a link to `$DS` at the time. It no longer exists (`/data` is in `.gitignore`). Either recreate it with `ln -s /scratch/andoni.sudupe/datasets data` in the repo root, or pass every path explicitly.

**Conda environments** (in `~/.conda/envs`, chosen with `CONDA_ENVS`):

| Env | Used for |
| --- | --- |
| `latxa-txat` | vLLM 0.11 (CUDA 12.8 build): every Latxa-70B job (answers, translation, instructions, follow-ups, emotion replies, code-switching text) and the CPU steps `--prepare`/`--build` of `synthesize_answers.py` |
| `omnivoice` | OmniVoice TTS (`synthesize_answers.py`, `synthesize_followups.py`, upstream `synthesize_omnivoice.py`) |
| `nemo` | Basque ASR filter (`../Latxa-Omni/dataset_generation/omnivoice/asr_wer.py`) |
| `omni-snac` | SNAC encoding (`dump_snac_tokens.py`, `encode_patch.py`, `encode_list.py`, `build_stage2.py`), `build_multitask.py`, `add_tts_rows.py`, Whisper ASR for es/en (`codeswitch/asr_whisper.py`) |
| `omni-qwen` | `build_multitask_v3.py` (job 57615) |

On hyperion the same envs live in `/scratch/asudupe/conda-env` and the work dir is `/scratch/asudupe/latxa-omni-snac`.

**Latxa-70B.** `/scratch/andoni.sudupe/models/Latxa-Llama-3.1-70B-Instruct` locally; `HiTZ/Latxa-Llama-3.1-70B-Instruct` from the HF cache on hyperion. Locally it runs in fp8 with tensor parallel 2 (`--quantization fp8`, `--gres=gpu:2 --mem=192G`); on hyperion's A100s in bf16 with TP 2.

**Seeds.** Almost everything uses seed 3407. Upstream synthesis and `build_multiturn_augment.py` use 2025. `generate_emotion_replies.py` samples with seed 0 and `codeswitch/generate_text.py` with seed 0.

## 2. Everything under `$DS`

Row counts from `load_from_disk` on 2026-12-10.

| Folder | What it is | Built by | Used by |
| --- | --- | --- | --- |
| `InstructS2S-200K/` | English source, Basque translations, voice references and all spoken user audio (§3) | `../Latxa-Omni/dataset_generation/` | Both stages (user audio) |
| `latxa_omni_stage1_omnivoice_cv_mt_hf` | Spoken InstructS2S conversations with the translated answers. train 219,945, dev 1,000, test 2,722, test_mt 600 | `../Latxa-Omni/.../build_multiturn_augment.py build` | Input of the answer generation |
| `latxa70b_answers/` | Raw Latxa-70B answer shards (first try, retry, shortened). **Frozen** | `generate_latxa_answers.py` | `--build` |
| `latxa70b_answers_hf` | Long answers, no shortening (older). train 180,854, dev 827, test 2,256, test_mt 507 | probably `generate_latxa_answers.py --build` before `--shorten` (§14) | Older runs only (open question, §14) |
| `latxa70b_answers_short_hf` | **The answers.** Shortened to spoken length. train 219,862, dev 998, test 2,720, test_mt 598 (224,178 conversations). **Frozen** | `generate_latxa_answers.py --build` (job 57288) | Stage 1 chat rows; input of the Stage 2 chain |
| `latxa70b_answers_short_tts/` | OmniVoice audio of the short answers (Maider), ASR results, and the Stage 2 datasets (§9) | `run_answers_pipeline.sh` and later steps | Stage 2 |
| `latxa70b_answers_roman/` | Re-synthesis of 2,985 answers with Roman numerals (§9.4) | `roman_fix/` | Step 4 |
| `latxa_omni_multitask/audio/asr/{train,dev,test}` | FLAC copies of the sampled composite ASR clips | `build_multitask.py` | Stage 1 asr, st_en, st_es rows |
| `latxa_omni_multitask_v2_hf` | Stage 1 multi-task v2. train 449,862 | `build_multitask.py` (job 57388) | Stage 1 runs 57389, 57411, 57497 |
| `latxa_omni_multitask_v3_hf` | v2 + follow-ups + paralinguistics. train 497,283 | `build_multitask_v3.py` (job 57615) | Stage 1 run 57592 |
| `st_en_latxa/` | Basque sources and Latxa-70B en/es translations, EusParallel and FLORES-200 sources, the unreviewed instruction expansion | `prepare_st_en_sources.py`, `translate_eu_en.py`, `expand_instructions.py` | v2 build |
| `magpie_eu/magpie_eu.jsonl` | HiTZ's Basque Magpie, 931,703 single-turn rows | downloaded (source: open question) | v2 `text_replay` |
| `followups_v3/` | Follow-up seeds, Latxa-70B follow-ups and their audio | `followups/` | v3 |
| `paralinguistic_v3/` | 26,382 emotional English clips with pitch/rate/volume features and Latxa-70B replies | `paralinguistics/` | v3 |
| `crema_d_mteb/`, `birgermoell_ravdess/`, `AbstractTTS_ESD_english/` | Raw emotion corpora (CREMA-D, RAVDESS, ESD English) | downloaded | `prepare_clips.py` |
| `codeswitch_30k/` | 30,000 code-switching sentences, audio, SNAC, `dataset_snac` (train 27,759, dev_cs 300) | `codeswitch/` | Step 5 |
| `codeswitch_pilot/` | 500-sentence pilot (`dataset_snac`: train 417, dev_cs 20) | `codeswitch/run_pilot.sh` | Not used in training |
| `speakers/` | Studio recording list, Antton's answers, SNAC tokens for the five extra voices, `smoke_dataset` (train 64, dev 8) | `speakers/` | Step 6 |
| `composite_eu*_whisper*_compact`, `Dialektoak_*`, `EusPodcast_*`, `faktoria_*` | Precomputed Whisper features (`input_features`, `labels`) | not in this repo | Not read by this repo (Whisper encoder fine-tuning, open question) |
| `composite_eues/` | Raw Parliament eu/es data. No aligned translations (MULTITASK_LOG, 2026-11-02) | not in this repo | Not used |
| `upload.py` | Uploads `VoiceAssistant-400K_eu` to the Hub; unrelated to this repo | | |

The ASR source of Stage 1 is not under `$DS`: it is `HiTZ/composite_corpus_eu_v2.1` in the HF cache (`~/.cache/huggingface/hub/datasets--HiTZ--composite_corpus_eu_v2.1/snapshots/*/data`, 87 GB of parquet, 387,426 train rows).

Gone from disk, but named in logs and older docs: `latxa_omni_multitask_hf` (v1, 309,862 train), `latxa_omni_multitask_tts_hf`, `latxa_omni_multitask_tts_text_hf` (369,862 train), `latxa_omni_stage1_omnivoice_cv_hf` (the source of the user voice labels for `followups/export_sources.py` and the default source of `build_multiturn_augment.py`), and `latxa70b_answers_tts` (the audio of the long answers, which `run_answers_pipeline.sh` was told to reuse).

## 3. Upstream: the spoken InstructS2S questions

All user audio of the chat data was made in `../Latxa-Omni` before this repo existed. This section is a map; the Latxa-Omni scripts hold the details.

| Step | Script (in `../Latxa-Omni/dataset_generation/`) | Output under `$DS/InstructS2S-200K/` |
| --- | --- | --- |
| 1. Stream the source JSON to JSONL, drop English-only tasks | `translate_latxa/prepare_instructs2s.py` | `instruct_en_200k.jsonl` (199,455 conversations, from `instruct_en_200k_data_cosy2.json`) |
| 2. Translate to Basque with Latxa-70B | `translate_latxa/` (exact command: open question) | `instruct_en_200k_eu.shard00-07.jsonl` (199,443 conversations) |
| 3. Revise question openings ("beno", "ba", "badakizu") | `InferenceMultispeaker/revise_question_openings.py`, `clean_question_openings.py` | `InferenceMultispeaker/question_revision_full/tts_text_final/` (the synthesis input) |
| 4. Pick voice references | `omnivoice/synthesize_omnivoice.py --prepare-refs`, `omnivoice/prepare_cv_refs.py` | `refs_eu/refs.tsv` (13 studio voices), `refs_eu_cv/refs.tsv` (1,422 Common Voice voices) |
| 5. Synthesize | `omnivoice/synthesize_omnivoice.py` + `.slurm` | `synthesized_omnivoice_eu/{wav,metadata,failures}` |
| 6. ASR check | `omnivoice/asr_wer.py` | `synthesized_omnivoice_eu/asr_wer/` |
| 7. Filter | `omnivoice/filter_dataset.py` | `synthesized_omnivoice_eu/filtered/` (188,667 of 199,439 conversations kept) |
| 8. HF dataset | `omnivoice/build_stage1_dataset.py` (2% test by hash of the id) | `latxa_omni_stage1_omnivoice_cv_hf` (deleted) |
| 9. Multi-turn augmentation | `omnivoice/build_multiturn_augment.py plan / synth / build` | `multiturn_augment/` (plan.jsonl has 35,600 lines), `$DS/latxa_omni_stage1_omnivoice_cv_mt_hf` |

Settings of `synthesize_omnivoice.py` (defaults, also in the `.slurm`):

- One user voice per conversation, from a seeded hash of the id (seed 2025). `--group-weights eu=0.2,cv=0.8`: 20% of conversations use one of the 13 studio voices (aintzane, kiko, jaione, kepa, klara, pello, xabier, inaki, miren, nerea, jon, maider, antton), 80% one of the Common Voice voices (`speaker = cv_NNNN`). `--exclude-speakers en_4014`.
- Assistant turns in `--answer-speaker aintzane`. That label is why older rows say "aintzane" for audio that is the Maider voice in the short-answer data (§9.6 relabels it).
- `k2-fsa/OmniVoice`, 32 steps, guidance 2.0, reference RMS 0.1, batch 16, output resampled to 16 kHz FLAC (`--sample-rate 16000`). Numbers are spelled out first with `basque_numbers.py` (§7.2).
- Array `0-7%4`, one shard per task, input `instruct_en_200k_eu.shardNN.jsonl` from `INPUT_DIR`.

`filter_dataset.py` drops a whole conversation when any turn matches, in this order: ASR CER above 0.2 (`cer`, 2,400), code (`code`, 1,036), an English phrase with 2+ English function words (`english`, 1,720), or WER above 0.3 with the errors on mid-sentence capitalised words (`name`, 5,616). Counts are from `filtered/dropped.tsv`.

`build_multiturn_augment.py` adds two kinds of conversation, with only the new questions synthesized in the conversation's voice:

- **switch:** 2–3 unrelated conversations of the same user voice joined (`--num-switch 20000`, test `--eval-switch 300`).
- **recall:** a conversation followed by "Zein izan da nire lehen galdera?" or "Zein izan da nire aurreko galdera?" and similar, answered by quoting the earlier turn (`--num-recall 15000`, test `--eval-recall 300`).

Ids start with `mt_switch_*` or `mt_recall_*`, and the held-out ones form `test_mt`. In this repo those rows have `source = chat_mt`.

The `RECALL` templates have not been reviewed by a native speaker yet.

Earlier figures, kept from the 2026-11-02 session notes (from before the short-answer rebuild; the inputs behind them have since been deleted):

- The filtered user audio: 188,667 conversations, ASR WER 3.73% / CER 0.75%, 751 h of user speech, with OmniVoice 0.2.1. `latxa_omni_stage1_omnivoice_cv_hf` had 184,945 train conversations and `cv_mt_hf` 219,945.
- The first, unshortened Latxa-70B answer build kept 180,854 of 219,945 conversations, with a mean answer of 53 words; 8.5% were cut off at 320 tokens. Its Maider TTS scored 3.49% WER, and dropping 6,259 turns above 30% WER left 395,521 SNAC train turns.

## 4. Answer generation with Latxa-70B (frozen)

`dataset_generation/generate_latxa_answers.py` (+ `.slurm`) replaced the translated InstructS2S answers with Latxa-Llama-3.1-70B-Instruct's own answers in a spoken register. Each answer sees Latxa's own earlier answers as history. Conversations are answered round by round (every first turn, then every second turn) so vLLM can batch them.

**Input:** `$DS/latxa_omni_stage1_omnivoice_cv_mt_hf` (rows `id, turns[{role, text, audio, speaker}]`). **Output dir:** `$DS/latxa70b_answers`.

### Modes

| Mode | What it does | Writes |
| --- | --- | --- |
| generate (default) | Answers every user turn with `SYSTEM_PROMPT` | `answers.shardKK-of-NN.jsonl` |
| `--retry` | Re-answers the first turn that ended with `length` or came back empty, with `SYSTEM_PROMPT_SHORT`; the earlier answers stay as history; the rest of that conversation is answered with the same prompt | `answers.retry.shard*.jsonl` |
| `--shorten` | Rewrites every answer that is cut off (`length`), has Markdown, or has more than `--short-words` (60) words, with `SHORTEN_PROMPT` | `answers.short.shard*.jsonl` |
| `--build` | Merges the shards (short replaces retry, which replaces the first try) into a DatasetDict | `--output-dataset` |

Each JSONL line is `{"split", "id", "answers": [...], "finish": [...]}`, one entry per answered assistant turn. The files are resumable: rows already present are skipped.

### Prompts

- `SYSTEM_PROMPT`: "Ahots-laguntzaile adeitsu eta zehatza zara, eta zure erantzunak ozen irakurriko dira. Erantzun beti euskaraz, hizketa-erregistroan: esaldi oso eta naturalak, gehienez bost esaldi, zuzenean galderari erantzunez. Ez erabili markdown-ik, zerrendarik, izenbururik, taularik, kode-blokerik, URLrik edo emojirik. Galdera ulertzen ez baduzu, eskatu argibideak labur."
- `SYSTEM_PROMPT_SHORT`: the same with "gehienez bost esaldi" replaced by "bi edo hiru esaldi labur".
- `SHORTEN_PROMPT` (a user message, no system prompt): "Hau ahots-laguntzaile baten erantzuna da, baina luzeegia da ozen irakurtzeko, eta erdian moztuta egon daiteke. Berridatzi euskaraz, gehienez hiru esaldi eta {words} hitz erabiliz: erantzun zuzenean galderari eta gorde ideia nagusiak. Ez gehitu informazio berririk eta ez erabili markdown-ik, zerrendarik edo izenbururik. Idatzi erantzun berria bakarrik.\n\nGaldera: {question}\n\nErantzuna: {answer}"
- Markdown is the regex `MARKDOWN`: a line starting with `-`, `*`, `•`, `#`, `>`, `|` or `1.`/`1)`, or anywhere ```` ``` ````, `**` or `http(s)://`.

### Settings

| Setting | Value |
| --- | --- |
| Sampling | temperature 0.7, top-p 0.9, seed 3407, `--max-tokens 320` (a longer answer counts as failed) |
| vLLM | bf16 weights, `--quantization fp8`, TP 2 (2 H100s), `--max-model-len 8192`, `--gpu-memory-utilization 0.85` (0.92 OOMed), prefix caching, `--chunk-size 4096` conversations per call |
| Sharding | 2 shards (`--array=0-1` in the `.slurm`) |
| Shorten | `--short-words 60` (about 20 s of speech); same sampling settings |
| Build | `--max-words 90` (about 35 s): rejects an answer that did not stop, has Markdown, or has more than 90 words. A conversation is cut before its first rejected answer and dropped if no exchange is left |

In each assistant turn of the built dataset, `text` is Latxa's answer, `text_orig` the translated InstructS2S answer it replaced, and `audio` is emptied.

### What was run

| Job | Command |
| --- | --- |
| 56977 / 56981 | `sbatch --gres=gpu:2 --mem=192G dataset_generation/generate_latxa_answers.slurm --quantization fp8` (56981 reran shard 0: `--array=0 ... --num-shards 2 --shard-index 0`) |
| 56982 | `sbatch --gres=gpu:2 --mem=192G --dependency=afterok:56981:56977_1 --job-name=latxa70b-retry ... generate_latxa_answers.slurm --quantization fp8 --retry` |
| 57285 | Shorten test on the dev split, shard 0 (examples in [`archive/shorten_examples.md`](../archive/shorten_examples.md)) |
| 57287 | `sbatch --job-name=latxa70b-shorten --gres=gpu:2 --mem=192G --time=12:00:00 dataset_generation/generate_latxa_answers.slurm --shorten --quantization fp8` |
| 57288 | `generate_latxa_answers.py --build --dataset $DS/latxa_omni_stage1_omnivoice_cv_mt_hf --out-dir $DS/latxa70b_answers --output-dataset $DS/latxa70b_answers_short_hf` (latxa-txat, CPU) |

Result (log `.slurm/build-short-answers-57288.log`): 224,267 conversations answered, 39,144 retried (17%), 114,794 shortened (51%).

| Split | Kept whole | Cut | Dropped | Total kept |
| --- | --- | --- | --- | --- |
| train | 206,411 | 13,451 | 83 | 219,862 |
| dev | 932 | 66 | 2 | 998 |
| test | 2,587 | 133 | 2 | 2,720 |
| test_mt | 548 | 50 | 2 | 598 |

224,178 conversations in all. On the shorten test (57285, 363 rewritten turns): every rewrite stopped normally, the median length fell from 79 to 38 words, the longest had 70, all 46 answers cut at `max_tokens` became complete, and 2 rewrites repeat a sentence. Over train, the median of the rewritten answers fell from 72 to 38 words. The answers average about 37 words and 19 s of speech.

The earlier long-answer dataset `latxa70b_answers_hf` is probably a `--build` of the same out dir before the shorten files existed (not verified; see §14).

## 5. Stage 1 multi-task data v2

`$DS/latxa_omni_multitask_v2_hf`, built by `dataset_generation/build_multitask.py` (job 57388, 2026-11-03). It was the data plan for Stage 1 run 57389 and has been the default of `run_stage1_lora.slurm` since.

### Row format

```
id: str, task: str, source: str,
turns: [{role: "user"|"assistant", audio: str, instruction: str, text: str}]
```

`stage1.py`'s `user_prompt(turn)` turns a user turn into the prompt:

- audio and an instruction: `"<instruction>\n<speech>"`;
- audio and an empty instruction: `"<speech>"` (bare speech);
- audio and no `instruction` key (old datasets): the old `USER_PROMPT` ("&lt;speech&gt;\nPlease directly answer the questions in the user's speech.");
- no audio (a typed turn): `"<instruction>\n<text>"`, or just the text.

Rows without any audio get one silent placeholder clip, so every batch has the same graph under ZeRO-2. Loss is on the assistant turns.

### Tasks (train 449,862)

| Task | Input → target | Source | `source` values | Train rows | Audio (h, est.) |
| --- | --- | --- | --- | --- | --- |
| `chat` | spoken question(s) → Basque answer; multi-turn, about 2.1 spoken turns per row | InstructS2S questions (TTS) + short Latxa-70B answers | `chat` 184,870, `chat_mt` 34,992 | 219,862 | ~920 |
| `asr` | real Basque speech → transcript | composite corpus: Common Voice, Parliament, OpenSLR | `cv` 30,714, `parl` 28,788, `oslr` 498 | 60,000 | ~106 |
| `st_en` | real Basque speech → English (Latxa-70B translation of the transcript) | the same composite clips | `cv` 20,532, `parl` 19,122, `oslr` 346 | 40,000 | ~71 (reused clips) |
| `st_en` (old) | TTS question → its English original | InstructS2S (kept for conversational questions) | `instructs2s` | 5,000 | ~10 (reused clips) |
| `st_es` | real Basque speech → Spanish (Latxa-70B) | composite clips | `cv` 10,244, `parl` 9,602, `oslr` 154 | 20,000 | ~35 (reused clips) |
| `chat_text` | typed question(s) → Basque answer, no instruction | same conversations as chat | `chat` 16,727, `chat_mt` 3,273 | 20,000 | 0 |
| `st_en_text` | typed Basque → English (Latxa-70B) | EusParallel (native Basque news and web text) | `eusparallel` | 30,000 | 0 |
| `st_es_text` | typed Basque → Spanish (Latxa-70B) | EusParallel | `eusparallel` | 15,000 | 0 |
| `tts` | typed "read this aloud" + text → the same text (the talker speaks it in Stage 2) | short Latxa answers (`dataset_snac` rows) | `latxa70b_answers` | 20,000 | 0 |
| `text_replay` | typed general instruction → answer | Basque Magpie (HiTZ) | `magpie` | 20,000 | 0 |
| **Total** | | | | **449,862** | **~1,030 h unique audio** |

Audio hours are estimates from a 1,500-row sample per task (from the 2026-11-03 plan). No new audio was needed for v2: every translation row reuses an ASR or chat clip already on disk.

Compared with v1 (run 57347: 309,862 rows, chat 219,862, asr 60,000, InstructS2S st_en 30,000):

- Chat falls from 71% to 49% of the rows. Text-only rows go from 0 to 105,000 (23%).
- Spoken translation uses real speech instead of TTS'd chat questions.
- At about 64 rows per step, one epoch is about 7,000 steps instead of about 4,800. The plan estimated 12–15 h instead of 10 h if early stopping hit at a similar point, possibly less since text-only rows are cheaper. (In fact 57389 ran 7,029 steps per epoch.)

### Dev split (3,398 rows: eval loss and per-task metrics)

| Task | Rows | Metric | References |
| --- | --- | --- | --- |
| chat | 998 | loss only | Latxa answers |
| asr | 300 (cv 107, parl 94, oslr 99) | WER | human transcripts |
| st_en / st_es | 300 / 300 | BLEU, chrF | Latxa-70B |
| st_en_text / st_es_text | 300 / 300 | BLEU, chrF | FLORES-200 dev (human) |
| chat_text, tts, text_replay | 300 each | loss (tts also WER) | — |

The dev split is shuffled with its own `random.Random(seed)`, so `stage1.py --dev_size` (default 1000) trims it evenly across tasks.

### Test splits (scored after training)

| Split | Rows | References |
| --- | --- | --- |
| `test`, `test_mt` (chat; multi-turn switch/recall) | 2,720 / 598 | Latxa answers |
| `test_asr` | 3,047 (1,000 cv + all 1,521 parl + 526 oslr) | human transcripts |
| `test_st_en`, `test_st_es` (real speech) | 3,046 / 3,047 | Latxa-70B |
| `test_st_en_text`, `test_st_es_text` | 1,012 each | FLORES-200 devtest (human), comparable to published MT results |
| `test_tts` | 300 | — (no meaningful text metric) |
| `test_st_en_instructs2s`, `test_st_en_text_instructs2s` | 2,720 each | the old InstructS2S pairs, to compare with 57347 |

### How `build_multitask.py` draws each task

Each task family has its own random generator, so adding a family leaves every other row unchanged (only the train/dev order changes):

| Generator | Draws |
| --- | --- |
| `Random(seed)` | chat (all of train/dev/test/test_mt), asr, InstructS2S st_en |
| `Random(seed+1)` | tts (shared with `add_tts_rows.py`) |
| `Random(seed+2)` | chat_text, InstructS2S st_en_text |
| `Random(seed+3)`, `Random(seed+4)` | Latxa-70B en, es translation rows |
| `Random(seed+5)` | Magpie |
| `Random(seed+6)` | redraw of train/dev instructions from `--instructions-expanded` |

Details per task:

- **chat:** every conversation of `--chat-dataset`. With probability `--chat-instruction-prob` (0.5) the first user turn gets a chat instruction; otherwise, and on every later turn, the instruction is `""`. Ids starting with `mt_` get `source = chat_mt`.
- **asr:** `--asr-train` rows sampled uniformly over all rows of the `train-*` parquet files; dev from `dev_*` (`--dev-per-task`), test from `test_cv` (`--test-cv` 1000) plus every `test_parl` and `test_oslr` row. Only the parquet row groups that hold the sampled rows are read. Clips over 30 s and empty transcripts are skipped (none were). Audio is written to `--audio-dir/asr/<split>/<name>.flac`, resumable. Source from the file name: `common_voice_eu_*` = cv, `NN-NNN_YYYYMMDD_*` = parl, otherwise oslr. Transcripts are cased and punctuated.
- **st_en (InstructS2S):** one random user turn per conversation, paired with its English original from `--english-jsonl` (the turn number comes from the audio name `-<k>-user.flac`; `mt_*` rows have no English and are skipped). With `--st-en-translations`, `--st-en-instructs2s-train` (5,000) of them are kept and the InstructS2S test sets are renamed `*_instructs2s`.
- **st_en/st_es (Latxa):** with `--st-en-translations $DS/st_en_latxa`, `--latxa-st-en-train` (40,000) and `--st-es-train` (20,000) real-speech rows; dev and test use every translated dev/test clip.
- **st_en_text/st_es_text:** `--latxa-text-st-en-train` (30,000) and `--text-st-es-train` (15,000) EusParallel rows; dev = 300 FLORES dev sentences, test = all 1,012 FLORES devtest sentences, with the **human** reference as target.
- **tts:** `sample_tts` draws `--tts-train` (20,000) train, 300 dev and 300 test rows from `--tts-dataset` (`latxa70b_answers_short_tts/dataset_snac`): the last spoken answer of a `dump_snac_tokens.py` row, as both the typed text and the target.
- **chat_text:** `--text-chat-train` (20,000) conversations with every user turn written (rows with an empty user text are skipped).
- **text_replay:** `--magpie-train` (20,000) rows; user at most 150 words, answer at most 400.

All flags and their defaults:

| Flag | Default | v2 value |
| --- | --- | --- |
| `--chat-dataset` | `data/latxa70b_answers_short_hf` (`.slurm`: `$CHAT_DATASET` or `$DS/latxa70b_answers_short_hf`) | default |
| `--tts-dataset` | `data/latxa70b_answers_short_tts/dataset_snac` | default |
| `--english-jsonl` | `data/InstructS2S-200K/instruct_en_200k.jsonl` | default |
| `--composite-dir` | the HF cache snapshot | default |
| `--instructions` | `multitask_instructions.json` (seeds) | default |
| `--audio-dir`, `--output-dataset` | required | `$DS/latxa_omni_multitask/audio`, `$DS/latxa_omni_multitask_v2_hf` |
| `--chat-train` | all | all |
| `--chat-instruction-prob` | 0.5 | 0.5 |
| `--asr-train` | 60000 | 60000 |
| `--st-en-train` | 30000 | 30000 (the InstructS2S draw, before 5,000 are kept) |
| `--tts-train` | 20000 | 20000 |
| `--text-chat-train`, `--text-st-en-train` | 20000, 20000 | 20000, 20000 (InstructS2S st_en_text is then replaced) |
| `--st-en-translations` | none | `$DS/st_en_latxa` |
| `--latxa-st-en-train`, `--latxa-text-st-en-train` | 40000, 30000 | 40000, 30000 |
| `--st-en-instructs2s-train` | 5000 | 5000 |
| `--st-es-train`, `--text-st-es-train` | 0, 0 | 20000, 15000 |
| `--instructions-expanded` | none | `dataset_generation/multitask_instructions_expanded.json` |
| `--magpie-jsonl`, `--magpie-train` | `data/magpie_eu/magpie_eu.jsonl`, 0 | default, 20000 |
| `--dev-per-task` | 300 | 300 |
| `--test-cv` | 1000 | 1000 |
| `--seed` | 3407 | 3407 |

The exact v2 command (job 57388, `.slurm/build-multitask-57388.log`):

```bash
sbatch --job-name=build-multitask-final dataset_generation/build_multitask.slurm \
  --audio-dir $DS/latxa_omni_multitask/audio --output-dataset $DS/latxa_omni_multitask_v2_hf \
  --st-en-translations $DS/st_en_latxa --st-es-train 20000 --text-st-es-train 15000 \
  --magpie-train 20000 --instructions-expanded dataset_generation/multitask_instructions_expanded.json
```

`build_multitask.slurm` is a CPU job (8 CPUs, 64 GB, 6 h, `omni-snac`, `HF_HUB_OFFLINE=1`). Note that it appends `_hf` to `OUT` itself, so passing `--output-dataset` explicitly, as above, wins because it comes later on the command line. The job took about 2 minutes once the ASR audio existed (the first build, 57296, took 32 minutes).

Checks made on v2 (MULTITASK_LOG): the kept rows are identical to the previous build apart from instruction text; the old test splits are byte-identical; no removed instruction appears; train ids are unique.

### Build history

| Job | Output | train / dev | Change |
| --- | --- | --- | --- |
| 57296 | `latxa_omni_multitask_hf` (v1) | 309,862 / 1,598 | chat + asr + InstructS2S st_en. Used by 57347 |
| 57366 | `latxa_omni_multitask_tts_hf` | +20,000 / +300 | tts rows, `test_tts` |
| 57382 | `latxa_omni_multitask_tts_text_hf` | 369,862 / 2,498 | chat_text, InstructS2S st_en_text, `test_st_en_text` |
| 57386, 57387 | `claude_scratch/multitask_trial_hf` | 414,862 / 2,798 | trials; 57386 changed test instructions by reusing `--st-en-train` for Latxa rows, hence the separate `--latxa-*` flags |
| 57388 | `latxa_omni_multitask_v2_hf` | 449,862 / 3,398 | final v2 |

Only v2 and v3 are still on disk.

### Instructions

| File | Content |
| --- | --- |
| `dataset_generation/multitask_instructions.json` | Hand-written seeds: chat 8, asr 10, st_en 8, tts 8, st_en_text 8, st_es 8, st_es_text 8, plus a `_note`. Used for every test split, for `add_tts_rows.py`, `codeswitch/build_stage2.py` and `speakers/build_rows.py` |
| `$DS/st_en_latxa/instructions_expanded.json` | Raw output of `expand_instructions.py` (hyperion job 7874925): 40 per task, 150 for asr, 390 in total, seeds first |
| `dataset_generation/multitask_instructions_expanded.json` | The reviewed file: the 12 instructions flagged in [`archive/INSTRUCTIONS_REVIEW.md`](../archive/INSTRUCTIONS_REVIEW.md) removed on the user's request (2026-11-03), 378 left (chat 40, asr 146, st_en 39, tts 39, st_en_text 38, st_es 37, st_es_text 39) |

`expand_instructions.py` shows Latxa-70B each task's seeds and a description, and asks for 30 new instructions (varied register, never hika, one per line, numbered). Settings: `n=12` samples per task, temperature 0.9, top-p 0.95, `max_tokens` 1500, seed 3407, bf16, TP 2, `max_model_len` 4096. Lines of 2–20 words are kept, deduplicated case-insensitively against the seeds and each other, shuffled with seed 3407, and cut to `--per-task` 40 (`--asr-count` 150), seeds included. About 2,000 candidates were generated. Command: `sbatch dataset_generation/expand_instructions.slurm` (writes `${WORK_DIR:-/scratch/$USER}/st_en_latxa/instructions_expanded.json`; it ran on hyperion).

In v2 only the non-empty train/dev instructions are redrawn from the expanded file. Rows and every test split keep the seed instructions, so test results stay comparable with 57347. The Basque of the expanded instructions still has had no native speaker's review.

### Translation data (`$DS/st_en_latxa`)

`prepare_st_en_sources.py` writes `sources.jsonl` (105,356 lines; `{"id", "source", "split", "eu", "audio"}`, plus `en_ref`/`es_ref` for FLORES):

- `asr`: the transcripts of every composite ASR clip of the multi-task set (60,000 train, 300 dev, 3,047 test), so st_en/st_es get real speech;
- `eusparallel`: 40,000 sentences from HiTZ/EusParallel's Basque documents (`src/eusparallel-{0,1,2}.parquet`), at most `--per-doc` 2 per document, 6–35 words, starting with a capital and ending in `.!?`, no URLs, at most 10% digits;
- `flores`: FLORES-200 dev (997) and devtest (1,012), from the public tarball (`src/flores200.tar.gz`; FLORES+ on HF is gated).

The command in its docstring used `--multitask-dataset $DS/latxa_omni_multitask_tts_text_hf` (now deleted). Its asr rows are identical in v2.

`translate_eu_en.py` translates with Latxa-70B, greedy (temperature 0), `max_tokens` 256, `max_model_len` 2048, bf16, TP 2, chunks of 4,000. The system prompt asks for a professional Basque-to-{English,Spanish} translation, fragments translated as fragments, translation only; two fixed examples (a written sentence and a spoken fragment) precede the text. `--target es` writes `es.*.jsonl`. It ran on hyperion as two 4-shard arrays: English 7874688 (26,339 texts per shard, about 22 texts/s), Spanish 7874926. `pilot.0.jsonl` is the 1,000-text pilot (7874657).

`load_translations` (in `build_multitask.py`) drops a translation that did not `stop`, is empty, spans lines, or whose length ratio to the Basque is outside 0.4–2.5: 22 English and 17 Spanish dropped. All 105,356 finished with `stop` in both languages.

Latxa-70B on FLORES-200 against the human references, the ceiling of what the translation tasks can learn:

| Direction | dev BLEU / chrF | devtest BLEU / chrF |
| --- | --- | --- |
| eu→en | 34.8 / 62.2 | 34.7 / 61.9 |
| eu→es | 20.8 / 49.1 | 21.5 / 50.2 |

eu→es is lower, as usual on FLORES: both references are translations of the same English.

## 6. Stage 1 multi-task data v3: follow-ups and paralinguistics

`$DS/latxa_omni_multitask_v3_hf` = v2 + 47,421 train rows + two test splits. Built by `dataset_generation/build_multitask_v3.py` (job 57615, 2026-11-07, `omni-qwen`), launched by `claude_scratch/build_v3_pipeline.sh`, which waited for the hyperion jobs, copied their output back and moved the result into place so the waiting training 57592 could start.

| Split | Rows | Added |
| --- | --- | --- |
| train | 497,283 | 47,421: 24,835 follow-up conversations, 20,586 paralinguistic rows, 2,000 neutral rows (shuffled with seed 3407) |
| dev | 3,398 | unchanged from v2 |
| `test_followup` | 496 | follow-up conversations, all spoken |
| `test_para` | 4,981 | emotion rows of held-out speakers (crema_d 1,407, esd_en 3,454, ravdess 120) |
| other test splits | as v2 | unchanged |

Flags: `--v2` (`data/latxa_omni_multitask_v2_hf`), `--followups` (`data/followups_v3`), `--paralinguistic` (`data/paralinguistic_v3`), `--neutral 2000`, `--seed 3407`, `--output` (required). All task and format assignments use a SHA-1 hash of the row id, so they are stable between runs. The Basque templates and instructions are hand-written and still need a native speaker's review.

### Follow-ups (`dataset_generation/followups/`, `$DS/followups_v3`)

Why: Stage 1 follow-up turns were self-contained InstructS2S questions or recall questions, so the model never learned spoken follow-ups that need the context ("Eta zenbat neurtzen du?"), and repeated its previous answer in the demo.

1. **`export_sources.py`** picks first exchanges of spoken chat rows (task `chat`, not `chat_mt`) of v2: `--train 25000` from train and `--test 500` from test (seed 3407), with a 20–1,200-character answer and a known user voice (from `latxa_omni_stage1_omnivoice_cv_hf`). Writes `sources.{train,test}.jsonl` (`id = followup_<split>_<conv id>`, `question, answer, audio, instruction, speaker`) and `refs/` with each used voice's reference clip and `refs.tsv` (1,435 voices).
2. **`generate_followups.py`** (Latxa-70B, hyperion jobs 7916040 train in 2 shards and 7916041 test): two follow-up exchanges per seed, each of a kind drawn per seed id from `why, detail, example, other_entity, clarify, simpler, confirm, opinion` (seeded `Random("3407:<id>")`). The system prompt requires follow-ups that do not make sense alone (pronouns, ellipsis, "eta...?"), the second continuing from the first, questions of 2–15 words, answers of 1–3 sentences in batua with no lists or Markdown, JSON only. One worked example is included. Sampling: temperature 0.7, top-p 0.9, seed 3407, `max_tokens` 512, `max_model_len` 4096, TP 2. Output `followups.<split>.<shard>.jsonl`: `{"id", "turns": [{"question", "answer", "kind"}], "finish_reason"}` (unparsable replies keep `"turns": []` and `"raw"`). The 60-seed pilot had 0 unparsable replies.
3. **`synthesize_followups.py`** (OmniVoice, hyperion 7916045, 4 shards; missing turns rerun as 7917447): each question in the seed's own voice, 32 steps, guidance 2.0, batch 16, reference RMS 0.1, resampled to 16 kHz, `wav/<seed id>-<turn>.flac` (turns 2 and 3). A clip that is silent or of absurd length for its word count is retried once. Shards are split by a CRC32 of the wav name, because the first run sliced pending lists computed at different times and left 14,446 of 50,664 turns without audio. 50,663 wavs exist now.

`followup_rows` keeps the seed exchange and the follow-up exchanges whose audio exists (it stops at the first missing one). Each train conversation gets one format, by hash:

| Format | Share | User turns | `source` | Train rows |
| --- | --- | --- | --- | --- |
| spoken | 50% | every turn is audio (seed turn keeps its instruction) | `followup_spoken` | 12,503 |
| typed | 25% | earlier turns as text, last turn as audio | `followup_typed` | 6,198 |
| hinted | 25% | earlier turns as text, last turn as audio with its transcript as the instruction (the demo's "Transkribatu lehenik") | `followup_hinted` | 6,134 |

All rows have `task = chat`. `test_followup` is all spoken.

### Paralinguistics (`dataset_generation/paralinguistics/`, `$DS/paralinguistic_v3`)

See [`plans/PARALINGUISTICS.md`](../plans/PARALINGUISTICS.md) for the motivation and the encoder probe (job 57583), which showed emotion survives the encoder and projector, so training data is the fix.

1. **`prepare_clips.py`** reads CREMA-D (`$DS/crema_d_mteb`, 7,442 clips, 6 emotions, 3 intensities), RAVDESS (`$DS/birgermoell_ravdess`, 1,440 clips, 8 emotions, 2 intensities, gender from the actor number) and ESD English (`$DS/AbstractTTS_ESD_english`, 17,500 clips, 5 emotions), 26,382 clips in all. It writes 16 kHz mono wavs to `wav/<corpus>/<id>.wav` and `clips.jsonl` with `id, corpus, speaker, gender, emotion, intensity, text, duration, f0_median, f0_iqr_semitones, rms_db, words_per_second, split, audio`. Pitch is pYIN (65–500 Hz) on the clip trimmed at 30 dB. Held-out speakers (`split = test`): CREMA-D actors ≥ 1073, RAVDESS actors 23–24, ESD speakers 0019–0020 (5,177 clips).
2. **`generate_emotion_replies.py`** (Latxa-70B, hyperion 7916044): one request per (corpus, sentence, emotion, intensity), 2,199 combinations, each asking for 4 different Basque replies that react to what was said and how. Temperature 0.8, top-p 0.95, seed 0, `max_tokens` 512, TP 2. Output `replies.jsonl`: `{"key", "replies", "finish_reason"}`.

`build_multitask_v3.py` drops clips with no pitch (`f0_median` null: 815), then turns each clip into one row:

| Task | Share of train clips | Input | Target | Train rows |
| --- | --- | --- | --- | --- |
| `para_reply` | 35% (when replies exist) | audio, bare or (50%) with the English transcript as instruction | one of the 4 Latxa-70B replies | 7,359 |
| `para_voice` | 25% | audio + one of 8 voice instructions ("Deskribatu hiztunaren ahotsa.") | gender, pitch tercile (within gender, else corpus), intonation (F0 IQR) tercile, rate and volume terciles, and the emotion sentence | 5,199 |
| `para_emotion` | 40% | audio + one of 12 emotion instructions ("Nola sentitzen da hiztuna?") | a templated sentence ("Hiztuna oso haserre dagoela dirudi.") or a neutral template | 8,028 |
| `para_emotion`, `source = omnivoice_neutral` | — | the first spoken question of 2,000 v2 chat rows + an emotion instruction | a neutral template | 2,000 |

The neutral rows keep the model from hearing an emotion in every voice. `test_para` holds every held-out clip as an emotion row. Emotion labels are unified to angry, disgusted, fearful, happy, sad, calm, surprised and neutral; intensity low/normal/high changes the wording ("pixka bat", "oso").

Results that depend on this data: test_para emotion accuracy went from 0.125 (57497) to 0.709 (57592, `claude_scratch/score_para_emotion.py`, 7 classes), and the test_followup loss from 0.606 to 0.532.

## 7. Speech synthesis, text normalization and the ASR filter

### 7.1 `synthesize_answers.py`

Three modes, each run separately:

| Mode | Env | What it does |
| --- | --- | --- |
| `--prepare` | latxa-txat | Exports the answers dataset to `--num-shards` (16) JSONL shards in `<out-dir>/input/`. With `--reuse-dir`, hard-links the earlier run's audio of every assistant turn whose text is unchanged |
| default | omnivoice | Synthesizes every assistant turn of `input/shardKK-of-NN.jsonl` in the `--answer-speaker` voice. Writes `wav/<id>/<id>-<n>-assistant.flac`, `metadata/<shard>.speech.jsonl` (turns with `speaker`, `speech` and, when the text changed, `tts_text`) and `failures/<shard>.failed.tsv`. Resumable |
| `--build` | latxa-txat | Copies the dataset with each assistant turn's `audio` set to its new file. A conversation is cut before its first assistant turn without audio. Writes `<out-dir>/dataset` |

Settings: `k2-fsa/OmniVoice`, fp16, `--device cuda:0`, voice cloned from one reference per speaker (`--refs-tsv`, default `data/InstructS2S-200K/refs_eu/refs.tsv`, `--answer-speaker maider`), `--language eu`, `--num-step 32`, `--guidance-scale 2.0`, `--ref-rms 0.1`, `--batch-size 16`, 24 kHz output (OmniVoice's native rate, which SNAC also uses). Texts are sorted by length for batching. A failed batch is retried one text at a time, and a silent clip once more with `retry_short_text`. The `.slurm` is a 16-task array (1 GPU, 48 GB, 8 h).

### 7.2 Text normalization

OmniVoice reads digits in whatever language it guesses and Roman numerals letter by letter ("XX. mendean" → "ekitx mendean"). So each Basque text is rewritten before synthesis: `spell_numbers(spell_roman(text))`. A text that still has a digit is not synthesized (`unspellable digits`, 109 short answers). The spelled text is used only for synthesis and the ASR check and is stored as `tts_text` in the metadata. The dataset `text` keeps the digits, so the talker learns to read them.

- **`basque_numbers.py`** (`../Latxa-Omni/dataset_generation/omnivoice/`, found through `LATXA_OMNI_DIR`): AhoTTS's `modulo1y2` binary with the Basque dictionary in `../Latxa-Omni/dataset_generation/vits/` reads each bare number; the script splits case endings off and glues them back (hamar+eko → hamarreko, hiru+ean → hiruan, bat+ko → bateko, hamaika+an → hamaikan) and handles dates, fractions (1/2, 1/4, 3/4), letters touching digits (COVID-19, B12), units (km, kg, °C …), ordinals ("15." before a lower-case word), ranges, percentages, "2x", decimals and times. The PDF lists every rule with examples. Try it with `python basque_numbers.py "1990eko hamarkadan, %25ek 2-10ean"`.
- **`dataset_generation/basque_roman.py`** (`spell_roman`, Basque only): rewrites clear cases only. Ordinal before a lower-case word ("XX. mendean" → "hogeigarren mendean"), century pairs ("XVII-XVIII mendeetan"), king or pope with an ending ("Luis XIV.ak" → "Luis hamalaugarrenak"), a hyphenated ending ("I-etik VI-ra" → "batetik seira"), and a bare numeral of 2+ letters from I, V, X after a capitalised word ("Moves III Plana" → "Moves hiru Plana"). Single-letter C, D, L, M with a dot are taken as initials. Acronyms (CD, XL, CV) and "Malcolm X" stay. Tests: `tests/test_basque_roman.py`. The Roman step was added after the first synthesis run (uncommitted change in `synthesize_answers.py`) and fixed in step 4 (§9.4).

### 7.3 ASR filter

`../Latxa-Omni/dataset_generation/omnivoice/asr_wer.py` (env `nemo`, wrapped by `dataset_generation/answers_wer.slurm`, 16-task array): transcribes every clip with `HiTZ/stt_eu_conformer_transducer_large_v2` and scores it against `tts_text` (or `text`), both lower-cased with punctuation replaced by spaces. Results append to `<out-dir>/asr_wer/<shard>.asr.jsonl`, so it resumes. Batches are capped by `--batch-seconds-squared` (64 × 15²). `--summarize --wer-threshold 0.3` aggregates and writes every turn above 0.3 WER to `asr_wer/high_wer_turns.tsv` (column `audio`), plus `summary.json/.txt`.

On the short answers: 482,289 Maider clips scored, WER 3.77, CER 0.84, 54.5% perfect, 7,552 above 0.3 (1.6%) dropped by `dump_snac_tokens.py --exclude-tsv`.

## 8. SNAC tokens

Codec: `hubertsiuzdak/snac_24khz`, wrapped in `omni_speech/model/speech_generator/snac_codec.py`. Three codebooks of 4,096 entries at about 12, 23 and 47 Hz, so one frame of 2,048 samples (85.3 ms, 11.72 frames per second) holds 1 + 2 + 4 = 7 codes. Audio at another rate is resampled to 24 kHz and mixed to mono first.

- **Flat layout (Orpheus order):** `c0[i], c1[2i], c2[4i], c2[4i+1], c1[2i+1], c2[4i+2], c2[4i+3]`.
- **Token = slot × 4096 + code**, slot 0–6. The talker vocabulary is 28,672 audio tokens plus BOS and EOS, and every `answer_snac_len` is a multiple of 7. About 82 tokens per second; 2,460 tokens is 30 s.
- Stored as int16 `.npy`. Hours in this guide are `answer_snac_len / 7 / 11.72 / 3600`.

### `dump_snac_tokens.py`

Adds `answer_snac` (absolute `.npy` path) and `answer_snac_len` (token count) to every row, drops rows that fail, and saves the dataset.

| Flag | Meaning |
| --- | --- |
| `--dataset`, `--out-dir`, `--output-dataset` | required |
| `--data-root` | prefix for relative audio paths |
| `--audio-column` | for flat rows (default `answer_audio`); multi-turn rows encode the last assistant turn's `audio`, or derive `...-N-assistant.flac` from the last user clip if it is empty |
| `--per-turn` | one row per assistant turn: a conversation with n answers gives n rows, row k holding the first k exchanges, id suffixed `-k` |
| `--exclude-tsv` | drops answers whose audio is in the TSV's `audio` column (the high-WER list) |
| `--num-shards`, `--shard-index` | contiguous shards; file names use the row index in the unsharded split, so they are unique |
| `--max-rows` | smoke tests |

Files go to `<out-dir>/<split>/<idx // 10000 * 10000:08d>/<idx:08d>.npy`. A rerun reuses files already written. `dump_snac_tokens.slurm` is an 8-task array (1 GPU, `omni-snac`) taking either `ROOT` or `DATASET` + `SNAC_DIR` + `OUTPUT_PREFIX`, and writes `<prefix><task id>`; the shards are then merged with `concatenate_datasets`.

The talker conditions only on the last assistant turn; `last_answer_mask` finds it over the speech-expanded labels, and earlier turns are context.

## 9. Stage 2 talker data: the six-step build

Each step writes a new folder under `$DS/latxa70b_answers_short_tts/` and leaves the previous one unchanged.

```
latxa70b_answers_short_hf
  → 2 dataset_snac              (Maider, one row per answer)
  → 3 dataset_snac_tts          (+ read-aloud rows)
  → 4 dataset_snac_tts_roman    (Roman numerals re-synthesized)
  → 5 dataset_snac_tts_roman_cs (+ code-switching)
  → 6 dataset_snac_multispk     (+ five voices)
```

All Stage 2 rows have `id, turns[{audio, instruction, role, speaker, text, text_orig}], answer_snac, answer_snac_len` (`dataset_snac` has no `instruction`).

| Step | train | dev | test | test_mt | dev_cs | dev_spk |
| --- | --- | --- | --- | --- | --- | --- |
| `dataset` (audio paths, conversations) | 219,813 | 997 | 2,720 | 598 | | |
| 2 `dataset_snac` | 465,521 | 1,988 | 5,406 | 1,768 | | |
| 3 `dataset_snac_tts` | 485,521 | 2,288 | 5,406 | 1,768 | | |
| 4 `dataset_snac_tts_roman` | 485,516 | 2,288 | 5,406 | 1,768 | | |
| 5 `dataset_snac_tts_roman_cs` | 513,275 | 2,288 | 5,406 | 1,768 | 300 | |
| 6 `dataset_snac_multispk` | 602,016 | 2,288 | 5,406 | 1,768 | 300 | 250 |

### 9.1 Step 1: answers

`latxa70b_answers_short_hf` (§4). Frozen.

### 9.2 Step 2: synthesis, ASR filter and SNAC (`run_answers_pipeline.sh`)

The script only calls `sbatch`, so run it directly, not inside `sbatch --wrap` (which uses `sh`, which has no `pipefail`). It queues:

0. `--prepare` (CPU, only when `$OUT_DIR/input` is missing), with `--reuse-dir $REUSE_DIR` if set;
1. `synthesize_answers.slurm` (16 × 1 GPU);
2. `answers_wer.slurm` (16 × 1 GPU), each task after its TTS shard (`aftercorr`);
3. a CPU job: `asr_wer.py --summarize --wer-threshold $WER_THRESHOLD` (default 0.3), then `synthesize_answers.py --build`;
4. `dump_snac_tokens.slurm --per-turn --exclude-tsv $OUT_DIR/asr_wer/high_wer_turns.tsv` (8 × 1 GPU);
5. a CPU job merging the 8 shards into `$OUT_DIR/dataset_snac`.

Variables: `DATASET`, `OUT_DIR`, `REUSE_DIR`, `WER_THRESHOLD`, `TTS_JOB` (reuse a finished TTS job), `SBATCH_ARGS`. What ran (2026-11-02/03, `SBATCH_ARGS="--account=external --partition=gpu-H100"`):

```bash
DATASET=$DS/latxa70b_answers_short_hf OUT_DIR=$DS/latxa70b_answers_short_tts \
  REUSE_DIR=$DS/latxa70b_answers_tts bash dataset_generation/run_answers_pipeline.sh
```

Jobs: prepare 57310 → TTS 57311 → WER 57312 → build 57313 → SNAC 57314 → merge 57315. Prepare split 224,178 conversations into 16 shards and hard-linked 302,676 unchanged assistant turns from `latxa70b_answers_tts`; about 36% of the turns still needed synthesis. 482,289 clips were scored, 7,552 dropped above 0.3 WER, 109 turns never synthesized. The first attempt, 57290, failed at once because it was wrapped in `sbatch --wrap`.

`dataset` (219,813 train) has 49 fewer train conversations than the answers, because a conversation is cut before its first unsynthesized answer and dropped if nothing is left.

### 9.3 Step 3: read-aloud rows (`add_tts_rows.py`)

Takes `dataset_snac` and:

- gives every turn `instruction = ""`, so Stage 2 prompts chat audio as bare `<speech>` like multi-task Stage 1 (without it `user_prompt` falls back to the old `USER_PROMPT`, which the multi-task thinker never saw);
- adds the tts rows of `build_multitask.py` (same seed 3407+1, sizes 20,000/300/300 and seed instructions): a written "read this aloud" turn, answered by the same text, pointing to the SNAC file already dumped for that answer. Only train and dev get them; dev is reshuffled.

Job 57367:

```bash
PYTHONPATH=$PWD HF_HUB_OFFLINE=1 ~/.conda/envs/omni-snac/bin/python dataset_generation/add_tts_rows.py \
  --dataset $DS/latxa70b_answers_short_tts/dataset_snac \
  --output-dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts
```

Result: train 485,521 (chat 465,521 + tts 20,000), dev 2,288 (1,988 + 300), test 5,406, test_mt 1,768.

### 9.4 Step 4: Roman numerals (`roman_fix/`)

1. `select_turns.py --src $DS/latxa70b_answers_short_tts --out $DS/latxa70b_answers_roman` (CPU): every answer whose text `spell_roman` changes goes to `affected.jsonl` (old and new path, text, `tts_text`, whether it had been dropped as high-WER); the conversation goes to `input/shard00-of-01.jsonl`, and its other answers are hard-linked so only the affected ones are synthesized.
2. `bash dataset_generation/roman_fix/run.sh` queues roman-tts 58847 (`synthesize_answers.py --out-dir $FIX --num-shards 1 --language eu`), roman-asr 58848 (`asr_wer.py`) and roman-patch 58849 (`encode_patch.py`).
3. `encode_patch.py --fix-dir $FIX --dataset $SRC/dataset_snac_tts --output-dataset $SRC/dataset_snac_tts_roman`: SNAC-encodes each new clip with WER ≤ 0.3 into `$FIX/snac/<id>/<id>-<turn>.npy` and points every row whose spoken answer was the old clip (chat rows and read-aloud copies) to the new clip and tokens. A new clip above 0.3, or missing, drops its rows.

Result: 2,985 affected answers (2,668 conversations; 3 TTS failures, 2 without audio or ASR), 2,918 kept, 67 dropped. Rows patched: train 2,919, dev 14, test 49, test_mt 16. Train lost 5 rows (485,521 → 485,516); most dropped answers had never been in the dataset.

### 9.5 Step 5: code-switching (`codeswitch/`, `$DS/codeswitch_30k`)

Teaches Maider's voice to say Spanish and English names and plain Spanish and English sentences.

1. `generate_text.py --mine --out-dir $DS/codeswitch_30k` (CPU): capitalised, foreign-looking words in the middle of a sentence of the short answers (`latxa70b_answers_short_tts/input/*.jsonl`), reduced to a base form by stripping Basque case endings, kept with count ≥ 5 → `mined_entities.json`.
2. `generate_text.py` (Latxa-70B): lists entities per category and country (Spanish: Spain, Mexico, Argentina, Colombia, Chile, Peru, Cuba, Venezuela; English: USA, UK, Ireland, Canada, Australia, plus tech, science and English loanwords; `--per-category 50`, temperature 0.7, top-p 0.95) → `entities.json`. Then one sentence per prompt (temperature 0.8, top-p 0.95, `max_tokens` 120, seed 0): Basque sentences of 6–25 words that use 1–2 entities, 25% of them mined ones (`--mined-share 0.25`), on one of 14 topics, numbers as words; plain Spanish and English sentences with one entity. 30% spare prompts make up for rejects (format, a digit, a Roman numeral in es/en, an entity missing). Output `sentences.jsonl` and `<lang>/input/shardKK-of-04.jsonl` in `synthesize_answers.py`'s layout, ids `cs_<lang>_NNNNNN`.
3. `synthesize_answers.py --language <lang>` in Maider's voice for all three languages (Roman numerals are spelled only for Basque).
4. ASR: NeMo `asr_wer.py` for Basque; `codeswitch/asr_whisper.py` (Whisper-large-v3, language forced) for Spanish and English; `report.py` writes `report.txt` and a listening sample.
5. `build_stage2.py --root $OUT --output-dataset $OUT/dataset_snac --merge-into .../dataset_snac_tts_roman --merged-dataset .../dataset_snac_tts_roman_cs`: keeps a Basque clip when at most `--max-native-miss` 1 non-entity word is missing from the ASR transcript (foreign names are not scored, the Basque ASR spells them by sound), and a Spanish/English clip when its WER without number words is at most `--max-wer` 0.2. Each kept clip is SNAC-encoded to `$OUT/snac/<lang>/<id>.npy` and becomes a read-aloud row (seed instruction, `speaker = maider`, id `tts_cs_<lang>_*`). `--dev-size` 300 go to `dev_cs`; the rest is shuffled into train.

What ran: the 30k text and TTS on hyperion with `run_hyperion.sh` (N_EU 21,000, N_ES 6,000, N_EN 3,000, 4 shards per language, bf16 Latxa-70B, `--max-model-len 2048`, Maider's reference from `followups_v3/refs/maider.wav`), then `after_hyperion.sh` on the main cluster (cs-asr 58862, cs-build 58863), then a second `build_stage2.py` run on the login node on 2026-11-26 (`.slurm/cs-build2-login.log`) that overwrote both outputs. `run_full.sh` is the single-cluster version of the same chain. The jobs 58807–58809 of 2026-11-25 are the 500-sentence pilot (`run_pilot.sh`, `$DS/codeswitch_pilot`).

| Language | Generated | Kept (final build) | Kept (58863) | ASR WER before filtering |
| --- | --- | --- | --- | --- |
| Basque | 21,000 | 19,254 | 19,254 | 21.2% (95.9% of non-entity words found) |
| Spanish | 6,000 | 5,886 | 5,334 | 6.7% |
| English | 3,000 | 2,919 | 2,184 | 13.7% |

Final: 28,059 clips, 41.7 h; `codeswitch_30k/dataset_snac` train 27,759, dev_cs 300 (195 Basque, 66 Spanish, 39 English); merged train 513,275.

### 9.6 Step 6: extra voices (`speakers/`, `$DS/speakers`)

1. `list_recordings.py --out $DS/speakers/recordings.tsv`: studio recordings under `/data/aholab/tts` (`*_24k.wav` with a `.txt`): Antton (`eu/sonora/antton`, every clip), Aintzane (`es/female/aintzane`) and Mikel (`es/male/mikel`), every clip; Cori (Hi-Fi TTS reader 92) and Phil (reader 6097), `--per-english` 10,000 clips of 2–15 s from the clean train manifests, with the normalized text. Paths are relative to the root, so the list works on hyperion (audio copied to `$R/aholab`).
2. `select_answers.py --dataset .../dataset_snac_tts_roman_cs --out $DS/speakers/antton_answers`: 40,000 single-exchange chat rows (spoken answer is the first assistant turn, not `tts_`), one per conversation, shuffled with seed 3407, in 4 shards, plus `selected.jsonl` (row id, conversation).
3. `run_hyperion.sh` on hyperion: spk-rec (`encode_list.py`, SNAC of the recordings), spk-tts (`synthesize_answers.py --answer-speaker antton`, reference `antton_answers/refs/antton.wav`), spk-asr (NeMo), spk-enc (keeps answers with WER ≤ 0.3 into `kept.tsv` and encodes them). `PARTS=rec` or `PARTS=answers` submits one half.
4. `after_hyperion.sh` copies `snac/` and the answers back, rewrites the paths, and runs `build_rows.py --base .../dataset_snac_tts_roman_cs --root $DS/speakers --output .../dataset_snac_multispk` (CPU).

`build_rows.py`:

- each recording with tokens becomes a read-aloud row (`tts_<id>`, seed instruction, audio under `/data/aholab/tts`);
- each kept Antton answer becomes a copy of its Maider row with the audio, speaker and tokens replaced (`<row id>_antton`); the text is unchanged;
- assistant turns labelled `aintzane` or empty are relabelled `maider`, so the old label is not confused with `aintzane_es`;
- 50 rows per new voice (`--dev-per-speaker`) go to `dev_spk`; the rest is shuffled into train.

Clips (from `.slurm/spk-after-hyperion.log`): Antton 13,486 recordings + 39,861 of 40,000 answers, Aintzane 3,994, Mikel 11,650, Cori 10,000, Phil 10,000. It prints `train with --talker-speakers maider,antton,aintzane_es,mikel_es,cori_en,phil_en`. `speakers/smoke_dataset` (64/8 rows) is a small sample for smoke runs.

## 10. The final Stage 2 dataset

`$DS/latxa70b_answers_short_tts/dataset_snac_multispk` (993 MB plus the `.npy` files).

### Voices (train)

| Voice | Language | Audio | Train rows | Hours | dev_spk |
| --- | --- | --- | --- | --- | --- |
| maider | Basque | OmniVoice clone | 513,275 | 2,467.0 | — |
| antton | Basque | OmniVoice clone (chat answers) + Sonora studio corpus | 53,297 | 231.3 | 50 |
| mikel_es | Spanish | studio | 11,600 | 21.7 | 50 |
| aintzane_es | Spanish | studio | 3,944 | 6.2 | 50 |
| cori_en | English | Hi-Fi TTS 92 | 9,950 | 9.9 | 50 |
| phil_en | English | Hi-Fi TTS 6097 | 9,950 | 9.5 | 50 |
| **Total** | | | **602,016** | **2,745.6** | 250 |

### Sources (train, from the PDF; the totals match the data)

| Part | Id prefix | Voice | Rows | Hours |
| --- | --- | --- | --- | --- |
| Spoken chat | `instruct_en_*` | Maider / Antton | 361,662 / 33,573 | 1,834.0 / 180.7 |
| Multi-turn switch | `mt_switch_train_*` | Maider / Antton | 55,664 / 3,576 | 283.0 / 19.3 |
| Multi-turn recall | `mt_recall_train_*` | Maider / Antton | 48,190 / 2,681 | 209.3 / 14.5 |
| Read aloud, chat answer | `tts_instruct_en_*`, `tts_mt_*` | Maider | 20,000 | 99.4 |
| Code-switching eu / es / en | `tts_cs_{eu,es,en}_*` | Maider | 19,059 / 5,820 / 2,880 | 28.8 / 8.0 / 4.4 |
| Studio, Basque | `tts_antton_*` | Antton | 13,467 | 16.9 |
| Studio, Spanish | `tts_mikel_es_*`, `tts_aintzane_es_*` | Mikel / Aintzane | 11,600 / 3,944 | 21.7 / 6.2 |
| Studio, English | `tts_cori_en_*`, `tts_phil_en_*` | Cori / Phil | 9,950 / 9,950 | 9.9 / 9.5 |

Chat rows: 505,346 (84% of rows, 92% of hours). Read-aloud rows (with a written instruction): 96,670. In chat rows, `text` and `text_orig` differ in 524,294 of the 602,016 train rows (PDF).

### Splits

| Split | Rows | Hours | Content |
| --- | --- | --- | --- |
| train | 602,016 | 2,745.6 | all of the above |
| dev | 2,288 | 11.7 | 1,988 chat rows (998 conversations) + 300 read-aloud rows; Maider |
| test | 5,406 | 27.3 | 2,720 held-out conversations; Maider |
| test_mt | 1,768 | 8.2 | 598 multi-turn conversations (932 recall + 836 switch rows); Maider |
| dev_cs | 300 | 0.4 | code-switching clips |
| dev_spk | 250 | 0.4 | 50 per new voice; Antton's are 31 chat answers + 19 studio clips |

`stage2.py` reads train and uses the first `--dev_size` (500) rows of `dev` for eval loss. `test` and `test_mt` are for the end-to-end evaluation (`omni_speech/evaluate/e2e_generate.py`); `speaker_test.py` takes texts from `dev_spk`.

### At training time

- `stage2.py --max_units 2460` (about 30 s) skips longer answers: 12,428 train rows (2.1%), leaving 589,588 (job 59016). The longest answer has 5,138 tokens. The median is 1,435 tokens (17.5 s) and 95% are under 2,289 (PDF).
- `--talker-speakers maider,antton,aintzane_es,mikel_es,cori_en,phil_en` (or `talker_speakers` in the talker config) makes the talker multi-speaker: each row's last-turn `speaker` picks the speaker embedding; an empty speaker is the first one. A speaker not in the list raises an error.

## 11. Which run used which data

| Run | Kind | Dataset |
| --- | --- | --- |
| 57250 | Stage 1, full FT | not verified (probably `latxa70b_answers_hf`, open question) |
| 57347 | Stage 1, full FT | `latxa_omni_multitask_hf` (v1) |
| 57389 / 57392 | Stage 1, full FT | v2 |
| 57411 | Stage 1, Llama LoRA | v2 |
| 57497 | Stage 1, Qwen LoRA | v2 |
| 57592 | Stage 1, Qwen LoRA | v3 |
| 57365 | Stage 2 | `dataset_snac` (454,765 train rows after the length cap) |
| 57393 | Stage 2 | `dataset_snac_tts` |
| 57634 | Stage 2, Qwen | `dataset_snac_tts` (474,329 train rows after the length cap) |
| 59016 | Stage 2, multi-speaker | `dataset_snac_multispk` (589,588 train rows after the length cap) |

## 12. How to rebuild everything, in order

Run from the repo root with `export PYTHONPATH=$(pwd)`, `mkdir -p .slurm`, `DS=/scratch/andoni.sudupe/datasets`, and either a `data` link to `$DS` or explicit paths. Add `--account=external --partition=gpu-H100` (or `SBATCH_ARGS`) on the main cluster. Every step below writes a new folder; move the old one aside rather than overwriting it.

**A. Upstream questions** (`../Latxa-Omni`, done once; §3). Rebuilding them changes the user audio of both stages; there is no reason to.

**B. Answers. Frozen: do not run generate, `--retry` or `--shorten`.** Only the merge may be rerun:

```bash
~/.conda/envs/latxa-txat/bin/python dataset_generation/generate_latxa_answers.py --build \
  --dataset $DS/latxa_omni_stage1_omnivoice_cv_mt_hf --out-dir $DS/latxa70b_answers \
  --output-dataset $DS/latxa70b_answers_short_hf
```

For the record, the generation was `generate_latxa_answers.slurm --quantization fp8` (2 GPUs, 192 GB), then `--retry`, then `--shorten` (§4).

**C. Stage 2 step 2: speech, ASR, SNAC.** `latxa70b_answers_tts` no longer exists, so leave `REUSE_DIR` unset; every answer is then synthesized again (482,398 turns).

```bash
SBATCH_ARGS="--account=external --partition=gpu-H100" \
DATASET=$DS/latxa70b_answers_short_hf OUT_DIR=$DS/latxa70b_answers_short_tts \
  bash dataset_generation/run_answers_pipeline.sh
```

**D. Stage 2 step 3: read-aloud rows.**

```bash
HF_HUB_OFFLINE=1 ~/.conda/envs/omni-snac/bin/python dataset_generation/add_tts_rows.py \
  --dataset $DS/latxa70b_answers_short_tts/dataset_snac \
  --output-dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts
```

**E. Stage 2 step 4: Roman numerals.** With step C rebuilt after the Roman change, the new synthesis already spells them, so this step should find nothing to fix; it is needed only on the existing audio.

```bash
~/.conda/envs/omni-snac/bin/python dataset_generation/roman_fix/select_turns.py \
  --src $DS/latxa70b_answers_short_tts --out $DS/latxa70b_answers_roman
bash dataset_generation/roman_fix/run.sh
```

**F. Stage 2 step 5: code-switching.**

```bash
~/.conda/envs/omni-snac/bin/python dataset_generation/codeswitch/generate_text.py --mine --out-dir $DS/codeswitch_30k
bash dataset_generation/codeswitch/run_full.sh      # one cluster
# or, as it was run: hyperion text + TTS, then ASR and build here
#   (hyperion) cd ~/Latxa-Omni-SNAC && bash dataset_generation/codeswitch/run_hyperion.sh
#   JOBS=<text>,<tts> nohup bash dataset_generation/codeswitch/after_hyperion.sh > .slurm/cs-after-hyperion.log 2>&1 &
```

**G. Stage 2 step 6: voices.** `/data/aholab/tts` must be readable; copy the listed audio to `$R/aholab` on hyperion, along with `antton_answers/input` and `refs/antton.wav`.

```bash
~/.conda/envs/omni-snac/bin/python dataset_generation/speakers/list_recordings.py --out $DS/speakers/recordings.tsv
~/.conda/envs/omni-snac/bin/python dataset_generation/speakers/select_answers.py \
  --dataset $DS/latxa70b_answers_short_tts/dataset_snac_tts_roman_cs --out $DS/speakers/antton_answers
#   (hyperion) cd ~/Latxa-Omni-SNAC && bash dataset_generation/speakers/run_hyperion.sh
JOBS=<rec>,<tts>,<asr>,<enc> nohup bash dataset_generation/speakers/after_hyperion.sh > .slurm/spk-after-hyperion.log 2>&1 &
```

**H. Stage 1 v2.** The translations in `$DS/st_en_latxa` and the reviewed instructions are reused. Regenerating them is possible but changes the targets:

```bash
# only if sources.jsonl is lost (v2's asr rows are the same as in the old tts_text build)
~/.conda/envs/omni-snac/bin/python dataset_generation/prepare_st_en_sources.py \
  --multitask-dataset $DS/latxa_omni_multitask_v2_hf --eusparallel "$DS/st_en_latxa/src/eusparallel-*.parquet" \
  --flores-dir $DS/st_en_latxa/src/flores200/flores200_dataset --output $DS/st_en_latxa/sources.jsonl
# only if the translations are lost (the .slurm writes to $WORK_DIR/st_en_latxa; set WORK_DIR=$DS)
WORK_DIR=$DS sbatch dataset_generation/translate_eu_en.slurm
WORK_DIR=$DS TARGET=es sbatch dataset_generation/translate_eu_en.slurm
# the build (needs dataset_snac from step C for the tts rows)
sbatch --job-name=build-multitask-final dataset_generation/build_multitask.slurm \
  --audio-dir $DS/latxa_omni_multitask/audio --output-dataset $DS/latxa_omni_multitask_v2_hf \
  --st-en-translations $DS/st_en_latxa --st-es-train 20000 --text-st-es-train 15000 \
  --magpie-train 20000 --instructions-expanded dataset_generation/multitask_instructions_expanded.json
```

**I. Stage 1 v3.** `export_sources.py` needs `latxa_omni_stage1_omnivoice_cv_hf`, which is deleted; the existing `followups_v3/sources.*.jsonl` and `refs/` must be reused (or the voice labels taken from `latxa_omni_stage1_omnivoice_cv_mt_hf`, untested).

```bash
# follow-ups (only if lost): export, then on hyperion generate and speak
python dataset_generation/followups/export_sources.py --output-dir $DS/followups_v3
WORK_DIR=$DS sbatch dataset_generation/followups/generate_followups.slurm
WORK_DIR=$DS SPLIT=test sbatch --array=0 dataset_generation/followups/generate_followups.slurm
WORK_DIR=$DS sbatch dataset_generation/followups/synthesize_followups.slurm
# paralinguistics (only if lost)
python dataset_generation/paralinguistics/prepare_clips.py --output-dir $DS/paralinguistic_v3
WORK_DIR=$DS sbatch dataset_generation/paralinguistics/generate_emotion_replies.slurm
# the build (CPU)
~/.conda/envs/omni-qwen/bin/python dataset_generation/build_multitask_v3.py \
  --v2 $DS/latxa_omni_multitask_v2_hf --followups $DS/followups_v3 \
  --paralinguistic $DS/paralinguistic_v3 --output $DS/latxa_omni_multitask_v3_hf
```

`generate_followups.slurm` writes `followups.<SPLIT>.<task>.jsonl`; the existing test file is `followups.test.0.jsonl`, generated as one shard. `prepare_clips.py` reads the raw corpora from `data/` (`crema_d_mteb`, `birgermoell_ravdess`, `AbstractTTS_ESD_english`), so it needs the `data` link.

After any rebuild, compare the row counts with §5, §6 and §9 before training, and run a `SMOKE=1` Stage 1 or Stage 2 job on the new data.

## 13. Known data issues

**Speech**

- **Almost all Basque speech is synthetic.** Every user question, every Maider clip and Antton's chat answers come from OmniVoice. Only Antton's 13,486 Sonora clips (16.9 h) are real Basque recordings. The Stage 1 ASR, st_en and st_es rows use real speech; the chat rows do not.
- **Maider dominates the talker data:** 90% of the hours. The Spanish and English voices have 6–22 h each of short read clips (median 3–5 s) in their own language, and never a chat answer or Basque. In the speaker test, Cori's Basque is mostly wrong words and Mikel's pitch rises on Basque text.
- **The same voice asks and answers.** Maider and Antton are also among the 13 studio voices of the user questions: about 7,600 chat rows have a question in Maider's voice and 8,200 in Antton's.
- **User audio is 16 kHz; answers are 24 kHz.** The Stage 1 question audio was resampled to 16 kHz upstream; the answers keep OmniVoice's 24 kHz. The SNAC round trip alone drops UTMOS 3.25 → 2.78.
- **The ASR filter is a 0.3 WER cut.** Errors under that, and Roman numerals read letter by letter that ASR did not catch, are still in the data.

**Text**

- **Numbers are learned from the audio only.** `text` keeps digits; the readings come from AhoTTS plus the `basque_numbers.py` rules. A format the rules do not cover is read however AhoTTS reads it. 109 answers with leftover digits were never synthesized, and their conversations were cut there.
- **Roman numerals only in clear cases.** A one-letter numeral without a dot ("Juan Carlos I") or a numeral after a lower-case word is not rewritten.
- **Markdown outside the spoken answers.** Magpie `text_replay` answers keep Markdown lists and arithmetic (e.g. `magpie_445101`). They are Stage 1 text targets only, never spoken, but they do not follow the spoken-register rule.
- **Instructions are not reviewed by a native speaker.** The seeds, the 378 expanded instructions and every v3 template were written by Latxa-70B or by hand without native review.
- **Read-aloud instructions differ between stages.** v2 redraws the train/dev tts instructions from the expanded file, but `add_tts_rows.py`, `codeswitch/build_stage2.py` and `speakers/build_rows.py` use the seed file. Stage 1 and Stage 2 tts rows have the same texts but not always the same instruction.
- **Translation targets are machine translations.** st_en and st_es train and their real-speech test sets use Latxa-70B references (BLEU 34.7 en / 21.5 es on FLORES devtest). Only the FLORES test sets have human references.
- **Follow-up and emotion answers are new Latxa-70B text.** They were not shortened or Markdown-filtered like the main answers, and their example prompt contains digits ("2.444 metrorekin"). They are text-only Stage 1 targets.

**Splits and evaluation**

- **`dev_spk` is not held-out text.** The Maider version of each of its 31 Antton chat answers is in train. It measures the voice, not unseen content.
- **ASR is unbalanced:** OpenSLR has 498 train rows against about 30,000 each for Common Voice and Parliament, and its dev WER is the worst (16.29 on 57347).
- **`test_tts` has no usable metric** (loss and WER 0: the target is the input).
- **Long answers are skipped:** 12,428 train rows over 30 s (`--max_units 2460`).
- **Paralinguistic data is acted English emotion** (CREMA-D, RAVDESS, ESD) with Basque answers; 815 clips without pitch are dropped.

**Reproducibility**

- **`data/` defaults are broken** (§1). Pass paths or recreate the link.
- **Deleted inputs:** `latxa70b_answers_tts` (the `REUSE_DIR` of the PDF's rebuild command), `latxa_omni_stage1_omnivoice_cv_hf` (needed by `followups/export_sources.py`), and the intermediate multi-task builds.
- **Some steps ran on hyperion with scripts not in the repo** (`translate_eu_en_hyperion.slurm` is named in the log but absent); the `.slurm` files in the repo default to `${WORK_DIR:-/scratch/$USER}/<name>`, not `$DS/<name>`.
- **The code-switching build was rerun by hand** on 2026-11-26 and overwrote job 58863's output with different es/en counts (§9.5).
- **The talker data scripts are uncommitted** (`basque_roman.py`, `roman_fix/`, `codeswitch/`, `speakers/`, the Roman change in `synthesize_answers.py`). Commit them before anything else.

## 14. Open questions

- **Upstream translation command.** Which script and settings in `../Latxa-Omni/dataset_generation/translate_latxa/` produced `instruct_en_200k_eu.shard*.jsonl`. `run_all_translation.slurm` there points at VoiceAssistant-400K, not InstructS2S.
- **`latxa_omni_stage1_omnivoice_cv_mt_hf` dev split.** It has a `dev` split of 1,000 rows, but `build_stage1_dataset.py` and `build_multiturn_augment.py` only write train/test/test_mt. Where dev came from was not found.
- **Magpie source.** The HF id and version of HiTZ's Basque Magpie behind `$DS/magpie_eu/magpie_eu.jsonl`.
- **The `*_whisper_compact` folders.** Probably the features used to fine-tune the Whisper encoder (`composite_eu+faktoria+Dialektoak_54377`); no script in this repo reads them.
- **How `latxa70b_answers_hf` was built.** Probably `--build` before the `--shorten` files existed; the job was not found.
- **Run 57250's dataset.** Probably `latxa70b_answers_hf` (job name `Latxa-Omni-Stage1-latxa70b`), not checked.
- **Why the second code-switching build kept more es/en clips** (5,886 vs 5,334 Spanish, 2,919 vs 2,184 English). Probably the number-word exclusion in `wer_without_numbers` was added between the two runs; the command of the 2026-11-26 rerun is not logged.
- **PDF per-task table.** The split of multi-turn rows into switch and recall in §10 is read from the PDF's table; the totals match the data, the switch/recall split was not recounted.
