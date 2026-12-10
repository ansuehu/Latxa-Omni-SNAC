# Multi-task dataset log

Running log of the work on the multi-task Stage 1 dataset ([MULTITASK.md](../plans/MULTITASK.md) §2). Newest entries go at the bottom. `$DS` = `/scratch/andoni.sudupe/datasets`.

## 2026-11-02: first build (chat + ASR + eu→en)

### Sources checked

| Task | Source | Notes |
|---|---|---|
| chat | `$DS/latxa70b_answers_short_hf` (job 57288) | 219,862 train / 998 dev / 2,720 test / 598 test_mt |
| asr | `HiTZ/composite_corpus_eu_v2.1` in the HF cache (87 GB parquet, 100-row groups) | 387,426 train rows. Source from the file name: `common_voice_eu_*` = cv, `NN-NNN_YYYYMMDD_*` = parl, else oslr. Transcripts are cased and punctuated |
| st_en | `$DS/InstructS2S-200K/instruct_en_200k.jsonl` | The English originals are spoken-style too ("Hey, can you, like..."). The user turn number comes from the audio file name (`-<k>-user.flac`). `mt_*` augmentation rows have no English and are skipped |

Not available locally:
- **eu–es parallel speech.** `composite_eues` has Parliament eu, es and bilingual sets, but no aligned translations.
- **Magpie translated (text replay).** Only the HF refs are cached (280 KB); the data isn't downloaded.
- **Common Voice gender/age metadata.** Composite has only `sentence` and `duration`.

### Code

- [`dataset_generation/build_multitask.py`](../../dataset_generation/build_multitask.py) builds the dataset.
  - Schema: `id, task, source, turns[{role, audio, instruction, text}]`.
  - Splits:
    - `train` and `dev` mix all tasks.
    - `test` and `test_mt` are chat.
    - `test_asr` has 1,000 Common Voice clips plus all Parliament and OpenSLR clips.
    - `test_st_en` comes from the chat test conversations.
  - **chat:** with probability `--chat-instruction-prob` (0.5), the first user turn gets a chat instruction. Otherwise, and on every later turn, the instruction is `""` (bare speech).
  - **asr:** `--asr-train` (60k) rows sampled uniformly. Only the row groups that hold the sampled rows are read. The audio is written as FLAC to `--audio-dir/asr/<split>/`, skipping clips over 30 s. Resumable.
  - **st_en:** one random user turn per conversation, `--st-en-train` (30k). Dev and test come from the chat dev/test conversations, so splits stay disjoint by conversation.
- [`dataset_generation/multitask_instructions.json`](../../dataset_generation/multitask_instructions.json): 8–10 hand-written Basque instructions per task (chat, asr, st_en). **These are seeds:** they still need the Latxa-70B expansion and a native speaker's review.
- `omni_speech/train/stage1.py`: new `user_prompt(turn)`, used by `build_prompt_and_labels` and `build_generation_prompt`.
  - An instruction gives `"<instruction>\n<speech>"`.
  - An empty instruction gives `"<speech>"`.
  - A missing or `None` instruction gives the old `USER_PROMPT`, so old datasets are unchanged.
  - `infer.py` and `gradio_demo.py` still use `USER_PROMPT`.
- [`dataset_generation/build_multitask.slurm`](../../dataset_generation/build_multitask.slurm): CPU job. Override the inputs with `CHAT_DATASET` and `OUT`.
- [`tests/test_build_multitask.py`](../../tests/test_build_multitask.py): 6 tests (source parsing, chat instructions, st_en turn alignment, `user_prompt`). They pass.
  - `tests/test_stage1_dev.py` passes with `LATXA_TOKENIZER=$CK/latxa_omni_instructs2s_stage1/57250/checkpoint-5500`.
  - Its default checkpoint (56092) no longer exists.

### Small test build (scratchpad, on `latxa70b_answers_hf`)

- 200 rows per task in train.
- ASR sample: cv 104, parl 94, oslr 2.
- `test_asr`: 2,097 rows (50 cv for the test, 1,521 parl, 526 oslr).
- All 600 train rows pass `build_prompt_and_labels` with the 57250 tokenizer, and the ASR and st_en audio loads with `whisper.load_audio`.
- Two bugs fixed along the way:
  - Reading whole parquet files was far too slow (a 200-row run didn't finish in 10 minutes), so the builder now reads only the row groups it needs.
  - `Sequence(dict)` stored the turns as a dict of lists, so the feature is now `[TURN]`.

### Full build

- **57296** `build-multitask`: submitted with `--dependency=afterok:57288`, default counts. Started 18:13.
  - Output: `$DS/latxa_omni_multitask_hf`, with audio in `$DS/latxa_omni_multitask/audio`.
  - Log: `.slurm/build-multitask-57296.log`.

- **Result** (32 min): train 309,862 (chat 219,862, asr 60,000, st_en 30,000); dev 1,598 (chat 998, asr 300, st_en 300); test 2,720; test_asr 3,047; test_st_en 2,720; test_mt 598.

### Short-answer audio chain (57290 fix)

- 57290 `short-answers-chain` (TTS → WER → SNAC on the short answers) **failed at once**: `set: Illegal option -o pipefail`. It was `sbatch --wrap` around `run_answers_pipeline.sh`, and `--wrap` runs under `sh` (SESSION_NOTES §1.6).
- Running it would also have gone wrong in two more ways:
  - `synthesize_answers.py --prepare` had never been run for `latxa70b_answers_short_tts`.
  - The pipeline's `--build` step passed no `--dataset`, so it would have rebuilt from the original `latxa70b_answers_hf`.
- **Fix** in `dataset_generation/run_answers_pipeline.sh`:
  - New `DATASET` and `REUSE_DIR` variables.
  - A step-0 `--prepare` CPU job (with `--reuse-dir`, so the audio of unchanged turns is hard-linked instead of re-synthesized). It runs only when `$OUT_DIR/input` is missing.
  - `--dataset $DATASET` passed to `--build`.
  - The script is run directly from the login node (it only calls sbatch), not wrapped.
- Resubmitted: prepare **57310** → TTS 57311 → WER 57312 → build 57313 → SNAC dump 57314 → merge 57315.
  - Output: `$DS/latxa70b_answers_short_tts/dataset_snac`.
  - Prepare (41 s): 224,178 conversations in 16 shards. 302,676 unchanged assistant turns were hard-linked from `latxa70b_answers_tts`.
  - TTS: about 36% of the turns in each shard still need synthesis (for example, shard 0 has 18,166 already done and 9,800 pending).
  - ASR audio for the multi-task set: 5.9 GB. Train sources: cv 30,714, parl 28,788, oslr 498.

### Still to do

- Check the 57296 output: a few samples per task.
- Check the short-answer chain (57310–57315). Then retrain Stage 1 / the talker on short answers.
- Stage 1 `SMOKE=1` run on the new dataset (AGENTS.md asks for one for model changes).
- Expand the instructions with Latxa-70B and have a native speaker review them.
- eu→es: translate the Basque questions with Latxa-70B.
- Text replay: download Magpie-translated, and let `stage1.py` accept user turns without audio.
- Spoken instructions: TTS in voices not used for the user audio.
- Optional tasks: speaker attributes, emotion, sound classification.
- Ablations in the order of MULTITASK.md §2.7.

## 2026-11-02: shortened answers on the datasets page

- https://ansuehu.github.io/Latxa-Omni-Datasets/#short has a new **Shortened answers** tab: `ansuehu/ansuehu.github.io` commit 917938b.
- **Content:** 10 train conversations (2–3 exchanges) with 14 shortened turns. Each shortened turn shows the long Latxa-70B answer next to the short one, both with audio. Unchanged turns are shown once, with their reused audio.
- **Short audio** comes from the running TTS job 57311 and hasn't been through the WER filter (57312) yet. Every clip's length follows its text (about 16.8 chars/s), with no padding.
- **Tab stats** (train): 104,966 answers rewritten, median 72 → 38 words. Conversations went from 180,854 to 219,862.
- **Not checked in a browser:** the cluster has no JS runtime, and the Chrome tool timed out. Verified with curl: the live HTML has the tab, and the mp3s return 200.

## 2026-11-02: dev shuffle + Stage 1 SMOKE run

- **Problem:** `dev` was stored in chat → ASR → st_en order. `stage1.py` trims a saved dev split with `--dev_size` (default 1000; 8 under SMOKE), so a run would have evaluated almost only chat (998 chat, 2 ASR).
- **Fix:**
  - `build_multitask.py` now shuffles dev with its own `random.Random(seed)`, which leaves the rest of the build unchanged.
  - The same permutation was applied to the saved `$DS/latxa_omni_multitask_hf` instead of rebuilding.
  - The first 8 dev rows are now 5 chat, 2 st_en, 1 ASR; the first 1000 are 621 chat, 196 st_en, 183 ASR.
- **SMOKE run: job 57333.** Command:
  - `SMOKE=1 DATASET=$DS/latxa_omni_multitask_hf sbatch --job-name=Latxa-Omni-Stage1-mt-smoke --time=01:00:00 omni_speech/train/run_stage1_latxa_omni_omnivoice.slurm`
  - Setup: base model `HiTZ/Latxa-Llama-3.1-8B-Instruct`, the Whisper encoder 54377, 2 steps on 4 GPUs.
  - It doesn't wait for the TTS chain: Stage 1 uses only the user audio and the text answers.
- **57333 result: COMPLETED** in 1 min 41 s on nej80nv-01113.
  - Loaded the 309,862 train rows and trained 8.05B parameters for 2 steps.
  - Losses (from the base model with a fresh projector):
    - train_loss 9.18
    - eval_loss 9.45, the same at both evals
  - The dev generation step also ran (4 rows, which can include chat, ASR and st_en); its output goes only to W&B, which SMOKE disables.
  - So the `instruction` prompts work end to end in training, eval and generation.
- **Next:** a full Stage 1 multitask run. At 2 epochs and global batch 64 that is about 9.7k steps.

## 2026-11-02: full Stage 1 multitask run

- **Job 57347** `Latxa-Omni-Stage1-mt`:
  - `DATASET=$DS/latxa_omni_multitask_hf sbatch --job-name=Latxa-Omni-Stage1-mt omni_speech/train/run_stage1_latxa_omni_omnivoice.slurm`
  - Script defaults: 2 epochs (about 9.7k steps), 4 H100s, 4-day limit, early stopping.
  - Output: `/scratch/andoni.sudupe/checkpoints/latxa_omni_instructs2s_stage1/57347`. W&B run `latxa_omni_stage1_omnivoice_2ep_57347`.
  - Logs: `.slurm/latxa-omni-stage1-57347.{out,err}.log`.
  - It trains on the short text answers and doesn't need the TTS chain (57311–57315), which is still running.

## 2026-11-03: progress check

- **57347** started 2026-11-02 23:56. At 7 h 52 min it was at step 4,379/9,682 (45%, epoch 0.9), about 5.9 s/step, so about 8.7 h to go if early stopping doesn't stop it sooner.
  - Train loss about 0.56; no errors or NaNs.
  - Eval loss fell at every eval: 1.52 (epoch 0.05) → 1.26 (0.31) → 1.01 (0.36) → 0.83 (0.46) → 0.72 (0.67) → 0.65 (0.88). The big drop between epochs 0.31 and 0.41 is probably when the model learned to tell the tasks apart.
- **Short-answer chain finished:** TTS 57311, WER 57312, build 57313, SNAC 57314 and merge 57315 all COMPLETED. The last job ended around 02:08.
  - Output: `$DS/latxa70b_answers_short_tts/dataset_snac` (train, dev, test, test_mt).

## 2026-11-03: per-task dev metrics in Stage 1

- **Change:** after each eval, `DevGenerationCallback` now generates the first `--num_generation_samples` (default 32) dev rows of **each task**, instead of the first 32 rows overall, and scores them:
  - ASR: WER, after lowercasing and removing punctuation.
  - st_en: BLEU and chrF.
  - chat: no metric.
- **Where it's logged:**
  - W&B: `eval/asr_wer`, `eval/st_en_bleu`, `eval/st_en_chrf`, plus one generations table per task (`eval/generations_{chat,asr,st_en}`).
  - stdout: a `dev generation step N: ...` line.
  - Output dir: `dev_generations/metrics.jsonl`; each `step-N.jsonl` row now has a `task` field.
- **Code:** [`omni_speech/train/dev_metrics.py`](../../omni_speech/train/dev_metrics.py) has no dependencies, because `jiwer` and `sacrebleu` aren't in `omni-snac` and 57347 is running in that env.
  - Checked on 150 dev rows with noise added: identical to sacrebleu 2.5.1 (BLEU 55.078, chrF 70.806) and jiwer (WER 22.32).
  - `generation_indices` and `summarize_generations` are in `stage1.py`.
  - Tests in `tests/test_dev_metrics.py` (5 tests) pass.
- **SMOKE run: 57355 COMPLETED** in 2:08.
  - Each eval generated 4 chat, 2 st_en and 1 ASR rows (the 8-row SMOKE dev has only 2 st_en and 1 ASR).
  - Metrics: WER 100, BLEU 0, chrF 7.07. As expected after 2 steps: the predictions are gibberish.
  - The metrics file and per-task output were written.
- **57347 doesn't have this:** it loaded the old code. Its checkpoints have to be scored offline, or the next run will log the metrics.

## 2026-11-03: offline per-task scoring of 57347

- `omni_speech/evaluate/stage1_dev_eval.py` now scores multi-task dev sets per task:
  - `<task>_eval_loss`;
  - ASR WER and st_en BLEU/chrF on up to `--num_generation_samples` generated rows per task.
- New `omni_speech/evaluate/stage1_best_dev_eval.slurm <run_dir> [N]`. It finds the best-dev checkpoint in the newest `trainer_state.json` and scores it on the whole dev split (1,598 rows), with N=300 by default. That is all the ASR and st_en dev rows and 300 chat rows.
- **Check, job 57356** (6.5 min): checkpoint-4750 (epoch 0.98) with 8 generated rows per task. Output: `57347/dev_eval_check_4750`.

  | Task | Eval loss | Metric (8 rows) |
  |---|---|---|
  | ASR | 0.20 | WER 4.71 |
  | chat | 0.64 | — |
  | st_en | 0.97 | BLEU 34.9, chrF 60.1 |

  - The ASR errors are mostly punctuation and word joins ("Irakieraso").
  - st_en keeps the meaning and the spoken style but paraphrases.
- **Queued: job 57357**, with `--dependency=afterany:57347`. Output: `57347/best_dev_eval/summary.jsonl` plus a generations file.

## 2026-11-03: 57347 finished (early stopping) + best checkpoint scored

- **57347 COMPLETED** at 10:17 after 10 h 20 min. It stopped at step 5,750/9,682 (epoch 1.19) because of early stopping: patience 4, and no eval beat 0.6199 (step 4750, epoch 0.98) in the next 4 evals (0.640, 0.639, 0.636, 0.626).
  - Kept: checkpoint-4750 (best dev), checkpoint-4841 (end of epoch 1, with optimizer state), checkpoint-5750 (last).
- **57357** (21 min) scored checkpoint-4750 on the whole dev split, generating 300 rows per task. Output: `57347/best_dev_eval/`.

  | Task | Eval loss | Metrics (300 rows) |
  |---|---|---|
  | ASR | 0.197 | WER 9.37 |
  | chat | 0.641 | — |
  | st_en | 0.973 | BLEU 39.58, chrF 57.85 |

  - WER by source: Common Voice 4.39 (107 rows), Parliament 8.35 (94), OpenSLR 16.29 (99).
  - OpenSLR had only 498 train rows, against about 30k for each of the other two. In its worst errors the model rewrites the sentence ("Robert de Niro aktore famatu bat da eta era guztietako filmak egin ditu" → "Rober Reina aktore famatua da, eta hainbat film egin ditu") instead of transcribing it word for word.
  - Parliament errors are on spontaneous speech, with repetitions and disfluencies.
  - No ASR output is runaway or truncated: every predicted/reference length ratio is between 0.5 and 1.5.
  - The 8-row check (WER 4.7, BLEU 34.9) was off in both directions: too few rows.

## 2026-11-03: Stage 2 on the multitask thinker + text demo

- **Stage 2: job 57365.**
  - Thinker: `57347/checkpoint-4750`. Data: `$DS/latxa70b_answers_short_tts/dataset_snac` (454,765 train rows, chat only, short answers).
  - 3 epochs = 10,656 steps at about 5.6 s/step, so about 16.5 h unless early stopping ends it sooner.
  - Output: `$CK/latxa_omni_snac_stage2/57365`.
  - The first try (57361) failed: `run_stage2.slurm` defaulted to `meta-llama/Llama-3.2-1B`, which isn't in the offline HF cache. 56979, 57251 and 57265 had passed `TALKER_INIT=meta-llama/Llama-3.2-1B-Instruct`, so that is now the default.
- **Demo (`omni_speech/serve/gradio_demo.py`):**
  - New instruction box. An instruction is prompted as `<instruction>\n<speech>`; an empty box gives bare `<speech>`, as in multi-task Stage 1.
  - New "Testua bakarrik" (text only) checkbox, which skips the talker.
  - A Stage 1 checkpoint (no `snac_ar` talker) loads without a talker and is always text-only. Text is streamed with `TextIteratorStreamer`.
  - `--legacy-prompt` keeps the old `USER_PROMPT` for models trained before the multi-task data. `gradio_compare.py` always sets it, since it compares older models.
  - `run_gradio_demo.slurm` passes extra arguments on to `gradio_demo.py`.
  - **Check, job 57363:** dev rows through `Assistant.stream` on 4750.
    - Chat, ASR and st_en all answer correctly.
    - The same chat audio gives an answer with no instruction, a transcript with "Transkribatu audioa." and an English translation with "Itzuli ingelesera esaten dena.".
    - A 2-turn conversation works.
- **Demo job 57364**, text only, on 4750: http://nej80nv-01113.itbatera.euskadi.eus:7860 (8 h limit). Restart it with the 57365 talker once Stage 2 has a checkpoint.

## 2026-11-03: TTS task, chained TTS runs, demo on hyperion

- **TTS task.** A written user turn ("Irakurri ozen testu hau." plus a text) whose answer is that same text, spoken.
  - `build_multitask.py --tts-train 20000` gives Stage 1 `$DS/latxa_omni_multitask_tts_hf`: +20k train, +300 dev, and `test_tts` (300).
  - `add_tts_rows.py` gives Stage 2 `$DS/latxa70b_answers_short_tts/dataset_snac_tts`: the same TTS rows, plus `instruction=""` on every turn. That fixes the old `USER_PROMPT` mismatch 57365 has.
  - The other rows of both datasets are unchanged.
  - Text-only rows get one silent placeholder clip, so the batch speech merge and ZeRO-2 see the same graph. Dev metric: `tts_wer` (the thinker's copy of the text).
  - Stage 2 SMOKE 57368: COMPLETED. Stage 1 SMOKE 57371: queued, waiting for GPUs.
- **57365 runs to the end** (the user's call). The TTS runs are chained behind it:
  - 57379: Stage 1 on `latxa_omni_multitask_tts_hf`, after 57371 passes and 57365 ends.
  - 57380: Stage 2 on `dataset_snac_tts`, from 57379's best checkpoint. `run_stage2.slurm` now accepts a Stage 1 run directory as `MODEL_PATH` and takes its best checkpoint.
  - 57381: dev eval of 57379's best checkpoint.
- **Demo on hyperion** (`ssh hyperion`, user asudupe), since the H100 node here is full:
  - Code in `~/Latxa-Omni-SNAC`, env `/scratch/asudupe/conda-env/omni-snac` (same pins, minus fairseq's `omegaconf==2.0.6`).
  - Models in `/scratch/asudupe/latxa-omni-snac/{checkpoints,hf_home}`: the Whisper encoder, `stage1-57347-4750`, SNAC, and the 57365 talker once it saves.
  - Launch with `omni_speech/serve/run_gradio_demo_hyperion.slurm`. `hyperion_fix_paths.py` rewrites the copied configs' `speech_encoder` and `talker_base_model`.
- **Written variants of the spoken tasks** (the user found typed translation in the demo doesn't work; 4750 never saw a written user turn):
  - `build_multitask.py`: `chat_text` (a chat conversation with every user turn written, no instruction) and `st_en_text` (the Basque text of an InstructS2S user turn -> its English original, with new `st_en_text` instructions such as "Itzuli testu hau ingelesera.").
  - `--text-chat-train 20000 --text-st-en-train 20000`, 300 dev rows each, and `test_st_en_text` (2720). Drawn last with `random.Random(seed+2)`.
  - Output: `$DS/latxa_omni_multitask_tts_text_hf` (job 57382, 2 min). train 369,862, dev 2,498.
  - Verified: every row of `latxa_omni_multitask_tts_hf` is unchanged in every split; train ids are unique; no text dev/train overlap.
  - Dev metrics: `st_en_text_bleu` and `st_en_text_chrf`, next to the spoken `st_en`. 42 tests pass.
  - The SMOKE set `claude_scratch/smoke_stage1_tts` now alternates tts, chat_text and st_en_text with spoken rows (57371 has not started yet).
  - The chain is resubmitted on it: **57383** (Stage 1, after 57371 passes and 57365 ends), **57384** (Stage 2 on `dataset_snac_tts`), **57385** (dev eval). 57379-57381 are cancelled.
- **Hyperion demo 7874044** (text only, 4750) runs on hyperion-256:7860. Its log has two h11 "Content-Length" errors from serving files; the demo keeps running.

## 2026-11-03 (evening): proper translation data, eu->es, more instructions, Magpie replay

- **Why:** typed translation in the demo was poor, and the InstructS2S st_en pairs are narrow (only chat questions; the Basque is MT of English, then TTS).
- **Latxa-70B translation on hyperion** (`translate_eu_en.py`, `translate_eu_en_hyperion.slurm`; `latxa-txat` env, vLLM 0.11, TP=2, at most 2 shards at once = 4 GPUs):
  - Sources (`prepare_st_en_sources.py`, `$DS/st_en_latxa/sources.jsonl`, 105,356 texts):
    - the composite ASR clips' transcripts (60k train, 300 dev, 3,047 test): real speech for st_en/st_es;
    - 40k EusParallel sentences (human-written Basque news and web text, ≤2 per document): for the typed tasks;
    - FLORES-200 dev/devtest, with human en and es references. FLORES+ on HF is gated (terms not accepted), so I used the public FLORES-200 tarball.
  - Pilot 7874657: 1,000 texts, 24.8 texts/s, all `stop`, fluent; Parliament fragments are translated as fragments.
  - English: array 7874688 (4 shards, about 21 texts/s each). Spanish: 7874926 (`TARGET=es`, writes `es.*.jsonl`).
- **More instructions:** `expand_instructions.py` (job 7874925) has Latxa-70B write paraphrases of the seeds: 40 per task, 150 for asr. **Needs native-speaker review** before it replaces `multitask_instructions.json`. New seeds for `st_es` and `st_es_text`.
- **Magpie text replay:** `$DS/magpie_eu/magpie_eu.jsonl` (HiTZ's Basque Magpie, 931k single-turn rows). `--magpie-train` adds typed rows as task `text_replay`; user ≤150 and answer ≤400 words.
- **`build_multitask.py --st-en-translations $DS/st_en_latxa`:**
  - st_en: real-speech clips with Latxa English, plus `--st-en-instructs2s-train` InstructS2S rows.
  - st_en_text: EusParallel; FLORES dev/devtest as dev/test, with **human** references.
  - st_es and st_es_text: the same for Spanish (`--st-es-train`, `--text-st-es-train`).
  - The InstructS2S test sets are kept as `test_st_en_instructs2s` and `test_st_en_text_instructs2s`.
  - Each language and Magpie has its own generator, so the chat, asr, tts and chat_text rows are unchanged. 43 tests pass.
- Hyperion demos stopped; all 4 GPUs go to translation.
- **English translations done** (7874688: 4 shards of 26,339, about 18.5 min each, about 22 texts/s):
  - All 105,356 finished with `stop`. `load_translations` drops 22 (length ratio).
  - **Latxa-70B on FLORES-200** (eu->en against the human references): dev BLEU 34.8 / chrF 62.2; devtest BLEU 34.7 / chrF 61.9. This is the ceiling for what st_en can learn from these targets.
  - The 57365 epoch-1 checkpoint (`checkpoint-3552`) is copied to hyperion as `stage2-57365-checkpoint-3552`, with paths fixed. No demo is running (the hyperion GPUs are on translation).
- **Instructions generated** (7874925): about 2,000 candidates → 390 kept (40 per task, 150 asr), in `dataset_generation/multitask_instructions_expanded.json`. 12 are flagged in `docs/archive/INSTRUCTIONS_REVIEW.md`. **Waiting for the user's review.**
  - `--instructions-expanded` redraws the non-empty train/dev instructions after the build (`random.Random(seed+6)`). Rows and every test split keep the seed instructions, so test results stay comparable with 57347.
- **Trial build** (`claude_scratch/multitask_trial_hf`; English, Magpie and the unreviewed instructions; no Spanish yet): train 414,862, dev 2,798.
  - The first trial (57386) changed the instructions of `test`, `test_mt` and the InstructS2S st_en test: reusing `--st-en-train` for the Latxa rows changed the base build's shuffle length. The Latxa sizes now have their own flags (`--latxa-st-en-train 40000`, `--latxa-text-st-en-train 30000`).
  - Second trial (57387): the chat, asr, tts and chat_text rows are identical apart from the instruction text, and `test`, `test_asr`, `test_mt`, `test_tts` and the old st_en test are byte-identical to the previous dataset. Every task and source builds a valid prompt with `build_prompt_and_labels`.
- **Spanish translations done** (7874926: 4 shards, 22-24 min each): all 105,356 finished with `stop`; 17 dropped.
  - **Latxa-70B on FLORES-200 eu->es:** dev BLEU 20.8 / chrF 49.1; devtest BLEU 21.5 / chrF 50.2. That is lower than en, as usual for eu->es on FLORES: both references are translations of the same English, so Spanish is a sibling of the Basque, not its source.
  - Hyperion is idle again (0 jobs).
- **Final Stage 1 dataset `$DS/latxa_omni_multitask_v2_hf`** (job 57388; the user chose to drop the 12 flagged instructions, leaving 378):
  - train 449,862: chat 219,862, asr 60k, st_en 45k (40k real speech + 5k InstructS2S), st_en_text 30k, st_es 20k, st_es_text 15k, chat_text 20k, tts 20k, text_replay 20k.
  - dev 3,398 (300 per task, chat 998).
  - Tests: test_st_en 3,046 and test_st_es 3,047 (real speech, Latxa refs); test_st_en_text and test_st_es_text 1,012 (FLORES devtest, human refs); the old ones are unchanged.
  - Verified: the kept rows are identical apart from instruction text; the old test splits are byte-identical; no removed instruction appears; train ids are unique.
  - The SMOKE set (`claude_scratch/smoke_stage1_tts`) has 12 train rows and 1 dev row per task.
  - Chain resubmitted: **57389** (Stage 1, after 57371 passes and 57365 ends), **57390** (Stage 2 on `dataset_snac_tts`), **57391** (dev eval). 57383-57385 are cancelled. 57365 is at step 5112/10656 and should end around 02:20.

## 2026-11-04: early stopping off, Stage 2 and dev eval use the final Stage 1 checkpoint

Dev loss jumps at every new epoch and then falls again, but patience 4 stopped runs inside the jump
(57347: 0.620 at step 4750, 0.640 → 0.626 over the next 4 evals, stopped at 5750). The end of training
gives better results, so:
- `run_stage1_latxa_omni_omnivoice.slurm`: `EARLY_STOPPING_PATIENCE` defaults to 0. Best-dev checkpoints are still saved.
- `run_stage2.slurm`: a Stage 1 run dir now resolves to its final (highest-step) checkpoint, not the best-dev one.
- `stage1_best_dev_eval.slurm`: scores the final checkpoint by default (`final_dev_eval/`); `CHECKPOINT=best` keeps the old behaviour.
- 57389 (patience 4) is restarted at its epoch-1 checkpoint (step ~7029, with optimizer state) with patience 0,
  writing into the same run dir. Stage 2 and the dev eval (now on the v2 dev split; 57391 had defaulted to the
  old dataset) are resubmitted after it.
  Jobs: resume **57392** (`RESUME_FROM=57389/checkpoint-7029`, `--dependency=afterany:57389`), Stage 2 **57393**
  (afterok:57392), dev eval **57394** (afterany:57392). 57390/57391 cancelled; 57389 is cancelled once checkpoint-7029 is saved.

## 2026-11-04: text-forgetting check of the multi-task thinkers

Neither multi-task run had been through the text-forgetting gate (IDEAL_SETUP §5), so the result decides whether
Stage 2 (57393) should use the raw final checkpoint or an α=0.7 merge (SESSION_NOTES §5: base text mean 0.549;
57250 0.507 raw, 0.554 at α=0.7).
- **Text tasks changed:** `text_forgetting_eval.py` now scores EusProficiency, EusTrivia, **EusReading** (352, with the
  passage) and **EusExams-v2** (the four `eu_*` configs pooled, 10,792 questions) instead of Belebele and XNLI-eu.
  So the text means are **not comparable** with SESSION_NOTES §5 (0.549 base, 0.507/0.554 for 57250); base Latxa is
  re-scored in every sweep and is the reference.
- **57396** `forgetting_sweep.slurm` on EJIE, 1 GPU: `57347/checkpoint-4750`, raw and α=0.7, speech dev loss on the
  v2 dev split. Output: `saves/forgetting_sweep/57396/`. (57395 used the old tasks and was cancelled.)
- `57389/checkpoint-7029` (end of epoch 1): the same sweep is submitted by a watcher once the checkpoint is fully
  saved (about 3 h after 57389's step 5050).
- A second watcher cancels 57389 once checkpoint-7029 has both `trainer_state.json` and the DeepSpeed `latest` file
  (plus 3 min), so the resume 57392 starts and Stage 2 57393 follows.
- **EusListening** (HiTZ, gated; 981 multiple-choice questions on 137 recordings of 2–24 min, 3 or 4 options):
  `omni_speech/evaluate/eus_listening_eval.py` + `eus_listening_eval.slurm`.
  - A recording is split into 30 s chunks (the training clip limit), each its own `<speech>` segment: 300 tokens
    per chunk, up to 49 chunks / 14.9k tokens. The checkpoints' `tokenizer_model_max_length` (4096) would cut the
    question off, so the eval lifts it; checked on the 24-min recording (nothing cut, 27.5 GB peak).
  - Score: the letter with the highest first-token probability in the reply. Each question is also scored with no
    audio (`eus_listening_no_audio`) to show how much comes from the recording; chance is ~0.31.
  - Smoke 57397 (8 questions, 57347-4750): 0.25 with audio, 0.50 without; too few to read anything into.
  - Queued by the 7029 watcher after both forgetting sweeps (`afterany:57396:<7029 sweep>`): 57347-4750 and
    57389-7029, raw and α=0.7. Output: `saves/eus_listening/<job>/`.
- **57396 result** (`saves/forgetting_sweep/57396/text`): base Latxa 0.500 mean (EusProficiency 0.436, EusTrivia 0.585,
  EusReading 0.497, EusExams-v2 0.481); 57347-4750 raw 0.370, α=0.7 0.437. The merge costs ASR: dev WER 9.3 → 17.9.
- checkpoint-7029 saved at ~15:35 with `global_step7029`; 57389 cancelled (12 h 57 min), resume **57392** running.
  Forgetting sweep on 7029: **57403**. EusListening: **57404** (`afterany:57396:57403`).
- **57404 EusListening** (35 min): every model is at chance (0.311). 57347-4750 0.325 (α=0.7 0.331), 57389-7029 0.323
  (α=0.7 0.308); the no-audio scores are the same. The answers collapse onto one letter: 57347 picks A 954/981 times,
  57389 picks B 781/981 (gold: A 324, B 311, C 286, D 60). No difference between recordings under and over 6.5 min.
  So the letter-scoring gives no signal for these models yet; a generated free-form answer judged against the
  options, or shorter clips, would be needed.
- **57405** text benchmarks inside the training chat template (`text_forgetting_eval.py --chat`): base Latxa 0.547
  (EusProficiency 0.488, EusTrivia 0.589, EusReading 0.605, EusExams-v2 0.507), against 0.500 with plain prompts.
- **57405 result** (chat template, mean): base 0.547; 57347-4750 0.284 raw / 0.381 α=0.7; 57389-7029 0.273 raw /
  0.329 α=0.7. Base gains 4.7 points in the chat format, while every checkpoint loses points in it. So the drop is not a
  prompt-format artefact: the multiple-choice knowledge is gone, and it gets worse with more training (57389 at
  step 7029 < 57347 at step 4750), even with 23% text-only rows.

## 2026-11-05: Stage 1 with LoRA on the LLM (text-forgetting fix)

The full-FT thinkers lose the text multiple-choice knowledge (base 0.500 plain / 0.547 chat → 57389-7029 0.314 / 0.273),
so Stage 1 now has a LoRA option.
- `stage1.py --lora_r N` (0 = full FT, the default) with `--lora_alpha` / `--lora_dropout`: peft LoRA on every
  `model.layers.*` attention (q/k/v/o) and MLP (gate/up/down) projection. The pattern is anchored, so the Whisper
  encoder's q/k/v projections are never adapted. The speech projector stays fully trainable; embeddings, lm_head and
  the encoder are frozen. r=64: 189,274,112 trainable parameters (full FT 8,051,763,200).
- **Checkpoints are saved merged** (`Stage1Trainer._save` folds each LoRA delta into its weight in fp32, without touching
  the live weights). They have the same 782 keys and config as a full-FT checkpoint, so `text_forgetting_eval.py`,
  `create_model` (dev eval, EusListening) and Stage 2's `speech_generator_type` check work unchanged. Resuming uses
  the DeepSpeed state in `global_step*`, which keeps the adapters.
- `label_names=["labels"]` is now passed to the Trainer: the peft wrapper's `forward(*args, **kwargs)` hid `labels`,
  so eval loss was not computed (smoke 57406 crashed on `metric_for_best_model`).
- `run_stage1_lora.slurm` wraps `run_stage1_latxa_omni_omnivoice.slurm` (same data, `latxa_omni_multitask_v2_hf`,
  and schedule) with `LORA_R` / `LORA_ALPHA` / `LORA_DROPOUT` / `LEARNING_RATE` (default 2e-4). The full-FT script
  takes an optional `RUN_NAME`.
- Tests: `tests/test_stage1_lora.py` (trainable set; the Trainer's merged save loads as `LlamaForCausalLM` with the
  same logits as the LoRA model). Suite: 49 tests OK.
- Smoke **57409** (SMOKE=1, 2 GPUs, base Latxa + new projector, `--save_strategy epoch`): runs, logs eval loss, saves
  merged `checkpoint-1/2`. Loader check **57410** (`forgetting_sweep.slurm` SMOKE on smoke 57406's `checkpoint-2`):
  text eval and speech dev eval both load it. Smoke checkpoints deleted.
- **Incident:** a unit-test run without `HF_HUB_OFFLINE=1` on the login node moved the HF cache's
  `HiTZ/Latxa-Llama-3.1-8B-Instruct` `refs/main` to a newer hub revision that only has tokenizer files, so offline
  jobs could not find `config.json` (57407, 57408 failed). Restored `refs/main` to `1c5b400…`. Always run the tests
  with `HF_HUB_OFFLINE=1`.
- **57411** Stage 1 LoRA run (`run_stage1_lora.slurm`: r=64, alpha=128, dropout 0.05, LR 2e-4, 2 epochs = 14,058 steps,
  4 H100), started 2026-11-05 ~00:50 alongside 57392. About 6.15 s/step (≈ full FT), so it should end around 01:00 on 11-06.
  Step-250 dev loss **1.305** (57389 full FT at step 250 on the same data: 1.534).
- Evals queued `afterok:57411` (no GPU is free before then: 57393 takes 57392's GPUs):
  `forgetting_sweep.slurm` α=0.7 on `checkpoint-7029` (**57412**, comparable with 57389-7029) and `checkpoint-14058`
  (**57413**); chat-template text eval on both (**57414**, `claude_scratch/forgetting_chat.slurm`).

## Latxa-Qwen3.5-4B as a thinker candidate (2026-11-05)

- HiTZ only released Latxa-Qwen3.5 at 2B and 4B. On the model cards the 4B beats Latxa-Llama-3.1-8B-Instruct on 5 of 6
  shared Basque benchmarks. It is a hybrid model (3 Gated DeltaNet linear-attention layers per full-attention layer),
  hidden 2560, 248k vocab, no BOS, thinking on by default.
- New env **omni-qwen** (python 3.10, torch 2.8.0+cu128, transformers 5.18.0, flash-linear-attention 0.5.2, datasets,
  pillow). fla 0.6.0 fails to import on GPU nodes (it needs a newer Triton than torch 2.8's 3.4), so transformers silently used
  the slow PyTorch path in 57415/57416; 0.5.2 imports and runs on an H100. causal-conv1d is not installed: the source build fails and the prebuilt wheels need glibc 2.32 (RHEL 8 has
  2.28), so the short conv uses the PyTorch fallback. fla's Triton kernels need a GPU, so the model only runs on GPU nodes.
- `text_forgetting_eval.py` loads `qwen3_5` checkpoints as text-only `Qwen3_5ForCausalLM` (loads clean, 4.21B params),
  skips BOS when the tokenizer has none and, with `--chat`, uses the tokenizer's template with `enable_thinking=False`.
- `claude_scratch/forgetting_qwen.slurm` runs plain and chat prompts. Smoke **57415** (`LIMIT=20`, after 57411), then
  full **57416** (`afterok:57415`). Compare with base Latxa-8B: 0.500 plain (57396), 0.547 chat (57405).
- **Result 57416** (full, slow PyTorch path; the scores don't depend on the kernel):

  | Model | Prompt | EusProficiency | EusTrivia | EusReading | EusExams-v2 | Mean |
  |---|---|---|---|---|---|---|
  | Latxa-Llama-3.1-8B-Instruct (57396 / 57405) | plain | 0.436 | 0.585 | 0.497 | 0.481 | 0.500 |
  | Latxa-Qwen3.5-4B | plain | 0.482 | 0.589 | 0.659 | 0.528 | **0.565** |
  | Latxa-Llama-3.1-8B-Instruct | chat | 0.488 | 0.589 | 0.605 | 0.507 | 0.547 |
  | Latxa-Qwen3.5-4B | chat | 0.590 | 0.615 | 0.730 | 0.606 | **0.635** |

  The 4B wins on every task: +6.5 points plain, +8.8 chat. Its chat answers in 57416 ran past the end of the turn,
  because the model's generation config has no EOS. `chat_answers` now also stops on the tokenizer's EOS (`<|im_end|>`).

## Qwen3.5 thinker port, Stage 1 (2026-11-05)

Stage 1 now runs with Latxa-Qwen3.5-4B as the thinker, in the **omni-qwen** env. The Llama path in omni-snac
is unchanged (full suite passes in both envs).

- **Base checkpoint:** `omni_speech/model/extract_qwen3_5_text.py` saves the text-only model of HiTZ/Latxa-Qwen3.5-4B
  to `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` (4.21B parameters, `qwen3_5_text`). The vision tower and
  MTP head are dropped. EOS is set to `<|im_end|>` (248046) and `<|endoftext|>`, since the source has no EOS.
- **Model:** `omni_speech/model/language_model/omni_speech_qwen3_5.py` (`OmniSpeechQwen3_5ForCausalLM`, model type
  `omni_speech_qwen3_5`), imported only when transformers has Qwen3.5. Two transformers 5 gotchas:
  - Models are built on the meta device, so the Whisper encoder is attached by `create_model` after loading (cast
    to the model dtype), not in `__init__`.
  - Qwen3.5 weights are saved as `model.language_model.*` and renamed on load, but transformers skips that for
    classes defined outside it unless the class name is registered. Without it every weight stayed random
    (smokes 57432/57433: eval loss 12.9). `tests/test_qwen3_5.py` now loads a checkpoint shaped like the real one.
- **Chat template** `qwen3_5` (ChatML, thinking off): every assistant turn opens with an empty
  `<think>\n\n</think>\n\n`, so the prompt only grows by appending. Answer labels end at `<|im_end|>`. stage1.py
  picks it automatically for a Qwen3.5 model (`--conv-mode` default).
- **LoRA** also targets the Gated DeltaNet projections (`linear_attn.in_proj_qkv|in_proj_z|out_proj`): r=64 gives
  140M trainable parameters.
- **transformers 5 in stage1.py:** `processing_class` instead of `tokenizer`, `warmup_steps=0.01` instead of
  `warmup_ratio`, no `save_safetensors`. Both are chosen by signature, so 4.45 still works.
- **Launcher:** `CONDA_ENV=omni-qwen MODEL_PATH=/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text sbatch
  omni_speech/train/run_stage1_lora.slurm` (the chat template, sdpa and the Qwen class are picked automatically).
- **omni-qwen env:** torch 2.8.0+cu128, transformers 5.18.0, fla 0.5.2, **tilelang 0.1.15**, deepspeed 0.18.9,
  peft 0.21.2, openai-whisper, snac, wandb. fla refuses its gated delta-rule backward on Hopper with Triton 3.4
  (wrong gradients, fla #640) and uses tilelang instead. Checked on an H100 against the PyTorch reference: output and
  q/k/v/g/beta gradients within 0.6% (bf16), job 57431. causal-conv1d still uses the PyTorch fallback (wheels need
  glibc 2.32).
- **Smoke 57434** (`SMOKE=1`, LoRA, 1 GPU, `--save_strategy epoch`): runs, eval loss 2.54, saves the merged
  `checkpoint-1` and the resumable `checkpoint-2`. Only the new projector is reported missing. Text-only dev rows get
  sensible Basque answers; speech rows don't yet, as the projector is untrained.

**Not done yet**
1. **Self-distilled targets in Qwen's style.** The Stage 1 data answers come from Latxa-Llama (70B). Regenerate with
   Latxa-Qwen3.5-4B, or with Latxa-Llama-3.1-70B-Instruct-v2 as a stronger teacher. `generate_latxa_answers.py` needs
   a vLLM that supports Qwen3.5: latxa-txat has 0.11, so a new env.
2. **WiSE-FT merge** (`merge_stage1_with_base.py`, `<ckpt>@<alpha>` in the evals): checkpoint keys are
   `model.language_model.*` while live parameters are `model.*`, so `interpolate_model` needs the renaming. LoRA may
   make merging less necessary.
3. **Stage 2 (talker):** `OmniSpeech2SLlamaForCausalLM` calls `LlamaForCausalLM.forward/generate` directly, and
   `stream_generate` builds a `DynamicCache()` without the config (Qwen3.5 needs linear-attention state).
   `create_model` raises for `s2s` with Qwen. The talker's input projections take the new hidden size (2560).
4. Eval scripts (`stage1_dev_eval`, `eus_listening_eval`, `infer.py`) still default to `--conv-mode llama_3` and the
   omni-snac interpreter.
5. Full Stage 1 run: same data and schedule as 57411 (4 GPUs). 4B with tilelang/fla kernels should be faster per step
   than the 8B; not measured yet.
- **Checks 57435** (1 H100): `tests/test_qwen3_5.py` 6/6 OK on GPU (forward/generate with speech features, merged
  LoRA save → reload with identical logits). `text_forgetting_eval.py` loads the smoke's merged `checkpoint-2`
  through `OmniSpeechQwen3_5ForCausalLM` (only the Whisper weights are unused); `--chat --limit 20` mean 0.625.
  Smoke checkpoints deleted.
- **57436** full Stage 1 LoRA with the Qwen3.5-4B thinker (`run_stage1_lora.slurm`, `CONDA_ENV=omni-qwen`,
  `MODEL_PATH=.../Latxa-Qwen3.5-4B-text`; same data, r=64, alpha 128, LR 2e-4, 2 epochs, 4 GPUs as 57411), queued
  `afterany:57411`. Run name `latxa_omni_stage1_qwen3_5_4b_lora_r64_lr2e-4_57436`.

## Qwen3.5 thinker port, Stage 2 talker (2026-11-05)

Stage 2 now runs on a Qwen3.5 Stage 1 checkpoint in **omni-qwen**. The Llama path in omni-snac is unchanged (the full
suite passes in both envs).

- **Model:** `omni_speech/model/language_model/omni_speech2s_qwen3_5.py` (`OmniSpeech2SQwen3_5ForCausalLM`, model
  type `omni_speech2s_qwen3_5`). It mirrors the Llama S2S class with `Qwen3_5ForCausalLM.forward/generate`, registers
  the `qwen3_5_text` weight renaming under its own class name, and reuses `initialize_speech_generator` and
  `stream_generate`. The talker's `hidden_proj`/`text_proj` take the thinker's hidden size (2560). Under
  transformers 5 the talker (Llama-3.2-1B shape, llama3 rope) is built on the meta device: its rope buffer and norms
  come out right (tested).
- **Shared-file edits (backward-compatible):** `stream_generate` builds `DynamicCache(config=...)` when transformers
  accepts it (needed for the Gated DeltaNet state). `omni_speech/model/__init__.py` also imports the Qwen S2S class
  in its `try` block, so `AutoConfig` knows a Stage 2 Qwen checkpoint. In `builder.create_model`, `s2s` with Qwen
  uses the new class. A talker-only checkpoint now loads its own config when the caller passes none (this was broken
  for Llama too; `load_pretrained_model` already did it).
- **stage2.py:** Qwen is detected from `config.json` and gets `--conv-mode qwen3_5` by default. `processing_class` /
  `warmup_steps` are chosen as in stage1.py. The talker falls back to sdpa when flash-attn is missing (omni-qwen).
  `run_stage2.slurm` takes `CONDA_ENV` (default omni-snac).
- **Launcher:** `CONDA_ENV=omni-qwen MODEL_PATH=<Qwen Stage 1 run or checkpoint> DATASET=... sbatch
  omni_speech/train/run_stage2.slurm`.
- **Tests:** `tests/test_qwen3_5_s2s.py`: Stage 1 → S2S load (every thinker weight, talker init), talker-only and full
  checkpoint round trips (CPU). Talker loss with a frozen and a trained LLM, and `stream_generate` vs `generate` (GPU).
  GPU suite job 57441: omni-qwen 60/60 OK, omni-snac 60 OK (9 skipped).
- **Smoke:** 57437 is a tiny Qwen Stage 1 (`SMOKE=1`, LoRA, `--save_strategy epoch`). 57442 (1 H100) runs Stage 2
  `SMOKE=1` on its `checkpoint-2` with talker init from Llama-3.2-1B-Instruct. Eval loss goes 12.11 → 11.21 and the
  dev audio is written. `checkpoint-1/2` are talker-only (2.2 GB `talker.safetensors` + DeepSpeed state without
  frozen weights). `create_model` reloads `checkpoint-2` (155 talker tensors identical) and speaks a dev reference
  (8.5 s). Resuming from `checkpoint-1` works. Only the talker is reported missing on load. Earlier attempts
  57438/57440 found the two loading bugs above. All smoke checkpoints are deleted.

**Not tested yet with Qwen:** `stream_generate` and `generate` on the real 4B (unit-tested only on a tiny model),
`infer.py` / evaluation scripts / serving (they still default to `llama_3` and omni-snac, and use
`load_pretrained_model`, which only knows the Llama classes), `--tune_llm` (joint Stage 3) on the real model and
multi-GPU Stage 2.
- **57477** replaces 57436 (cancelled): the same Qwen3.5-4B Stage 1 LoRA run on **2 GPUs**, started 2026-11-05 without
  a dependency (gradient accumulation 32, global batch still 64, 14,060 steps). About 17.0 s/step at step 41 → ~66 h
  (57411, 8B on 4 GPUs: 6.15 s/step). Loss 0.93 at step 40 (Qwen tokenizer, not comparable with the Llama run's).
  Per micro-batch the 4B is slower than the 8B (0.53 s vs 0.38 s per GPU).
- Profile **57488** (`claude_scratch/profile_qwen_step.py`, 1 GPU, no DeepSpeed, batch 1, 24 real rows of 256 tokens
  mean): 0.40 s/micro-step with gradient checkpointing (16.7 GiB peak), 0.18 s without (37.9 GiB). GPU kernels
  total only ~0.15 s/micro-step against 0.47 s of CPU time: the step is launch-bound (7.8k small matmuls, LoRA and
  dropout ops), not kernel-bound. The causal-conv1d fallback is ~2% and the fla GDN kernels ~5% of GPU time.
  Likely fixes: drop gradient checkpointing, a larger micro-batch (fewer accumulation steps), more than 2 CPUs per GPU.

## Qwen3.5 Stage 1 on 4 GPUs without gradient checkpointing (2026-11-06)

- 57411 (Llama LoRA) cancelled at epoch 1.68: dev loss 0.737 vs its best 0.723 at checkpoint-7000 (epoch 1.0).
  57477 (Qwen 2 GPUs, step ~1500) and the 57412-57414 evals cancelled with it.
- **57497** `claude_scratch/qwen_stage1_4gpu.slurm`: 1-GPU batching benchmark (`bench_qwen_batching.py`, picks the
  fastest batch without checkpointing whose longest rows peak < 64 GiB), then Stage 1 from scratch with
  `--no_gradient_checkpointing`, that batch size, 6 workers, 8 CPUs/GPU, global batch 64.
  New `stage1.py --no_gradient_checkpointing` and `TRAIN_BATCH_SIZE` override in the launch script.
- **57499** `claude_scratch/gpu_hold.slurm` (`afternotok:57497`, cancelled on request before it ran): would keep 4 GPUs if 57497 failed; run the fix with
  `srun --jobid=57499 --overlap ...`.
- On 57411 checkpoint-7000 (all `after:57497`, so they don't take GPUs before training starts): every multitask v2
  test split, all rows (**57498**, `claude_scratch/stage1_test_eval.slurm`, output `57411/test_eval/`); forgetting
  α=0.7 (**57500**); chat-template text eval (**57501**).
- The six freed GPUs went to another user's 1-GPU array within seconds of the cancel (jobs of ~16 h), so 57497
  waits for GPUs. Lesson: submit the replacement before cancelling.
- 57497 started 08:52 (four 1-GPU placeholders 57537-57540 collected the GPUs, then were cancelled). Benchmark
  (`.slurm/qwen-bench-57497.log`): checkpointing on 0.371 s/row, off 0.189 s/row (41.2 GiB on the longest rows);
  batch 2 OOMs on 5-clip rows, so batch 1 was chosen. Training: 4.44 s/step → ~17.3 h (57477: 17 s/step on 2 GPUs);
  loss 0.93 at step 30, as in 57477. Fallback hold **57543** (`afternotok:57497`); cancel it when 57497 ends well.
- GPUs on this node are not isolated per job (every job sees all 8). The benchmark in 57497 ran with
  `CUDA_VISIBLE_DEVICES=0`, i.e. physical GPU 0, not the job's own: it used up to 72 GiB on a GPU that SLURM gave to
  the 57500 sweep, which crashed with OOM. Fixed in the script (first GPU of the job's own list); sweep resubmitted.
  The benchmark numbers may be slightly off (shared GPU). One 57497 rank peaks at 71.7 GiB (nvidia-smi, reserved
  memory), far above the benchmark's 41 GiB: some rows are longer than the "longest" heuristic found.
- **57501** chat-template text eval, 57411 checkpoint-7000 (LoRA): mean 0.402 (proficiency 0.328, trivia 0.440,
  reading 0.435, exams 0.406). Base Latxa-8B 0.547; full FT 57347-4750 0.284 (α=0.7 0.381), 57389-7029 0.273.
- **57547** sweep, 57411 checkpoint-7000, plain prompts: LoRA 0.381, α=0.7 0.439 (base Latxa-8B 0.500).
- **57498** test splits, 57411 checkpoint-7000 (all rows): ASR WER 7.89 (3,047); st_en BLEU 38.3 / chrF 61.3;
  st_es 39.3 / 64.1; st_en_text (FLORES devtest, 1,012) 30.5 / 58.2 (Latxa-70B teacher 34.7 / 61.9); st_es_text
  18.7 / 47.4 (teacher 21.5 / 50.2); loss chat test 0.585, test_mt 0.545. test_tts loss 0 and WER 0: no text
  target in those rows, so not meaningful. The two instructs2s splits were still running at 13:15.
- 57497 at 13:15: step 2522 (4.30 s/step, ~13.8 h left), dev loss 0.632 at epoch 0.36 (Llama 57411: 0.820 at 0.46).
- 57498 done (5 h): test_st_en_instructs2s BLEU 50.6 / chrF 68.5; test_st_en_text_instructs2s 47.1 / 70.5.
- 57497 at 14:54: step 3627 (4.33 s/step, ~12.5 h left); best dev loss 0.623 at epoch 0.46 (0.629 at 0.50).

## Demos on hyperion (2026-11-06)

- Llama LoRA 57411-7000 + 57393 talker (`talker-57393-3705-on-57411-7000`, talker trained on another thinker),
  Qwen3.5 LoRA 57497-7000 (omni-qwen env copied to `/scratch/asudupe/conda-env/omni-qwen` + gradio 5, ffmpeg via
  `$ROOT/bin`), and the original Qwen3-Omni (`serve/qwen3_omni_demo.py`, 2 GPUs).
- **Multi-turn failure, both thinkers** (replay of a user chat: "Zein da Espainiako presidentea?" → "Eta zenbat
  neurtzen du?" → "Neurtu, ez zenbat urte dituen" → "Ze partidukoa da?"): with spoken follow-ups both models repeat
  their previous answer (Qwen 4×"64 urte ditu"; Llama 2×"51 urte", 2×"Ez dakit"). Each recording alone is
  understood and transcribed correctly; the same chat fully typed is answered well (1.75 m, PSOE). Typed history +
  spoken last turn still repeats. Training follow-ups are unrelated InstructS2S questions (31.5k/36.5k later turns)
  or recall questions ("Zer erantzun didazu aurrekoan?", 1.8k): no spoken follow-up ever depends on the context.
- Workaround: `gradio_demo.py` "Transkribatu lehenik" checkbox (`--transcribe-first` default): a spoken turn is
  transcribed by the same model, then answered as a typed turn. The replayed chat: 1.75 m, PSOE, no repeats.
  Running for Qwen3.5 LoRA on port 7863 inside job 7913969 (srun --overlap; the old server stays on 7861).
- Text history alone does not fix it (Qwen, history as text + current turn audio only: "57 urte" twice, "ez
  futbolari bat" twice). History as text + current turn audio with its transcript on the instruction line works
  (1.75 m, 49 urte, PSOE, PSOE). "Transkribatu lehenik" now does that; restarted on 7863 (step of 7913969).
- Qwen3-Omni demo 7913967 up on hyperion-255:7862 (tunnel only).
- Llama LoRA + talker demo with "Transkribatu lehenik": https://52c876bef934d9e7d1.gradio.live (port 7864, step of
  7913959; the old server and link 1f9e3eb3... stay up in the same job without the option).

## Data v3: spoken follow-ups + paralinguistics (2026-11-07)

- Step 1 (Qwen 57497 final evals): **57586** (`claude_scratch/qwen_stage1_final_evals.slurm`, afterok:57497): best
  checkpoint on the text benchmarks (plain + chat) and every v2 test split; it also cancels the hold 57543.
  `stage1_dev_eval.py` picks the qwen3_5 template for Qwen checkpoints; `stage1_test_eval.slurm` takes `CONDA_ENV`.
  Stage 2 check **57591** (2 GPUs, 400 steps on `dataset_snac_tts`, afterok:57497) to see the Qwen talker train.
- Follow-ups (`dataset_generation/followups/`): `export_sources.py` picks 25,000 train + 500 test first exchanges
  (spoken chat, not chat_mt) with their user voice; `generate_followups.py` (Latxa-70B, hyperion) writes two
  context-dependent follow-up exchanges per seed, of two kinds drawn from why/detail/example/other_entity/clarify/
  simpler/confirm/opinion. Pilot (60 test seeds): 0 unparsable, questions like "Eta arazoak sortzen direnean?",
  "Zuk zein aukeratuko zenuke?", "Ez, nik ikastaro praktikoak esan nahi nuen"; a few "simpler" ones are
  self-contained. `synthesize_followups.py` (OmniVoice, hyperion) speaks them in the seed's voice.
  Hyperion jobs: 7916040 (train, 2 shards), 7916041 (test), 7916045 (TTS, 4 shards, after 7916041 and 7916044).
- Paralinguistics (`dataset_generation/paralinguistics/`): `prepare_clips.py` → 26,382 clips (CREMA-D 7,442,
  RAVDESS 1,440, ESD English 17,500), pYIN pitch, rate, volume; held-out speakers 5,177 clips. 2,199
  (sentence, emotion, intensity) combinations get 4 Latxa-70B replies each (`generate_emotion_replies.py`,
  hyperion 7916044).
- `build_multitask_v3.py`: v2 + follow-up conversations (50 % spoken, 25 % typed history, 25 % typed history +
  transcript hint, as the demo) + paralinguistic rows (emotion 40 %, voice description 25 %, emotion-aware reply
  35 %, half of the replies with the English transcript as the instruction line) + 2,000 neutral Basque
  OmniVoice clips with the emotion instruction. New splits test_followup and test_para. Basque templates and
  instructions are hand-written: need native review.
- **57592** `claude_scratch/qwen_stage1_v3.slurm` (afterany:57497): takes 57497's 4 GPUs as soon as it ends, waits
  for `latxa_omni_multitask_v3_hf/dataset_dict.json`, then trains the Qwen LoRA on v3 with the 57497 recipe.
  `claude_scratch/build_v3_pipeline.sh` (nohup on the login node, log `.slurm/build_v3_pipeline.log`) waits for the
  hyperion jobs, copies their output back, builds v3 in a CPU job and moves it into place. The evals 57586 and the
  Stage 2 check 57591 now also wait for 57592 to start (`after:57592`), so they do not take its GPUs. The hold
  57543 is cancelled (57592 covers a failure of 57497 too).

- 2026-11-07 03:20: the first follow-up speech run (7916045) left 14,446 of 50,664 turns without audio. Its shards sliced pending lists computed at different start times. Fixed by sharding on a crc32 of the wav name; the missing turns are rerunning as 7917447. `build_v3_pipeline.sh` now refuses to build unless no turns are missing.
- 2026-11-07 10:15: Stage 2 talker **57616** on Qwen 57497 checkpoint-13000 (best dev), `dataset_snac_tts`, 3 epochs,
  3 H100 (the only free ones; the A100 partition rejects account `external`), so global batch 120 instead of 128.
  11,859 steps at ~9 s/step, about 30 h. v3 training 57592 started 10:09 (15,542 steps, 4.1 s/step, ~17.5 h).
- 2026-11-07 12:50: **Stage 2 loss logging under transformers 5.** 57616 logs train loss ~120 and eval ~12 because its
  forward takes `**kwargs`. The Trainer then assumes the model normalises over accumulation itself: it does not divide
  by the accumulation steps (10) and multiplies by the GPU count (3). Train is logged x30 and eval x3. Corrected,
  57616 tracks the Llama talker 57365: train 11.5 → 3.99 at epoch 0.26 (Llama 11.48 → 3.97); eval 4.69 at step 500
  and 4.02 at step 1000 (Llama 4.64 and 3.96). Gradients are scaled too: Adam mostly absorbs it, but every step
  clips (norm ~35). `OmniSpeech2SQwen3_5ForCausalLM.accepts_loss_kwargs = False` fixes it for new runs (test in
  `tests/test_qwen3_5_s2s.py`); 57616 keeps the old code until it ends.
- 2026-11-07 13:27: Stage 2 57616 cancelled at step 1,545: it predates the loss-scaling fix 35f1344 (loss x30, every
  step clipped). Restarted as **57634** with the fix, same settings (3 H100, global batch 120). First loss 11.47 at
  step 10 (57616 logged 347, i.e. x30); ~7.2 s/step, about 24 h.
- 2026-11-07 13:31: Qwen 57497 checkpoint-13000 test evals done (57586 + 57617). vs Llama 57411-7000: ASR WER 5.89
  (7.89); st_en BLEU 48.9 (38.3); st_es 53.4 (39.3); FLORES text en 31.4 (30.5), es 20.3 (18.7); st_en_instructs2s
  58.6 (50.6); st_en_text_instructs2s 56.5 (47.1); text benchmarks plain 0.519 (0.381), chat 0.494 (0.402).
- 2026-11-07 16:05: **57645** (`claude_scratch/qwen_stage1_v3_final_evals.slurm`, afterok:57592): v3 best checkpoint on
  the text benchmarks (plain + chat) and every v2 test split at generation batch 1 (as 57497), then the new v3 splits
  test_followup and test_para for both v3 and 57497-13000. Results go to the Drive copy of
  `Latxa-Omni_evals_2026-11-07.xlsx`.

## End-to-end S2S test evals for the slides (2026-11-08)

- New `omni_speech/evaluate/e2e_generate.py` (+ `.slurm`, 4 shards): every user turn of multitask v2 `test` (2,720
  spoken chats, 5,485 answers) through the streaming demo path (`gradio_demo.Assistant`, greedy text, talker temp
  0.7), own answers as history; logs latency to first audio (encoder included) on an H100. `e2e_score.py` (+
  `e2e_score.slurm`, `e2e_judge.slurm`): NeMo conformer ASR → WER/CER against the model's own text (numbers spelled
  out), UTMOS, Latxa-70B judge (fp8, TP 2) with the strict 1–5 IberSPEECH prompt on question text + ASR transcript.
  Tests: `tests/test_e2e_score.py`.
- Outputs in `../Latxa-Omni/saves/e2e_eval/<model>/` (`summary.json`, `results.jsonl`, `wav/`).
- Llama LoRA 57411-7000 + talker 57393-3705 (trained on full-FT thinker 57389, as in the demo):
  checkpoint `$CK/latxa_omni_snac_demo/talker-57393-3705-on-57411-7000`; jobs gen 57665 → score 57666 → judge 57667.
- Qwen3.5 LoRA 57497-13000 + talker 57634 (latest checkpoint when it starts): gen 57668 (afterany:57634) → score
  57669 → judge 57670.
- 2026-11-08 09:40: **57592** (Qwen v3 Stage 1) trained all 15,542 steps (best checkpoint-14750, dev loss 0.580) but ended
  FAILED: bash hit "Stale file handle" re-reading the SLURM script after training. Its evals **57645** were stuck on
  `afterok:57592`; the dependency was removed (`scontrol update JobId=57645 Dependency=`), so they run as queued.
- 2026-11-08 10:00: GPU holds for the 2-GPU e2e judges (`claude_scratch/judge_hold.slurm <job>`: 1 idle GPU, exits
  once the target job's dependency is met). 57684 + 57685 for the Llama judge 57667; 57686 + 57687 for the Qwen
  judge 57670 (start after 57667 ends).

## 2026-11-08: Llama-LoRA e2e results, UTMOS check, old Latxa-Omni on the same test

- Llama-LoRA (57411-7000 + talker 57393-3705), 5,485 answers: judge 3.68, WER 10.82 (10.04 on the 5,377 all-Basque answers, new `basque_only` summary block), UTMOS 3.08, first audio 329 ms median (H100).
- UTMOS falls with answer length (3.75 under 5 s, 2.88 over 20 s). OmniVoice training answers score 3.57; the same audio through SNAC 24 kHz scores 2.59 full-decode and 2.60 streamed (60 answers), so the streaming joins cost nothing and most of the gap is the codec on 16 kHz sources.
- Old IberSPEECH Latxa-3.1-8B-Omni (CTC units + HiFi-GAN antton) on the same test chats: `Latxa-Omni/omni_speech/evaluate/e2e_generate_old.{py,slurm}`, gen 57700, score 57701, judge 57702, out `Latxa-Omni/saves/e2e_eval/old_latxa_omni_iberspeech`. No latency (units decoded after the text). Smoke test UTMOS about 2.2 on 4 long answers.
- Qwen judge holds moved to start after the Qwen generation (57694, 57695 afterany:57668).
- 2026-11-08 19:45: v3 57592 trained all 15,542 steps (ended 07:32; marked FAILED only because the batch script hit
  "Stale file handle" afterwards). Best dev checkpoint-14750. Evals 57645 vs 57497-13000: ASR WER 5.89 (5.89);
  st_en BLEU 46.9 (48.9); st_es 50.9 (53.4); FLORES en 31.0 (31.4), es 20.3 (20.3); st_en_instructs2s 57.7 (58.6);
  text benchmarks plain 0.516 (0.519), chat 0.487 (0.494). New v3 splits: test_followup loss 0.532 (0.606);
  test_para emotion accuracy 0.709 (0.125; `claude_scratch/score_para_emotion.py`, 7 classes). Workbook rebuilt
  with these (`claude_scratch/build_eval_workbook.py`); the Drive connector was unreachable, so not uploaded.
- 2026-11-08 evening: Qwen-LoRA (57497-13000 + talker 57634) e2e: judge 4.37, WER 4.35 (3.73 Basque-only), UTMOS 3.06, first audio 344 ms. The Llama row's talker (57393-3705) was trained on full-FT thinker 57389 and stopped at 1 of 3 epochs; no talker was trained on 57411-7000 (decided not to train one).
- Old Latxa-Omni: part 2 vocoding crashed on a 4-unit answer (now left silent and logged); re-vocoded with relative wav paths, which broke scoring 57701, so vocode now writes absolute paths. Scoring resubmitted as 57744, judge 57745, GPU hold 57746.
- New `e2e_score.py` steps: `utmos_win` (UTMOS on 10 s windows) and `quality` (NISQA on 10 s windows; TitaNet speaker consistency: first vs last 4 s, follow-up vs first answer), run by `e2e_quality.slurm` on all three systems as **57750**.

### 2026-11-08 23:15 — speech quality metrics done (job 57750)

Full test set (5,485 answers). NISQA on 10 s windows at 16 kHz; SECS = TitaNet cosine (intra: first vs last 4 s of answers >= 8 s; turn0: follow-up answer vs the chat's first answer).

| System | UTMOS | UTMOS 10 s win | NISQA | noisiness | discontinuity | coloration | loudness | SECS intra | SECS turn0 |
|---|---|---|---|---|---|---|---|---|---|
| Llama-LoRA + 57393 | 3.08 | 3.30 | 4.76 | 4.44 | 4.71 | 4.44 | 4.58 | 0.726 | 0.902 |
| Qwen-LoRA + 57634 | 3.06 | 3.30 | 4.80 | 4.45 | 4.72 | 4.45 | 4.60 | 0.732 | 0.911 |
| Old Latxa-Omni | 2.27 | 2.64 | 4.37 | 4.05 | 4.31 | 3.87 | 4.17 | 0.860 | 0.970 |

SNAC systems win every quality score; the old system wins voice consistency (HiFi-GAN is conditioned on a fixed speaker embedding, the SNAC talker has no speaker input and drifts within an answer).
- 2026-11-09: hyperion demo **7932224** (hyperion-255:7860, public gradio link): Qwen v3 thinker 57592-14750 + talker
  57634-11859 (`talker-57634-11859-on-57592-14750`). The talker was trained on 57497-13000's hidden states, not v3's.
  `omni_speech/model/` synced to hyperion (omni_speech2s_qwen3_5.py was stale there).
- 2026-11-09: the Qwen + talker demo failed on the first spoken answer: Gradio 5 (omni-qwen env) runs every streamed
  audio chunk through ffmpeg on its own, so the header-then-raw-PCM stream (Gradio 4 style) cannot be decoded.
  `gradio_demo.py` now sends each chunk as a complete WAV under Gradio 5 (empty chunks as None). Relaunched as
  **7932282** (public gradio link); a gradio_client test answered with text and a 24 kHz answer WAV, no tracebacks.
- 2026-11-09: playback was choppy and the text jumpy in 7932282. Probe (`claude_scratch/demo_stream_probe.py`, beside
  the demo on hyperion's A100): the speech itself is fine (the thinker's ASR of the answer audio matches the text
  word for word; the talker works on the v3 thinker) and the text stream never rewrites itself, but audio comes out
  slower than real time (13.1 s in 15.7 s; 7.5 s in 8.6 s) in 0.17-0.34 s pieces. Gradio 5 re-encodes every piece
  as its own AAC segment (gaps at each seam) and each conversion holds up the chat update. Gradio 5 now gets audio
  in segments of at least `--segment-seconds` (2 s). Relaunched as **7932308**.
- 2026-11-09: demo speed: the v3 + talker 57634 benchmark on a local H100 (omni-qwen-cc) gives RTF 0.78 once warm
  (hyperion A100: ~1.2, hence the playback pauses there). At the user's request gradio 6.31.0 (+ mpmath, sniffio)
  was installed into omni-qwen-cc (gradio 5 needs huggingface_hub<2; torch/transformers/hub unchanged).
  `gradio_demo.py` handles Gradio 6 (no Chatbot `type=`); `run_gradio_demo.slurm` takes `CONDA_ENV` and unbuffers
  output. ffmpeg for Gradio: /scratch/andoni.sudupe/bin. Local demo **57817** on nej80nv-01113:7860 with a gradio
  link (`talker-57634-11859-on-57592-14750` in `$CK/latxa_omni_snac_demo`).
- 2026-11-09: audio started 2-3 s after the text (the 2 s first segment). Gradio 5+ now sends a 0.5 s first segment
  (`--first-segment-seconds`), then segments of at least 1.5 s (`--segment-seconds`). Local demo relaunched as **57818**.
- 2026-11-09: hyperion demo 7932308 stopped (the local H100 demo 57818 replaces it).
- 2026-11-16: duplex demo **58450** (port 7862): last Qwen LoRA checkpoint 57592-15542 (v3, end of training) + talker
  57634-11859, checkpoint dir `/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542`
  (/scratch is over quota). Replaces 58447 (57497-13000 + talker 57634-7906, port 7861).
- 2026-11-16: Gradio demo (no barge-in, share link) on the same model, as a step inside duplex job 58450 (all GPUs
  busy; job 58451 cancelled): https://5e2d9846fbda3b2872.gradio.live, log `.slurm/latxa-omni-snac-demo-in58450.log`.
- 2026-11-16: published https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B (public): thinker 57592-15542 at the
  root, talker 57634-11859 in `talker/`, Whisper 54377 in `speech_encoder/`, relative paths + `setup_paths.py`, model
  card and LICENSE (Apache 2.0 + Llama 3.2 for the talker; "Built with Llama" shown, name kept without "Llama" by
  the user's choice). Staging folder: /shared/home/andoni.sudupe/demo_checkpoints/hf_Latxa-Omni-SNAC-Qwen3.5-4B.
