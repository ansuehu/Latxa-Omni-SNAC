# Evaluation guide

This guide covers every evaluation in `omni_speech/evaluate/`. For each one it gives what it measures, the exact command, its inputs and outputs, how long it took on past runs and how to read the numbers. The evaluations fall into four groups: text forgetting of the thinker (`text_forgetting_eval.py`), per-task speech tests of the thinker (`stage1_dev_eval.py`), long-audio listening (`eus_listening_*.py`), and the end-to-end speech chain (`e2e_generate.py` then `e2e_score.py`). A few older scripts from the first Latxa-Omni are kept for reference only. All results so far are in [`../results/EVAL_RESULTS.md`](../results/EVAL_RESULTS.md); this guide explains how they were produced and how to produce new ones. Everything here was checked against the scripts on 2026-12-10. Items that could not be checked are marked **Open question**.

## Contents

1. [Before you start](#1-before-you-start)
2. [Overview: which evaluation answers which question](#2-overview-which-evaluation-answers-which-question)
3. [WiSE-FT merges and `<ckpt>@<alpha>`](#3-wise-ft-merges-and-ckptalpha)
4. [Text forgetting](#4-text-forgetting)
5. [Per-task speech tests (Stage 1)](#5-per-task-speech-tests-stage-1)
6. [EusListening and its baselines](#6-euslistening-and-its-baselines)
7. [End-to-end speech evaluation](#7-end-to-end-speech-evaluation)
8. [Voice check for multi-speaker talkers](#8-voice-check-for-multi-speaker-talkers)
9. [Legacy scripts](#9-legacy-scripts)
10. [One-off evaluations in `claude_scratch/`](#10-one-off-evaluations-in-claude_scratch)
11. [Where past outputs live](#11-where-past-outputs-live)
12. [The evaluation workbook](#12-the-evaluation-workbook)
13. [Checklist: evaluate a new checkpoint end to end](#13-checklist-evaluate-a-new-checkpoint-end-to-end)
14. [Not run yet](#14-not-run-yet)
15. [Open questions](#15-open-questions)

## 1. Before you start

Run everything from the repo root:

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC
export PYTHONPATH=$(pwd)
mkdir -p .slurm
```

The evaluations use six conda environments under `~/.conda/envs` (`/home/andoni.sudupe/.conda/envs`):

| Environment | Used for |
| --- | --- |
| `omni-snac` | Llama checkpoints (transformers 4.45), UTMOS steps, summaries, the cascade baseline. The default of most launchers. |
| `omni-qwen` | Qwen3.5 checkpoints (transformers 5), Qwen3-Omni baseline, `speaker_test.py`. |
| `omni-qwen-cc` | Copy of `omni-qwen` with Gradio 6. Used for the Qwen e2e generation, the Qwen WiSE-FT sweep and Qwen EusListening. |
| `nemo` | The e2e `asr` and `quality` steps (NeMo conformer ASR, TitaNet, NISQA). |
| `latxa-txat` | The e2e `judge` step (vLLM 0.11, Latxa-Llama-3.1-70B). |

Things that trip people up:

- **Several launchers hardcode the Llama setup.** `forgetting_sweep.slurm`, `stage1_dev_eval.slurm`, `stage1_best_dev_eval.slurm` and `eus_listening_cascade.slurm` always use `omni-snac`, and `forgetting_sweep.slurm` always merges toward `HiTZ/Latxa-Llama-3.1-8B-Instruct`. For Qwen, call the Python scripts directly or use the `claude_scratch/` launchers named below.
- **The `--base` default of every script is the Llama base** (`HiTZ/Latxa-Llama-3.1-8B-Instruct`). For a Qwen merge pass `--base /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text`. The only exception is `e2e_generate.py --merge-base`, which defaults to that Qwen path.
- **The chat template is detected automatically** by `stage1_dev_eval.py`, `eus_listening_eval.py`, `e2e_generate.py` and `text_forgetting_eval.py`. You no longer need `--conv-mode qwen3_5` for them.
- **The e2e launchers are tied to one user.** `e2e_generate.slurm`, `e2e_score.slurm`, `e2e_quality.slurm` and `e2e_judge.slurm` `cd` to `/shared/home/andoni.sudupe/Latxa-Omni-SNAC`, use `/home/andoni.sudupe/.conda/envs`, and set `--account=external --partition=gpu-H100`. Edit these lines if you run them from another account.
- **Most launchers set `HF_HUB_OFFLINE=1`.** Models and datasets must already be in the Hugging Face cache. Never run the unit tests without `HF_HUB_OFFLINE=1`: on 2026-11-05 that moved a cached `refs/main` and broke offline jobs (`MULTITASK_LOG.md`).
- **Results are spread over two repos.** Runs were launched from both this repo and `../Latxa-Omni`, each with its own `saves/` and `.slurm/`. See [section 11](#11-where-past-outputs-live).

## 2. Overview: which evaluation answers which question

| Question | Script | Launcher | Typical time |
| --- | --- | --- | --- |
| Did Stage 1 make the LLM forget Basque text knowledge? | `text_forgetting_eval.py` | `forgetting_sweep.slurm` (Llama), `claude_scratch/qwen_wiseft_sweep.slurm` (Qwen) | 45–60 min (Llama, 3 models); 1–4 h (Qwen sweep with speech tests) |
| Does the thinker do each spoken task right (text output)? | `stage1_dev_eval.py` | `stage1_dev_eval.slurm`, `stage1_best_dev_eval.slurm`, `claude_scratch/stage1_test_eval.slurm` | 21 min (dev, 300 rows/task) to 5 h (all v2 test splits) |
| Does it understand long recordings? | `eus_listening_eval.py` | `eus_listening_eval.slurm` | 26–35 min for 4 models |
| What do other systems score on that test? | `eus_listening_cascade.py`, `eus_listening_qwen_omni.py` | `eus_listening_cascade.slurm`, `eus_listening_qwen_omni.slurm` | 10 min (Qwen3-Omni) |
| How good is the whole system, speech in and speech out? | `e2e_generate.py` + `e2e_score.py` | `e2e_generate.slurm` → `e2e_score.slurm` → `e2e_quality.slurm` → `e2e_judge.slurm` | About 5.5 h on 4 H100s, then about 1.5 h of scoring |
| Does each voice of a multi-speaker talker sound right? | `speaker_test.py` | `.slurm/speaker_test.slurm` (git-ignored) | 2–5 min |

Times come from `sacct` on past jobs (named in each section).

## 3. WiSE-FT merges and `<ckpt>@<alpha>`

`merge_stage1_with_base.py` interpolates a Stage 1 checkpoint's LLM weights back toward the base LLM. Every weight present in both models becomes `alpha * stage1 + (1 - alpha) * base`; the speech encoder and projector exist only in Stage 1 and are copied unchanged. α 1 is the checkpoint itself, α 0 is the base LLM.

There are two ways to use it.

**In memory, inside an evaluation.** `text_forgetting_eval.py`, `stage1_dev_eval.py` and `eus_listening_eval.py` accept a model spec `<checkpoint>@<alpha>`. The spec is split at the last `@` (`parse_spec`); the model is loaded and then merged in place toward `--base` (`interpolate_model`). Nothing is written to disk. `e2e_generate.py` uses `--merge-alpha` and `--merge-base` instead, and merges only the thinker; the talker is left as trained.

**On disk.** The CLI writes one checkpoint per α, in the same sharded layout, under `<output-dir>/alpha_<α>`:

```bash
python omni_speech/evaluate/merge_stage1_with_base.py \
    $CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000 \
    --base /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text \
    --alphas 0.5 0.7 --output-dir <dir>
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `stage1` (positional) | required | Weights-only Stage 1 checkpoint directory |
| `--base` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` | Base LLM, a directory or a Hub ID in the local cache (`local_files_only=True`) |
| `--alphas` | required | One or more α values |
| `--output-dir` | required | Parent folder; each α goes to `alpha_<α>/` |

Notes:

- The docstring says each merged checkpoint is about 17 GB; that figure is for the Llama 8B. Use the in-memory path when you can, since `/scratch` has a quota.
- The Qwen3.5 base is a single unsharded `model.safetensors`, and transformers 5 saves Qwen weights as `model.language_model.*`. Both cases are handled (`weight_map`, `param_name`).
- A merge raises an error if any base weight is missing from the model, so a mismatched `--base` fails loudly rather than silently.

**How to read merges.** On 57497 (Qwen v2), α 0.5 is the first thinker within 1.5 points of the base on text (0.620 vs 0.635 chat) but costs about 2 BLEU on speech translation. α 0.7 is the balanced choice: speech is unchanged, text recovers most of the way, and EusListening and the end-to-end judge score are the best so far (`EVAL_RESULTS.md` §1, §4, §5).

## 4. Text forgetting

### What it measures

How much Basque text knowledge the thinker keeps after Stage 1. Only the LLM is used: a Stage 1 checkpoint is loaded as a text model and its speech weights are ignored. Each benchmark is multiple choice, scored zero-shot by the summed log-probability of each answer letter after the prompt (as lm-eval-harness does). Compare models with each other, not with published few-shot numbers.

The four tasks (suite "v2"):

| Task key | Dataset | Split | Notes |
| --- | --- | --- | --- |
| `eus_proficiency` | `HiTZ/EusProficiency` | test | Basque language exam |
| `eus_trivia` | `HiTZ/EusTrivia` | test | General knowledge |
| `eus_reading` | `HiTZ/EusReading` | test | Reading comprehension; the passage is in the prompt |
| `eus_exams` | `HiTZ/EusExams-v2`, configs `eu_council`, `eu_government`, `eu_health`, `eu_university` | test | Pooled into one score |

The prompt is `Galdera: …`, then `A: …` to `D: …`, then `Erantzuna:`, and the choices are ` A`, ` B`, and so on. With `--chat`, the same text goes inside the training chat template, after the instruction `Erantzun galderari aukeraren letrarekin soilik.`, and the choices are the bare letters. The template is `llama_3` when the model loads as `LlamaForCausalLM`, otherwise `qwen3_5`.

Before 2026-11-04 the suite used Belebele-eu and XNLI-eu instead of EusReading and EusExams ("suite v1"). Means from the two suites are not comparable (`MULTITASK_LOG.md`, 2026-11-04).

After scoring, the script also answers 8 fixed Basque chat prompts greedily (`CHAT_PROMPTS`) and saves them, so you can read the answer style.

### Command

```bash
python omni_speech/evaluate/text_forgetting_eval.py <model> [<model>@<alpha> ...] \
    --output-dir <dir> [--chat] [--base <base LLM>] [--tasks ...] [--limit N] [--max_new_tokens 256]
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `models` (positional) | required | Checkpoint directories or Hub IDs; `<checkpoint>@<alpha>` merges toward `--base` |
| `--base` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` | Base for the merges |
| `--output-dir` | required | Output folder |
| `--tasks` | all four | Subset of `eus_proficiency eus_trivia eus_reading eus_exams` |
| `--limit` | none | First N examples per task (smoke tests) |
| `--chat` | off | Wrap each question in the training chat template |
| `--max_new_tokens` | 256 | Length of the 8 sample chat answers |

Model loading by `model_type` in `config.json`: `omni_speech_qwen3_5` loads with `OmniSpeechQwen3_5ForCausalLM` (Whisper is not loaded), `qwen3_5` or `qwen3_5_text` with `Qwen3_5ForCausalLM`, anything else with `LlamaForCausalLM`. Qwen models need the `omni-qwen` or `omni-qwen-cc` environment.

### Launchers

**Llama: `forgetting_sweep.slurm`.** One GPU, 1 day limit, `omni-snac`. It text-evaluates the base, the checkpoint and the checkpoint at each α (plain prompts only), then runs `stage1_dev_eval.py` on the dev split for the checkpoint and each α.

```bash
CHECKPOINT=$CK/latxa_omni_instructs2s_stage1/57411/checkpoint-7000 ALPHAS="0.7" \
DATASET=/scratch/andoni.sudupe/datasets/latxa_omni_multitask_v2_hf \
sbatch omni_speech/evaluate/forgetting_sweep.slurm
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHECKPOINT` | required | Stage 1 checkpoint |
| `ALPHAS` | `0 0.3 0.5 0.7 0.85` | Merge weights |
| `DATASET` | `${WORK_DIR:-/scratch/$USER}/datasets/latxa_omni_stage1_omnivoice_cv_mt_hf` | Dataset for the speech dev loss. This default is an old dataset: pass the v2 or v3 dataset. |
| `SMOKE=1` | off | α 0.5 only, 20 examples per task, 8 dev rows |

Output: `saves/forgetting_sweep/<jobid>/run.txt`, `text/` and `speech/`. Past runs took 44–49 min (57396, 57403, 57547).

**Qwen: `claude_scratch/qwen_wiseft_sweep.slurm`** (git-ignored, but it is the one that produced the Qwen merge results). `omni-qwen-cc`, base `Latxa-Qwen3.5-4B-text`. It runs the text benchmarks plain and chat for each α, then `stage1_dev_eval.py` on `test`, `test_asr`, `test_st_en` and `test_st_es` of the v2 dataset with `GEN` (default 500) generated rows per split at generation batch 16.

```bash
CHECKPOINT=$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000 ALPHAS="0.5 0.7 0.85" \
sbatch claude_scratch/qwen_wiseft_sweep.slurm
```

Output: `saves/forgetting_qwen/<jobid>/{run.txt,text_plain,text_chat,speech/<split>}`. Job 58126 (3 α) took 4 h 18 min; 58125 (1 α) took 1 h 8 min. The unmerged checkpoint is scored in the speech part only, so take its text numbers from its own run.

**Other `claude_scratch/` launchers.** `forgetting_qwen.slurm` (plain and chat for `MODELS`, default `HiTZ/Latxa-Qwen3.5-4B`, output `saves/forgetting_qwen/<jobid>/{plain,chat}`), and `forgetting_chat.slurm` (chat prompts for `CHECKPOINTS`, Llama, output `saves/forgetting_chat/<jobid>`).

### Outputs

| File | Content |
| --- | --- |
| `<output-dir>/summary.jsonl` | One line per model, appended: `model`, `alpha`, `prompt` (`plain` or `chat`), one accuracy per task, `mean` |
| `<output-dir>/<name>.chat.jsonl` | The 8 sample chat answers (`prompt`, `answer`). `<name>` is the last two path parts joined by `_`, plus `_alpha<α>` |

### How to read the numbers

- Each task score is accuracy (0–1). `mean` is the unweighted mean of the tasks, so EusExams (10,792 questions) counts as much as EusReading (352).
- Compare only within the same suite and the same prompt style. The base model is re-scored in each sweep as the reference.
- The gate from `IDEAL_SETUP.md` is "within 1–2 points of base". Current references (chat / plain): Latxa-Llama-3.1-8B 0.547 / 0.500, Latxa-Qwen3.5-4B 0.635 / 0.565.
- Base models score higher with chat prompts, Stage 1 checkpoints lower. A checkpoint that loses points in both styles has really lost the knowledge; it is not a prompt artefact (`MULTITASK_LOG.md`, 57405).
- Read the `.chat.jsonl` answers too: style drift (Markdown, English, run-on answers) shows there before it shows in the score.

## 5. Per-task speech tests (Stage 1)

### What it measures

Whether the thinker does each spoken task right, judged on its text output only (no talker). It uses the same dataset class, loss and generation prompt as the in-training evaluation of `omni_speech/train/stage1.py`, so the numbers are comparable with W&B.

For each checkpoint it computes the teacher-forced loss on every row, then generates greedy answers for up to `--num_generation_samples` rows per task and scores them per task with `omni_speech/train/dev_metrics.py`.

### Command

```bash
python omni_speech/evaluate/stage1_dev_eval.py <checkpoint> [<checkpoint>@<alpha> ...] \
    --dataset /scratch/andoni.sudupe/datasets/latxa_omni_multitask_v2_hf --split test_asr \
    --num_generation_samples 100000 --output-dir <dir>
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `checkpoints` (positional) | required | Checkpoint directories; `<checkpoint>@<alpha>` merges toward `--base` |
| `--base` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` | Base for the merges |
| `--dataset` | `saves/latxa_omni_stage1_omnivoice_hf` | A `load_from_disk` dataset. The default is an old path; always pass one. |
| `--output-dir` | required | Output folder |
| `--split` | none | Evaluate this whole split. Without it, a dev subset of `test` is drawn (next two flags). |
| `--dev_size` | 1000 | Dev subset size when `--split` is not given |
| `--dev_seed` | 3407 | Seed of that subset |
| `--conv-mode` | auto | `qwen3_5` for a Qwen3.5 model, else `llama_3` |
| `--input_type` | `mel` | `mel` or `raw` |
| `--mel_size` | 128 | Mel bins |
| `--num_generation_samples` | 32 | Rows generated per task; pass a large number (the scratch launcher uses 100000) for every row |
| `--max_new_tokens` | 256 | Generation length |
| `--generation_batch_size` | 1 | Rows generated together. 16 is about 2.5–3× faster, but greedy outputs can differ slightly from batch 1, so compare runs at the same batch size. |

### Metrics

`summary.jsonl` gets one line per checkpoint with:

| Key | Meaning |
| --- | --- |
| `dev_loss` | Token-weighted cross-entropy of the reference answers |
| `dev_perplexity` | `exp(dev_loss)` |
| `eval_loss` | Mean of the per-conversation losses, as the Trainer reports `eval_loss`. `EVAL_RESULTS.md` reports this one. |
| `dev_tokens` | Answer tokens scored |
| `<task>_eval_loss` | Per-task `eval_loss`, only when the split has more than one task |
| `asr_wer`, `tts_wer` | Word error rate in percent, after lowercasing and removing punctuation and symbols. For `tts` the thinker only copies the given text, so it is a sanity check. |
| `st_en_bleu`, `st_en_chrf`, `st_es_*`, `st_en_text_*`, `st_es_text_*` | Corpus BLEU (13a tokenisation, no smoothing) and chrF2 (character 6-grams, β 2). They match sacrebleu 2.5.1 on a check set but are a dependency-free reimplementation. |
| `generated` | Rows generated per task |

The chat, follow-up and emotion tasks get no generation metric. Emotion accuracy on `test_para` is computed afterwards from the generations with `claude_scratch/score_para_emotion.py`: it looks for one Basque emotion word (for example `haserre`, `trist`, `beldur`) in the reference and in the prediction and counts a match; references with no or several emotion words are skipped (153 in the v3 test).

```bash
python claude_scratch/score_para_emotion.py \
    $CK/latxa_omni_instructs2s_stage1/57592/test_eval/checkpoint-14750/test_para/*.generations.jsonl
```

`<name>.generations.jsonl` holds every generated row (`task`, `reference`, `prediction`, …).

### Test splits

The v2 dataset (`latxa_omni_multitask_v2_hf`) has these held-out splits; v3 (`latxa_omni_multitask_v3_hf`) adds the last two.

| Split | Task | Reported metric |
| --- | --- | --- |
| `test` | Spoken chat (2,720 chats) | `eval_loss` |
| `test_mt` | Templated multi-turn | `eval_loss` |
| `test_asr` | ASR on real speech (3,047 clips: Common Voice, Parliament, OpenSLR) | `asr_wer` |
| `test_st_en`, `test_st_es` | Speech translation of real speech, Latxa-70B references | BLEU / chrF |
| `test_st_en_text`, `test_st_es_text` | Written Basque to en/es, FLORES-200 devtest (1,012), human references | BLEU / chrF |
| `test_st_en_instructs2s`, `test_st_en_text_instructs2s` | The older InstructS2S translation sets | BLEU / chrF |
| `test_tts` | Repeat a text verbatim | `tts_wer` (should be 0) |
| `test_followup` (v3) | 496 two-turn spoken follow-ups | `eval_loss` |
| `test_para` (v3) | 4,981 emotional clips (CREMA-D, ESD, RAVDESS) | emotion accuracy (script above) |

Reference points for translation: Latxa-70B itself, the source of the targets, scores BLEU 34.7 / chrF 61.9 on FLORES devtest eu→en and 21.5 / 50.2 eu→es.

### Launchers

**`stage1_dev_eval.slurm`** passes its first argument as `--output-dir` and the rest straight to the script. One GPU, 6 h, always `omni-snac`, so Llama only:

```bash
sbatch omni_speech/evaluate/stage1_dev_eval.slurm <output_dir> <checkpoint> \
    --dataset /scratch/andoni.sudupe/datasets/latxa_omni_multitask_v2_hf --split test_asr
```

**`stage1_best_dev_eval.slurm`** scores one checkpoint of a run on the whole `dev` split with up to N generated rows per task (default 300). By default it takes the final (highest-step) checkpoint and writes to `<run_dir>/final_dev_eval/`; `CHECKPOINT=best` takes `best_model_checkpoint` from the newest `trainer_state.json` and writes to `<run_dir>/best_dev_eval/`. Its `DATASET` default is the old v1 `latxa_omni_multitask_hf`, so pass the right one. Also `omni-snac` only.

```bash
DATASET=/scratch/andoni.sudupe/datasets/latxa_omni_multitask_v2_hf \
sbatch --dependency=afterany:<train job> omni_speech/evaluate/stage1_best_dev_eval.slurm <run_dir> 300
```

Job 57357 (57347, v1 dev, 300 rows per task) took 21 min.

**`claude_scratch/stage1_test_eval.slurm`** is what produced every test-split result in `EVAL_RESULTS.md` §2–3. It loops over `SPLITS` and generates every row:

```bash
CHECKPOINT=$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000 CONDA_ENV=omni-qwen-cc \
sbatch claude_scratch/stage1_test_eval.slurm

# The v3 splits
CHECKPOINT=<ckpt> CONDA_ENV=omni-qwen-cc SPLITS="test_followup test_para" \
DATASET=/scratch/andoni.sudupe/datasets/latxa_omni_multitask_v3_hf sbatch claude_scratch/stage1_test_eval.slurm
```

| Variable | Default |
| --- | --- |
| `CHECKPOINT` | required |
| `CONDA_ENV` | `omni-snac` |
| `DATASET` | `/scratch/andoni.sudupe/datasets/latxa_omni_multitask_v2_hf` |
| `SPLITS` | the ten v2 test splits |
| `GENERATION_BATCH_SIZE` | 1 |

Output: `<checkpoint's run dir>/test_eval/<checkpoint name>/<split>/{summary.jsonl,*.generations.jsonl}`, for example `$CK/latxa_omni_instructs2s_stage1/57592/test_eval/checkpoint-14750/`. All ten v2 splits for the Llama 57411 took about 5 h (57498). `claude_scratch/qwen_stage1_final_evals.slurm` and `qwen_stage1_v3_final_evals.slurm` chain the text benchmarks and these splits after a training job; the v3 one (57645: text plain and chat, ten v2 splits, two v3 splits for two checkpoints) took 9 h 57 min.

### How to read the numbers

- Losses are comparable only between runs on the same split and the same tokenizer. A Qwen loss and a Llama loss are not directly comparable (different tokenizers), although `EVAL_RESULTS.md` shows them side by side.
- On the full splits, Qwen 57497 beats Llama 57411 on every task (ASR WER 5.89 vs 7.89). v3 57592 is within noise of 57497 on the v2 splits.
- Dev runs with 8 or 16 generated rows per task are only a quick check: on 57347 an 8-row check gave WER 4.7, the 300-row run 9.37.

## 6. EusListening and its baselines

### What it measures

Whether the model understands long recordings. [HiTZ/EusListening](https://huggingface.co/datasets/HiTZ/EusListening) (gated) has listening-comprehension questions about Basque recordings of several minutes, as multiple choice with 3 or 4 options. Every question is also asked without the audio; a model that scores the same without it is answering from general knowledge.

The repo uses a de-duplicated question file, `saves/eus_listening/entzumena_dedup.jsonl` (882 questions). The original has 981 questions (137 recordings). Audio paths are resolved against the local Hugging Face snapshot of the dataset.

### `eus_listening_eval.py` (our checkpoints)

The recording is cut into 30 s chunks (the training clip limit), each its own `<speech>` segment, in order: 300 speech tokens per chunk, up to 49 chunks. The prompt is the instruction `Entzun audioa eta erantzun galderari aukeraren letrarekin soilik.`, the speech, the question and options. The answer is the option letter with the highest logit as the first token of the reply. The script lifts `tokenizer_model_max_length` (4096 in training) so long recordings do not cut the question off. The 24-min recording peaks at 27.5 GB.

```bash
python omni_speech/evaluate/eus_listening_eval.py <ckpt> <ckpt>@0.7 \
    --base /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text --output-dir <dir>
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `checkpoints` (positional) | required | Stage 1 checkpoints, optionally `@<alpha>` |
| `--base` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` | Base for merges |
| `--output-dir` | required | |
| `--conv-mode` | auto | `qwen3_5` or `llama_3` from the model type |
| `--data` | `saves/eus_listening/entzumena_dedup.jsonl` | Question file; pass an empty string for the original 981 |
| `--mel_size` | 128 | |
| `--limit` | none | First N questions |

Launcher (one GPU, 12 h). It evaluates each checkpoint raw and at each α:

```bash
# Qwen3.5
CONDA_ENV=omni-qwen-cc BASE=/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text \
CHECKPOINTS="$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000" ALPHAS="0.7" \
sbatch omni_speech/evaluate/eus_listening_eval.slurm
```

| Variable | Default |
| --- | --- |
| `CHECKPOINTS` | required (space-separated) |
| `ALPHAS` | `0.7` |
| `BASE` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` |
| `CONDA_ENV` | `omni-snac` |
| `SMOKE=1` | First 8 questions, raw checkpoints only |

Output: `saves/eus_listening/<jobid>/run.txt`, `summary.jsonl` (`eus_listening`, `eus_listening_no_audio`, `chance`, and one accuracy per source: `eus_listening_atalak`, `eus_listening_atarikoa`, `eus_listening_euskaljakintza`) and `<name>.predictions.jsonl`. 58119 (four Qwen specs) took 26 min; 57404 (four Llama specs, 981 questions) took 35 min.

### `eus_listening_cascade.py` (ASR → text LLM)

Transcribes each recording with `HiTZ/whisper-large-v3-eu` (30 s chunks, batch 16) and asks a text LLM the question with the transcript, through the model's own chat template. Same letter scoring; every question is also asked without the transcript. Transcripts are cached in `--transcripts` and appended as they finish, so a rerun resumes. Runs in either environment.

```bash
python omni_speech/evaluate/eus_listening_cascade.py [model ...] --output-dir <dir>
```

| Flag | Default |
| --- | --- |
| `models` (positional) | `HiTZ/Latxa-Llama-3.1-8B-Instruct HiTZ/Latxa-Llama-3.1-70B-Instruct` |
| `--asr` | `HiTZ/whisper-large-v3-eu` |
| `--transcripts` | `saves/eus_listening/transcripts_whisper-large-v3-eu.jsonl` (exists) |
| `--data` | `saves/eus_listening/entzumena_dedup.jsonl` |
| `--output-dir` | required |
| `--limit` | none |

The launcher asks for 2 GPUs (for the 70B, `device_map="auto"`) and always uses `omni-snac`. Its comment says "two A100s", and the only past run (`cascade_7898443`) has a hyperion job id.

```bash
sbatch omni_speech/evaluate/eus_listening_cascade.slurm        # SMOKE=1 sbatch --gres=gpu:1 ... for 8 questions, 8B only
```

Output: `saves/eus_listening/cascade_<jobid>/summary.jsonl` (keys `eus_listening_transcript`, `eus_listening_no_transcript`, plus `predicted_letters` and `top_tokens` to spot letter collapse) and `<model>.predictions.jsonl`.

**The cascade with base Latxa-Qwen3.5-4B has not been run.** It should work by passing the model as a positional argument in a transformers 5 environment, for example `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text`. Two things to check first: the launcher hardcodes `omni-snac` (transformers 4.45, no Qwen3.5), and `apply_chat_template` is called without `enable_thinking=False`, so the Qwen template may open a thinking block. **Open question:** whether the letters are then still the first reply token.

### `eus_listening_qwen_omni.py` (Qwen3-Omni-30B-A3B)

Gives the whole recording as one audio input (no chunking), with the same instruction and letter scoring, through `model.thinker`. Uses an audio-only processor, because the image and video parts need torchvision, which `omni-qwen` lacks. Always `omni-qwen`.

| Flag | Default |
| --- | --- |
| `--model` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| `--data` | `saves/eus_listening/entzumena_dedup.jsonl` |
| `--output-dir` | required |
| `--attn` | `sdpa` |
| `--limit` | none |
| `--longest-first` | off; sorts the largest recordings first (memory peak first, for smoke tests) |

```bash
sbatch omni_speech/evaluate/eus_listening_qwen_omni.slurm     # 1 GPU, 128 GB; SMOKE=1 for 8 questions on the longest recordings
```

Output: `saves/eus_listening/qwen3omni_<jobid>/predictions.jsonl` (appended per question) and `summary.json`. Job 57430 took 10 min.

### How to read the numbers

- Chance is about 0.31 (mean of 1/number of options).
- Look at the gain from audio (`eus_listening` minus `eus_listening_no_audio`), not only the accuracy. The old Llama thinkers were at chance with and without audio, and collapsed onto one letter.
- Current results (882 questions): cascade Whisper-eu → Latxa-70B 0.781, 57497 α 0.7 0.629, cascade → Latxa-8B 0.568, 57497 0.559, 57592 0.482, Qwen3-Omni 0.451. v3 lost much of the gain (+0.04 vs +0.12).
- The 57404 Llama rows used the 981-question set and are not directly comparable.

## 7. End-to-end speech evaluation

The whole system as a user meets it: a spoken question in, a spoken answer out, through the same streaming code as the Gradio demo. It runs in four steps, each with its own launcher:

```
e2e_generate.slurm  ─►  e2e_score.slurm  ─►  e2e_quality.slurm  ─►  e2e_judge.slurm
(4 GPU array, ~5.5 h)   asr, utmos, summary  utmos_win, quality,    judge, summary
                        (~20 min)            summary (~50 min/dir)  (2 GPUs, ~10 min)
```

`e2e_judge` reads the ASR transcripts, so it must come after `e2e_score`. `e2e_quality` is independent of the other two scoring steps. Each step writes its own `<out-dir>/<step>.jsonl` and skips answers already scored, so every step can be rerun after a crash. `summary` merges whatever steps exist; you can run it at any time.

### 7.1 `e2e_generate.py`

Runs every user turn of a dataset split through `gradio_demo.Assistant.stream`, the demo's streaming path. Later turns of a chat see the model's own earlier answers, as in the demo. By default this is the v2 `test` split: 2,720 spoken chats, 5,485 answers (2,720 first turns, 2,765 follow-ups). Text is greedy; the talker samples at temperature 0.7. Before the first chat it runs one warm-up answer, so the first latency is not an outlier.

Latency is measured with `torch.cuda.synchronize()` around the encoder and the stream:

- `encode_s`: Whisper encoder and projector for this turn.
- `first_text_s`, `first_audio_s`: `encode_s` plus the time to the first text token or first audio chunk. This is the time from the end of the user's speech.
- `total_s`: `encode_s` plus the whole stream.

```bash
python omni_speech/evaluate/e2e_generate.py --model-path <stage 2 ckpt> --out-dir <dir> \
    [--num-shards 4 --shard 0] [--limit N]
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model-path` | required | Stage 2 checkpoint (talker-only or full) |
| `--out-dir` | required | Output folder |
| `--dataset` | `/scratch/andoni.sudupe/datasets/latxa_omni_multitask_v2_hf` | |
| `--split` | `test` | |
| `--num-shards`, `--shard` | 1, 0 | Takes every `num-shards`-th chat starting at `shard` |
| `--limit` | none | First N chats of the shard (smoke test) |
| `--parts`, `--part` | 1, 0 | Split a shard further; used by helper processes |
| `--reverse` | off | Go through the part backwards and re-read finished chats before each one (a helper next to a running shard) |
| `--conv-mode` | auto | From the checkpoint config |
| `--legacy-prompt` | off | Old fixed prompt for pre-multi-task models |
| `--mel_size` | 128 | |
| `--max_new_tokens` | 512 | Text tokens per answer |
| `--max_units` | 4096 | Talker tokens per answer (about 50 s) |
| `--chunk-frames` | 4 | SNAC frames per streamed audio chunk |
| `--first-chunk-frames` | 2 | Frames in the first chunk |
| `--merge-alpha` | none | WiSE-FT the thinker toward `--merge-base`; the talker is untouched |
| `--merge-base` | `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` | |
| `--fast-talker` | off | CUDA-graph talker decoding; no speedup measured, keep off |
| `--temperature` | 0.0 | LLM temperature (0 = greedy) |
| `--top_p` | 1.0 | |
| `--talker_temperature` | 0.7 | |
| `--speaker` | first in `talker_speakers` | Voice of a multi-speaker talker (uncommitted code) |

Outputs in `<out-dir>`:

| File | Content |
| --- | --- |
| `generations.shard<NN>[.part<p>of<P>[r]].jsonl` | One line per answer: `id`, `turn`, `last_turn`, `question` (reference text of the spoken question), `instruction`, `reference` (dataset answer), `history`, `prediction` (model text), `prediction_wav`, `audio_s`, `encode_s`, `first_text_s`, `first_audio_s`, `total_s` |
| `wav/<id>-<turn>.wav` | The answer audio, 24 kHz |
| `model_path.txt` | Written by the launcher |

Resuming: a chat counts as finished when any shard file has its `last_turn` row. A chat cut by a killed run is redone from its first turn, and the scorer keeps the last copy of each turn.

### 7.2 `e2e_generate.slurm`

A 4-task array (`--array=0-3%4`), one H100 per task, 2-day limit.

```bash
MODEL_PATH=$CK/latxa_omni_snac_stage2/57634/checkpoint-11859 CONDA_ENV=omni-qwen-cc \
OUT_DIR=/shared/home/andoni.sudupe/Latxa-Omni/saves/e2e_eval/<name> \
sbatch omni_speech/evaluate/e2e_generate.slurm
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_PATH` | required | A checkpoint, or a run folder (then its highest `checkpoint-*`, picked when the task starts) |
| `OUT_DIR` | required | The script fails under `set -u` if it is unset |
| `CONDA_ENV` | `omni-snac` | `omni-qwen-cc` for Qwen |
| `PER_GPU` | 1 | Processes per GPU. 3 gives about 2× throughput (one uses about 13 GB) but slows each other down, so latency and RTF are then **not comparable**. The α 0.7 and v3 runs used this. |
| `LIMIT` | none | `--limit` per shard, for a smoke test |
| `GEN_ARGS` | none | Extra flags, for example `"--merge-alpha 0.7"` or `"--speaker antton"` |

To resubmit after a timeout, run the same command: finished chats are skipped. Past runs took 5 h 5 min to 5 h 36 min per task (57665, 57668).

`claude_scratch/e2e_helper_watch.sh <array job> <out dir> <model> [env] [tasks...]` starts two backward helper processes per running task on the task's own GPU (`srun --overlap`) and cancels a task once its shard has 680 finished chats. It was used for the v3 run (the `part0of2r` files). It assumes 4 shards.

To pair a talker with a thinker it was not trained on, make a "bundle" folder: symlink the talker checkpoint's `talker.safetensors`, `chat_template.jinja`, `tokenizer.json` and `tokenizer_config.json`, and copy its `config.json` with `talker_base_model` set to the other Stage 1 checkpoint. Examples are in `$CK/latxa_omni_snac_demo/` (for example `talker-57634-11859-on-57592-14750`).

### 7.3 `e2e_score.py` steps

```bash
python omni_speech/evaluate/e2e_score.py <step> --out-dir <dir> [<dir> ...]
```

| Flag | Default | Used by |
| --- | --- | --- |
| `step` | required: `asr`, `utmos`, `utmos_win`, `quality`, `judge`, `summary` | |
| `--out-dir` | required, one or more | all |
| `--judge-model` | `/scratch/andoni.sudupe/models/Latxa-Llama-3.1-70B-Instruct` | judge |
| `--tp` | 2 | judge (tensor parallel) |
| `--quantization` | `fp8` | judge |

| Step | Environment | What it does | Writes |
| --- | --- | --- | --- |
| `asr` | `nemo` | Transcribes each answer with `HiTZ/stt_eu_conformer_transducer_large_v2` (NeMo RNN-T, from the HF cache). Answers are sorted by length and batched (up to 32, fewer for long clips). The reference is the model's own text with numbers spelled out (`basque_numbers.spell_numbers` from `$LATXA_OMNI_DIR/dataset_generation/omnivoice`); both sides are lowercased and stripped of punctuation. Answers of 0.1 s or less get an empty transcript. | `asr.jsonl`: `asr`, `ref`, `hyp`, `ref_words`, `word_errors`, `ref_chars`, `char_errors` |
| `utmos` | `omni-snac` | UTMOS (`utmos22_strong`, SpeechMOS v1.2.0 from `~/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0`) on the whole answer at 16 kHz | `utmos.jsonl`: `utmos` |
| `utmos_win` | `omni-snac` | The same UTMOS averaged over 10 s windows (a last window only if at least 3 s; a clip under 10 s is one window) | `utmos_win.jsonl`: `utmos_win` |
| `quality` | `nemo` | NISQA (torchmetrics) averaged over the same 10 s windows: overall plus noisiness, discontinuity, coloration, loudness. Speaker consistency with NeMo TitaNet (`nvidia/speakerverification_en_titanet_large`): `secs_intra` is the cosine of the first and last 4 s of answers of at least 8 s; `secs_turn0` is the cosine of a follow-up answer and the chat's first answer. Answers of 0.5 s or less are skipped. | `quality.jsonl` |
| `judge` | `latxa-txat` | Latxa-Llama-3.1-70B-Instruct through vLLM (fp8, TP 2, `max_model_len` 8192, temperature 0, 32 tokens) rates each answer's ASR transcript. Only answers with an ASR row are judged. | `judge.jsonl`: `judge`, `judge_raw` |
| `summary` | any (the launchers use `omni-snac`) | Merges all step files into the generations | `results.jsonl` (every answer with all fields) and `summary.json` |

**The judge rubric** (`JUDGE_PROMPT`, the IberSPEECH Latxa-Omni protocol, in English): the judge is told the models are Basque speech assistants and that both sides were transcribed by ASR. It rates the response for helpfulness, relevance, fluency and suitability for speech interaction, and is told to be extremely critical: penalise factual errors and scientific misconceptions heavily (score 1 or 2 even with perfect grammar), look for hallucinations and contradictions, and check terminology. It gives one score from 1 to 5 as `{score: ...}`, with no explanation. Follow-up turns get the earlier turns (question and the model's text answer) as context, with "rate only the last response". The question shown is the dataset text of the spoken question, not an ASR transcript of it. `parse_score` takes the number after `score:`, or failing that the first digit 1–5 in the reply.

### 7.4 The scoring launchers

All three take one or more output folders and use the hardcoded paths named in [section 1](#1-before-you-start).

```bash
OUT=/shared/home/andoni.sudupe/Latxa-Omni/saves/e2e_eval/<name>
sbatch omni_speech/evaluate/e2e_score.slurm   "$OUT"   # asr (nemo), utmos (omni-snac), summary; 1 GPU, 12 h
sbatch omni_speech/evaluate/e2e_quality.slurm "$OUT"   # utmos_win, quality (nemo), summary; 1 GPU, 12 h
sbatch omni_speech/evaluate/e2e_judge.slurm   "$OUT"   # judge (latxa-txat, --tp = GPUs on node), summary; 2 GPUs, 192 GB, 12 h
```

Chain them with dependencies:

```bash
GEN=$(MODEL_PATH=... OUT_DIR="$OUT" CONDA_ENV=omni-qwen-cc sbatch --parsable omni_speech/evaluate/e2e_generate.slurm)
SCORE=$(sbatch --parsable --dependency=afterok:$GEN omni_speech/evaluate/e2e_score.slurm "$OUT")
sbatch --dependency=afterok:$GEN omni_speech/evaluate/e2e_quality.slurm "$OUT"
sbatch --dependency=afterok:$SCORE omni_speech/evaluate/e2e_judge.slurm "$OUT"
```

`e2e_score.slurm` and `e2e_judge.slurm` set `HF_HUB_OFFLINE=1`; `e2e_quality.slurm` sets it only for the UTMOS and summary steps, because TitaNet is fetched with `from_pretrained`. Both `e2e_score` and `e2e_quality` set `LATXA_OMNI_DIR=/shared/home/andoni.sudupe/Latxa-Omni` (needed by the `asr` step for number spelling).

Past times: score 16–27 min (57666, 57669, 57744); quality 2 h 37 min for three folders at once (57750); judge 6–9 min of job time on 2 H100s (57667, 57670, 57745). The 2-GPU judge sometimes waited for GPUs; `claude_scratch/judge_hold.slurm` was used to hold one GPU until the judge's dependency was met.

### 7.5 `summary.json` and how to read it

`summary.json` has four blocks with the same keys: `all`, `first_turn` (turn 0), `follow_up` (turn > 0) and `basque_only` (answers with no code and fewer than two English or two Spanish function words, which the Basque ASR cannot transcribe).

| Key | Meaning | Direction |
| --- | --- | --- |
| `answers` | Answers in the block | |
| `judge`, `judge_scored` | Mean judge score (1–5) over answers with a parsed score, and how many | higher |
| `wer`, `cer` | Pooled word and character error rate in percent: all errors over all reference words. It measures whether the speech says what the text says (intelligibility), not whether the answer is right. Silent answers count as all deletions. | lower |
| `utmos`, `utmos_win` | Mean predicted MOS (1–5), whole clip and 10 s windows. Whole-clip UTMOS drops with length (3.75 under 5 s, 2.88 over 20 s on the Llama run), so prefer `utmos_win` when answer lengths differ. | higher |
| `nisqa`, `nisqa_noisiness`, `nisqa_discontinuity`, `nisqa_coloration`, `nisqa_loudness` | Mean NISQA (1–5) on 10 s windows | higher |
| `secs_intra`, `secs_turn0` | Mean speaker similarity within an answer and across turns (cosine) | higher |
| `latency_first_audio_ms_median`, `_mean` | Time to first audio after the user stops, in ms | lower |
| `latency_first_text_ms_median` | Time to first text token, in ms | lower |
| `audio_s_mean` | Mean answer length in seconds | |
| `rtf_mean` | Mean of `total_s / audio_s` per answer; below 1 is faster than real time | lower |
| `silent_answers` | Answers of 0.1 s or less | 0 |

Reading tips:

- Reference row (Qwen 57497 + talker 57634, `qwen_lora_57497-13000_talker-57634`): judge 4.37 (4.43 first / 4.30 follow-up), WER 4.35, CER 1.47, UTMOS 3.06, UTMOS 10 s 3.30, NISQA 4.80, SECS 0.73 / 0.91, first audio 344 ms, RTF 0.76.
- A judge difference of 0.02 (4.35 vs 4.37) is within noise. The α 0.7 gain (4.40) is all on first turns.
- The ceiling of the training audio (`tts_maider`, `snac_roundtrip_maider`) is UTMOS 3.25 as recorded and 2.78 after a SNAC round trip; SECS 0.80 and 0.71. The talker is already at the round-trip level.
- Latency and RTF are only comparable between runs with `PER_GPU=1` on the same GPU type.
- `secs_turn0` needs a chat's turn 0 to be scored in the same `quality` run as its follow-ups (the first-answer embeddings are kept in memory). If a `quality` run is interrupted and resumed, follow-ups whose first answer was scored earlier get `secs_turn0 = null`. Delete `quality.jsonl` and rerun if that matters.
- WER compares against the model's own text, so a fluent wrong answer gets a low WER. Use the judge for content.

## 8. Voice check for multi-speaker talkers

`speaker_test.py` (new, uncommitted) speaks the same reference answers in every voice of a multi-speaker talker. It takes one row per language from the `dev_spk` split, with the text from a fixed speaker (`eu` from `antton`, `es` from `mikel_es`, `en` from `cori_en`) and an answer length of 300–1000 SNAC tokens. Each text is spoken teacher-forced (`stage2.synthesize_reference`) with each speaker in `talker_speakers`, reseeding before each clip. It refuses a single-speaker talker.

```bash
python -m omni_speech.evaluate.speaker_test --model-path $CK/latxa_omni_snac_stage2/59016/checkpoint-13821 \
    --dataset /scratch/andoni.sudupe/datasets/latxa70b_answers_short_tts/dataset_snac_multispk \
    --out /scratch/andoni.sudupe/speaker_test/59016-checkpoint-13821
```

| Flag | Default |
| --- | --- |
| `--model-path` | required (multi-speaker Stage 2 checkpoint) |
| `--dataset` | required (needs a `dev_spk` split) |
| `--out` | required |
| `--min-units`, `--max-units` | 300, 1000 |
| `--temperature` | 0.7 |
| `--seed` | 0 |

Outputs: `<out>/<lang>-<speaker>.wav` (24 kHz), `summary.tsv` (language, speaker, seconds, median F0 in Hz by pYIN 60–400 Hz, first 80 characters of the text) and `texts.json`. The median F0 is a quick check that male and female voices come out as such.

The launcher used so far is `.slurm/speaker_test.slurm` (git-ignored; `CKPT` and `OUT` variables, `omni-qwen`, 1 GPU). After `speaker_test.py` it runs `.slurm/speaker_asr.py <out>`, which transcribes each clip with `openai/whisper-large-v3` in the clip's language and writes per-clip WER to `<out>/asr.tsv`. `.slurm/spktest-watch.sh` submitted it automatically when 59016 saved a checkpoint.

**It has already been run on 59016**: jobs 59085, 59086, 59088 and 59113 (2–5 min each), outputs in `/scratch/andoni.sudupe/speaker_test/59016-checkpoint-{4607,9214,13821}` and `smoke`. On checkpoint-13821 the Spanish text is near perfect in every voice (WER 0.00–0.30) and the Basque text is worst for `aintzane_es` and `cori_en` (WER 0.77 each), which matches the known issue that foreign voices speak Basque badly. These numbers are on one sentence per language and are only a sanity check.

59016's `config.json` names `talker_base_model` as `/raid/scratch/andoni.sudupe/checkpoints/latxa_omni_instructs2s_stage1/57497/checkpoint-13000`, the resolved path on the training node. That path does not exist on the login node. **Open question:** whether it resolves on every compute node; if not, change it to the `/scratch/...` path.

## 9. Legacy scripts

These come from the first Latxa-Omni on hyperion. They have hardcoded paths outside this repo (`/home/asudupe/Latxa-Omni/results/...`, `/scratch/asudupe/wer_audioak/`, `/dipc/asudupe/Latxa-Omni/...`) and are not part of the current pipeline. Keep them for reference, or delete them.

| Script | What it does | Notes |
| --- | --- | --- |
| `calculate_utmos.py <prefix>` | Mean UTMOS over every `<prefix>*.wav` | Downloads `tarepan/SpeechMOS:v1.2.0` from GitHub (needs network), reloads it for every file, runs on CPU, prints a tensor. Pass a folder with a trailing slash. Use the e2e `utmos` step instead. |
| `calculate_wer.py` | WER/CER of `response_text_llm` against `response_asr` per split, after re-punctuating the ASR with `HiTZ/cap-punct-eu` | Downloads a Basque word list from GitHub at import time; reads a fixed JSON path. |
| `transcribe_nemo.py`, `transcribe.slurm` | Transcribes answer wavs through the `HiTZ/Demo_Basque_ASR` Hugging Face Space (`gradio_client`) | Network service; fixed paths. |
| `transcribe_whisper.py`, `transcribe_whisper.slurm` | The same with `HiTZ/whisper-large-v3-eu` locally | Fixed paths. |
| `latxa_evaluate.py`, `latxa_evaluate.slurm` | An earlier Latxa-70B judge: transformers pipeline, fp16, `device_map="auto"`, with a written rubric (5 Excellent … 1 Bad) and short reasoning before the JSON | Watches an input JSON in a loop and **skips the first 3,000 new items** (`new_items[3000:]`), then processes the rest in reverse. Use `e2e_score.py judge` instead. |

`omni_speech/evaluate/__pycache__/` can be ignored.

## 10. One-off evaluations in `claude_scratch/`

`claude_scratch/` is git-ignored but holds the launchers behind several published numbers:

| Script | Produced |
| --- | --- |
| `stage1_test_eval.slurm`, `qwen_stage1_final_evals.slurm`, `qwen_stage1_v3_final_evals.slurm` | Test-split results, `EVAL_RESULTS.md` §2–3 ([section 5](#5-per-task-speech-tests-stage-1)) |
| `qwen_wiseft_sweep.slurm`, `forgetting_qwen.slurm`, `forgetting_chat.slurm` | Text forgetting and merge results, §1 |
| `score_para_emotion.py` | Emotion accuracy, §3 |
| `training_audio_ceiling.py`, `training_audio_ceiling.slurm` | The `tts_maider` and `snac_roundtrip_maider` folders, §6. Writes the Stage 2 test-split answer audio (as recorded, and SNAC round-tripped) as e2e generation rows, then runs every e2e scoring step on them. |
| `bench_fast_talker.py`, `profile_talker_step.py`, `bench_batched_generation.py` | Talker speed, §7 |
| `tts_sentences.py` | Speaks each line of a text file through the TTS task (`Irakurri ozen testu hau.`); output in `saves/tts_test_sentences_50/` |
| `paralinguistic_probe.py` | Linear probes for emotion and pitch on frozen encoder features; output in `saves/paralinguistic_probe/57583` |
| `build_eval_workbook.py` | The workbook ([section 12](#12-the-evaluation-workbook)) |
| `e2e_helper_watch.sh`, `judge_hold.slurm` | Helpers for long e2e runs ([section 7](#7-end-to-end-speech-evaluation)) |

The old Latxa-Omni end-to-end row was generated in the other repo with `../Latxa-Omni/omni_speech/evaluate/e2e_generate_old.{py,slurm}` (CTC units, then HiFi-GAN; no latency, since the units are decoded after the text), and scored with this repo's `e2e_score.py`.

The multi-turn probe of `EVAL_RESULTS.md` §8 (`../Latxa-Omni/saves/multiturn_switch_eval`) was run in the old repo on 56132 and has not been run on SNAC-era models. **Open question:** which script produced it.

## 11. Where past outputs live

| Location | Contents |
| --- | --- |
| `../Latxa-Omni/saves/e2e_eval/` | Every end-to-end run: `llama_lora_57411-7000_talker-57393-3705`, `llama_fullft_57389-14058_talker-57393-3705_300chats`, `llama_fullft_..._fast_100chats`, `qwen_lora_57497-13000_talker-57634`, `qwen_lora_57497-13000_talker-57634_fast_100chats`, `qwen_lora_57497-13000_alpha0.7_talker-57634`, `qwen_lora_v3_57592-14750_talker-57634`, `old_latxa_omni_iberspeech`, `tts_maider`, `snac_roundtrip_maider`. Each has `summary.json`, `results.jsonl`, the step files, `wav/` and usually `model_path.txt`. |
| `saves/eus_listening/` (this repo) | `entzumena_dedup.jsonl` (882 questions), `transcripts_whisper-large-v3-eu.jsonl`, `57397` (smoke), `57404` (Llama, 981 q.), `58118` and `58119` (Qwen 57497 and 57592, raw and α 0.7), `cascade_7898443`, `qwen3omni_57428` and `qwen3omni_57430` |
| `saves/forgetting_sweep/` (this repo) | `57253` (57250, suite v1), `57396` (57347), `57403` (57389), `57410` (smoke), `57500`, `57547` (57411) |
| `../Latxa-Omni/saves/forgetting_sweep/` | `56588`, `56603`, `56605` (older Latxa-Omni runs, suite v1) |
| `saves/forgetting_qwen/` | `57415` (smoke), `57416` (Qwen base), `57586` (57497), `57645` (57592), `58125` and `58126` (Qwen WiSE-FT sweeps) |
| `saves/forgetting_chat/57405` | Chat-prompt text scores of the Llama full-FT thinkers |
| `$CK/latxa_omni_instructs2s_stage1/<run>/test_eval/<ckpt>/<split>/` | Full test-split results (57411, 57497, 57592) |
| `$CK/latxa_omni_instructs2s_stage1/<run>/{best_dev_eval,final_dev_eval}/` | `stage1_best_dev_eval.slurm` output |
| `../Latxa-Omni/saves/stage1_test_mt_eval/`, `multiturn_switch_eval/` | Older Latxa-Omni test_mt and multi-turn probe results |
| `/scratch/andoni.sudupe/speaker_test/` | `speaker_test.py` output for 59016 |
| `.slurm/` of each repo | Job logs, named after the job id; the JSON lines printed by the scripts are there too |

`$CK` is `/scratch/andoni.sudupe/checkpoints`.

## 12. The evaluation workbook

`docs/results/Latxa-Omni_evals_2026-11-07.xlsx` was built on 2026-11-08 by `claude_scratch/build_eval_workbook.py`:

```bash
python claude_scratch/build_eval_workbook.py docs/results/Latxa-Omni_evals_2026-11-07.xlsx
```

It reads results straight from disk and writes seven sheets:

| Sheet | Source |
| --- | --- |
| Runs | A hand-written table in the script (`RUNS`) |
| Text benchmarks | JSON lines in eleven forgetting logs under `.slurm/` of both repos (listed in `text_rows`); the first row for each (run, checkpoint, α, prompt, suite) is kept |
| Speech test (v2) | `test_eval/<ckpt>/<split>/summary.jsonl` of 57411-7000, 57497-13000 and 57592-14750 |
| v3 test | `test_followup` and `test_para` of 57497 and 57592, plus emotion accuracy via `score_para_emotion.py` |
| Dev evals | `best_dev_eval` and `final_dev_eval` summaries and the `speech/` part of several forgetting sweeps |
| EusListening | `cascade_7898443`, `qwen3omni_57430` and `57404` |
| Multi-turn (56132) | `../Latxa-Omni/saves/multiturn_switch_eval/summary.jsonl` |

The best value of each row is shaded on the two test sheets. It needs `openpyxl`, which is not installed in `omni-snac`, `omni-qwen`, `omni-qwen-cc`, `nemo` or `latxa-txat`. **Open question:** which environment built it.

The workbook predates the Qwen EusListening runs (58118, 58119), the Qwen WiSE-FT sweeps and every end-to-end result. Those are only in `EVAL_RESULTS.md`. To add them, extend `listening_rows` and add an e2e sheet reading each `summary.json`. A copy was meant for Google Drive, but the Drive connector was unreachable on 2026-11-08 (`MULTITASK_LOG.md`).

## 13. Checklist: evaluate a new checkpoint end to end

Set the basics:

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC && export PYTHONPATH=$(pwd) && mkdir -p .slurm
CK=/scratch/andoni.sudupe/checkpoints
QWEN_BASE=/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text
```

**For a new thinker (Stage 1 checkpoint):**

- [ ] Run the unit tests in both environments: `HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p 'test_*.py'`.
- [ ] Text forgetting, plain and chat, raw and at α 0.5 / 0.7 / 0.85: `CHECKPOINT=<ckpt> sbatch claude_scratch/qwen_wiseft_sweep.slurm`, plus a raw text run (`MODELS=<ckpt> sbatch claude_scratch/forgetting_qwen.slurm`). For Llama, `forgetting_sweep.slurm`.
- [ ] Every v2 test split, generation batch 1: `CHECKPOINT=<ckpt> CONDA_ENV=omni-qwen-cc sbatch claude_scratch/stage1_test_eval.slurm`.
- [ ] The v3 splits, and emotion accuracy with `score_para_emotion.py`.
- [ ] EusListening, raw and α 0.7: `CONDA_ENV=omni-qwen-cc BASE=$QWEN_BASE CHECKPOINTS=<ckpt> sbatch omni_speech/evaluate/eus_listening_eval.slurm`.
- [ ] Compare with 57497-13000 and 57592-14750 in `EVAL_RESULTS.md` §1–4.
- [ ] To test it through a talker, make a bundle ([section 7.2](#72-e2e_generateslurm)) and follow the talker steps. Remember that a talker works well only with the thinker it was trained on.

**For a new talker (Stage 2 checkpoint):**

- [ ] Smoke run first, 2 chats per shard, into a throwaway folder: `LIMIT=2 MODEL_PATH=<ckpt> OUT_DIR=<tmp> CONDA_ENV=omni-qwen-cc sbatch omni_speech/evaluate/e2e_generate.slurm`. Listen to a few `wav/` files.
- [ ] Full generation into `../Latxa-Omni/saves/e2e_eval/<descriptive name>` with `PER_GPU=1` if you want comparable latency.
- [ ] `e2e_score.slurm`, `e2e_quality.slurm`, then `e2e_judge.slurm` on that folder (chain with `--dependency`).
- [ ] For a multi-speaker talker, run `speaker_test.py` and listen to every voice. To score another voice end to end, add `GEN_ARGS="--speaker <name>"` and a separate output folder.
- [ ] Read `summary.json` (`all`, `first_turn`, `follow_up`, `basque_only`) against the reference row `qwen_lora_57497-13000_talker-57634`.
- [ ] Try it live in the Gradio demo (see [`demos.md`](demos.md)).
- [ ] Add the numbers to `EVAL_RESULTS.md` (and the workbook if you extend it). Name the checkpoint and the output folder.

## 14. Not run yet

- **Multi-speaker talker 59016 end to end.** Trained, and `speaker_test.py` has run on it (section 8), but no e2e generation or scoring. It needs the uncommitted talker and `--speaker` code. Compare with talker 57634 on the same thinker 57497-13000.
- **The published thinker 57592-15542.** All v3 results, including the e2e row, use checkpoint-14750 (best dev). The Hugging Face model and the demo bundle use checkpoint-15542 (end of training), which has not been evaluated.
- **A real recorded test set.** All test speech is synthetic (OmniVoice). The plan is about 300 real spoken questions from 20+ speakers and several dialects, run through the full e2e suite. `e2e_generate.py` takes any dataset with the same `turns` schema through `--dataset` and `--split`.
- **A cascade with base Latxa-Qwen3.5-4B.** Missing both on EusListening (see section 6 for what to check) and end to end (Whisper-eu → base Latxa-Qwen3.5-4B → OmniVoice through the same scorer). No script for the end-to-end cascade exists yet.
- **Human MOS**, and a calibration of the 70B judge against about 100 human ratings.
- **Clean latency for the v3 and α 0.7 runs.** Both used `PER_GPU=3`.
- **The multi-turn probe** (`EVAL_RESULTS.md` §8) on any SNAC-era model.

## 15. Open questions

- How `saves/eus_listening/entzumena_dedup.jsonl` (882 of 981 questions) was made. No script in either repo writes it.
- Which environment has `openpyxl` for `build_eval_workbook.py`.
- Whether 59016's `talker_base_model` path (`/raid/scratch/...`) resolves on all compute nodes.
- Whether the EusListening cascade works for a Qwen3.5 text model without `enable_thinking=False`.
- Which script produced the multi-turn probe in `../Latxa-Omni/saves/multiturn_switch_eval`.
- How long the cascade baseline takes (its only run was on hyperion, `cascade_7898443`).
