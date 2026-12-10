# Latxa-Omni-SNAC handover

2026-12-10 · Andoni Sudupe

## Overview

Latxa-Omni-SNAC is a Basque speech-to-speech assistant: you speak in Basque and it answers with text and with 24 kHz speech that streams while the answer is still being written. It succeeds [Latxa-Omni](https://github.com/ansuehu/Latxa-Omni), replacing its HuBERT units and HiFi-GAN vocoder with an autoregressive [SNAC](https://github.com/hubertsiuzdak/snac) talker, and it trains the LLM with LoRA to limit text forgetting.

The model has four parts:

- **Speech encoder:** Whisper-large-v3 fine-tuned on Basque, kept frozen.
- **Projector:** downsamples encoder frames into the LLM's embedding space.
- **Thinker:** a Basque LLM, either [Latxa-Llama-3.1-8B-Instruct](https://huggingface.co/HiTZ/Latxa-Llama-3.1-8B-Instruct) or [Latxa-Qwen3.5-4B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-4B). The backbone is detected from the checkpoint config.
- **Talker:** a Llama-3.2-1B-shaped model that reads the thinker's hidden states and writes flat SNAC tokens (7 per ~85 ms frame), decoded to speech by the SNAC decoder.

```
Basque speech ─► Speech encoder ─► Projector ─► Thinker ─► text answer
                 (Whisper, frozen)  (Stage 1)    (LoRA, Stage 1)
                                                    │ hidden states + tokens
                                                    ▼
spoken answer ◄─ SNAC decoder ◄──────────────── Talker
(streamed)       (24 kHz codec)                  (Stage 2, 7 SNAC tokens per frame)
```

Training runs in stages. Stage 1 teaches the thinker to understand speech (projector in full, LLM through LoRA). Stage 2 freezes the thinker and trains the talker. An optional joint stage (`JOINT=1`) unfreezes the thinker too.

## Detailed guides

This page is the summary. Each topic has a guide in [`guide/`](guide/) with every script, flag, path, job and number:

| Guide | Covers |
| --- | --- |
| [environment.md](guide/environment.md) | Clusters, storage, conda environments and versions, the variables every script reads, W&B, Hugging Face, tests |
| [data.md](guide/data.md) | Every dataset, the scripts and exact commands that built it, row formats, split sizes, and a rebuild-in-order recipe |
| [models.md](guide/models.md) | The architecture part by part, and every checkpoint on disk with its pairing, size and status |
| [training.md](guide/training.md) | Stage 1, Stage 2 and joint training: every argument and launcher variable, and the exact settings of the current runs |
| [evaluation.md](guide/evaluation.md) | Every evaluation, its command, outputs and how to read it; where past results live; a checklist for a new checkpoint |
| [demos.md](guide/demos.md) | Offline inference, the Gradio demo, the duplex demo with barge-in, and the public demo pages |
| [troubleshooting.md](guide/troubleshooting.md) | Every known failure and its fix |

## Access and environment

The work runs on two SLURM clusters. Most training and evaluation run on the main cluster's H100 nodes; data generation and some demos run on hyperion's A100s.

| Resource | Where | Notes |
| --- | --- | --- |
| Code | [github.com/ansuehu/Latxa-Omni-SNAC](https://github.com/ansuehu/Latxa-Omni-SNAC) | Checkout at `/shared/home/andoni.sudupe/Latxa-Omni-SNAC`. The predecessor [Latxa-Omni](https://github.com/ansuehu/Latxa-Omni) sits next to it and supplies the TTS and number-spelling helpers (`LATXA_OMNI_DIR`). |
| Main cluster | `itbatera.euskadi.eus`, node `nej80nv-01113` | `--account=external --partition=gpu-H100`. The node has 8 H100s shared with other users; the launchers use 4. CUDA 12.8 driver only. |
| hyperion | user `asudupe` | `--account=hitz-exclusive --partition=hitz-exclusive --constraint=a100-sxm4`, at most 4 GPUs at once. Work dir `/scratch/asudupe`. |
| Checkpoints (`$CK`) | `/scratch/andoni.sudupe/checkpoints` | Each run folder is named after its SLURM job id. `/scratch` quota: 2,000 GB hard, alert at 1,800 GB, 968 GB used on 2026-12-10 (check with `info`). |
| Datasets (`$DS`) | `/scratch/andoni.sudupe/datasets` | Hugging Face `load_from_disk` folders. |
| Base models | `/scratch/andoni.sudupe/models` | Latxa-Llama-3.1-70B-Instruct, `Latxa-Qwen3.5-4B-text`, HiFi-GAN, old Latxa-Omni. |
| Published model | [Ansu/Latxa-Omni-SNAC-Qwen3.5-4B](https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B) | Public. Thinker, talker and Whisper encoder in one repo. |
| Demo pages | [Qwen samples](https://ansuehu.github.io/Latxa-Omni-SNAC-Qwen/), [first SNAC comparison](https://ansuehu.github.io/Latxa-Omni-SNAC/), [datasets page](https://ansuehu.github.io/Latxa-Omni-Datasets/) | The Qwen page is built by `demo_page/build.py` and uses an early talker (57591, step 400). The other SNAC page compares the old Llama thinker 57250 (2026-11-02). Neither uses talker 57634. |
| W&B | projects `latxa-omni-snac` and `latxa-omni` | Set through `WANDB_PROJECT`. From 57497 on, runs log to `forge.coreweave.com/wandb/ehu`, not wandb.ai. |

Conda environments live in `~/.conda/envs`, and SLURM scripts pick one through `CONDA_ENV`:

- `omni-snac`: the Llama thinker (transformers 4.45). Default for most scripts.
- `omni-qwen`: the Qwen3.5 thinker (transformers 5). It has no Gradio, so it cannot run the demos.
- `omni-qwen-cc`: a copy of `omni-qwen` with Gradio 6, used by the demos.
- `omnivoice`: OmniVoice TTS for data generation.
- `latxa-txat`: vLLM 0.11, for every Latxa-70B script (answers, translations, the end-to-end judge).
- `nemo`: the HiTZ Basque conformer ASR, for the WER filter and end-to-end scoring.

From the repo root, always run `export PYTHONPATH=$(pwd)` and `mkdir -p .slurm`. `ffmpeg` for Gradio is in `/scratch/andoni.sudupe/bin`. Access to the accounts, the Hugging Face org and W&B has to be granted to you separately.

## Repository map

Start with [`README.md`](../README.md) for setup and commands, [`AGENTS.md`](../AGENTS.md) for the conventions, and [`docs/README.md`](README.md) for an index of the design notes.

| Path | What is there |
| --- | --- |
| `omni_speech/model/` | Whisper encoder, projector, thinker wrappers (`language_model/omni_speech*_llama.py`, `omni_speech*_qwen3_5.py`), SNAC talker (`speech_generator/talker.py`, `snac_codec.py`), `builder.py` (loads any checkpoint) |
| `omni_speech/train/` | `stage1.py` (thinker, LoRA or full), `stage2.py` (talker; `--tune_llm` for joint), SLURM launchers |
| `omni_speech/infer/`, `omni_speech/serve/` | Offline inference, the streaming Gradio demo, the duplex demo with barge-in |
| `omni_speech/evaluate/` | Text forgetting, per-task tests, EusListening, end-to-end speech eval and its scorers |
| `dataset_generation/` | Latxa-70B answers, OmniVoice TTS, translation, multi-task builds, SNAC token dumps, extra voices (`speakers/`), code-switching data (`codeswitch/`) |
| `configs/` | `talker-snac.json` and LLM configs |
| `tests/` | Unit tests, run in both environments |
| `docs/guide/` | The detailed guides listed above |
| `docs/plans/` | `IDEAL_SETUP.md` (the current plan and ideas), `MULTITASK.md`, `PARALINGUISTICS.md` |
| `docs/results/` | `EVAL_RESULTS.md` (all results with what each metric means) and the 2026-11-07 workbook |
| `docs/logs/` | `MULTITASK_LOG.md` (dated log of every job) |
| `docs/archive/` | Superseded plans and finished reviews, kept as history: the original `TRAINING_PLAN.md`, `QWEN_OMNI_PLAN.md`, `INSTRUCTIONS_REVIEW.md`, `shorten_examples.md` |
| `claude_scratch/` | One-off scripts and probes, kept out of git only by this checkout's `.git/info/exclude`. Several Qwen evaluation launchers and the workbook builder live here. |

`main` ends at 584d25e (2026-11-14). Everything since is committed on the branch `handover-docs-multispeaker` (2026-12-10), not yet merged into `main` or pushed.

## Data

Both stages train on the same Latxa-70B answers to spoken InstructS2S questions. These answers are frozen: rebuilds reuse them and never generate them again. The full Stage 2 dataset is documented in [Latxa-Omni SNAC dataset.pdf](https://drive.google.com/file/d/1yzeQTuBL-H0oOKNu_PBr4NJaM6GgHNCj/view) (2026-11-30). Read it before touching the talker data.

| Dataset (under `$DS`) | Used by | Contents |
| --- | --- | --- |
| `latxa_omni_multitask_v3_hf` | Stage 1, current | v2 plus context-dependent spoken follow-ups (`followups_v3`) and emotion tasks (`paralinguistic_v3`) |
| `latxa_omni_multitask_v2_hf` | Stage 1 | Spoken chat, ASR, speech translation eu→en/es, read-aloud rows, text replay (Magpie). 449,862 train rows. |
| `latxa70b_answers_short_hf` | Both | Latxa-70B answers, rewritten to at most 60 words in a spoken register. 224,178 conversations. |
| `latxa70b_answers_short_tts/dataset_snac_multispk` | Stage 2, current | 602,016 train rows, 2,746 h of answer speech in six voices (Maider 90% of hours, plus Antton, Mikel, Aintzane, Cori, Phil) |
| `latxa70b_answers_short_tts/dataset_snac` | Stage 2, older | Maider only, one row per assistant turn |
| `speakers/`, `codeswitch_30k/` | Stage 2 | SNAC tokens for the extra voices and for 30k code-switching sentences |

The Stage 2 dataset was built in six steps, each writing a new folder: answers → OmniVoice speech + ASR filter + SNAC (`dataset_snac`) → read-aloud rows (`_tts`) → Roman-numeral re-synthesis (`_roman`) → code-switching (`_cs`) → extra voices (`_multispk`). The rebuild commands are in [guide/data.md](guide/data.md). Don't use the PDF's step-2 command as it stands: its `REUSE_DIR=$DS/latxa70b_answers_tts` no longer exists, so it would re-synthesise every answer.

The project-made data (both training sets, answers, translations, follow-ups, emotion replies, code-switching, all answer audio and SNAC tokens) is on the Hub as [Ansu/Latxa-Omni-SNAC-data](https://huggingface.co/datasets/Ansu/Latxa-Omni-SNAC-data). Data already on the Hub (composite_corpus_eu, the English emotion corpora) is not copied; `dataset_generation/hf_release/prepare.py` rebuilds it and writes the `load_from_disk` folders. Its README explains the steps; `pack.py` and `upload.py` made the release.

Three things to know:

- **Almost all Basque speech is synthetic.** Only Antton's 13,486 Sonora clips (16.9 h) are real recordings.
- **Text normalization happens only for synthesis.** Numbers and Roman numerals are spelled out (`basque_numbers.py`, `basque_roman.py`) before TTS and stored as `tts_text`, but the dataset text keeps the digits, so the talker learns to read them.
- **Each spoken answer is flat SNAC tokens** in `.npy` files the rows point to: 7 tokens per 85 ms frame, token = slot × 4096 + code. Stage 2 skips answers over 30 s (`--max_units 2460`).

## Models and checkpoints

The current system is the Qwen3.5-4B thinker 57497 (or its v3 successor 57592) with a SNAC talker. A talker works well only with the thinker whose hidden states it was trained on, so always pair them as listed. Run folders are named after their SLURM job id.

| Job | Kind | Checkpoint | Notes |
| --- | --- | --- | --- |
| 59016 | Talker, multi-speaker | `$CK/latxa_omni_snac_stage2/59016/checkpoint-13821` | Newest. Continued from talker 57634-11859 for 3 more epochs on thinker 57497-13000 and `dataset_snac_multispk`, finished 2026-11-28. Six voices via `talker_speakers` in its config. On Maider's dev set it ends level with 57634 (loss 3.177 vs 3.172). Needs the uncommitted talker code. |
| 57634 | Talker, Maider only | `$CK/latxa_omni_snac_stage2/57634/checkpoint-11859` | Trained on thinker 57497. Used in all published results and on Hugging Face. No DeepSpeed state left, so it cannot be resumed. |
| 57592 | Thinker, Qwen LoRA v3 | `$CK/latxa_omni_instructs2s_stage1/57592/checkpoint-15542` | Adds follow-ups and emotion. The published thinker, but it has never been evaluated: every v3 result is for checkpoint-14750, which has been deleted. |
| 57497 | Thinker, Qwen LoRA v2 | `$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000` | Best on long-audio listening. Merge at α 0.7 with the base for the best text and judge scores. |
| 57411 | Thinker, Llama LoRA | `$CK/latxa_omni_instructs2s_stage1/57411` | Llama baseline. |
| 57393 | Talker, Llama | `$CK/latxa_omni_snac_stage2/57393` | Trained on full-FT thinker 57389. Llama-side baseline only. |
| 58993 | Talker smoke run | `$CK/latxa_omni_snac_stage2/58993` | 2 steps. Safe to delete. |

Other locations:

- **Speech encoder:** Whisper-large-v3 fine-tuned on Basque, `$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377` (WER 12.09).
- **Demo bundle:** `/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542` pairs the thinker and talker in one folder. It holds only a `config.json` and symlinks into `/scratch`, so it is not a backup. `/shared/home/andoni.sudupe/demo_ckpts/` is the same kind of folder. `$CK/latxa_omni_snac_demo/talker-57634-11859-on-57592-14750` is broken, because 14750 is gone.
- **Hugging Face staging:** `/shared/home/andoni.sudupe/demo_checkpoints/hf_Latxa-Omni-SNAC-Qwen3.5-4B` (also symlinks), uploaded as [Ansu/Latxa-Omni-SNAC-Qwen3.5-4B](https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B). The Hugging Face copy is the only one outside `/scratch`.
- **Projector-only copies:** `$CK/projector_llama_57411_7000.safetensors`, `$CK/projector_qwen_57497_7000.safetensors`.
- **Older Llama runs (56117, 56132, 57389):** see [guide/models.md](guide/models.md). `$CK/latxa_omni_instructs2s_stage1/README.md` is out of date: it lists checkpoints that have been deleted.
- **Path trap:** talker configs store `talker_base_model` under `/raid/scratch/...`, which exists on `nej80nv-01113` but not on the login node.

Weight merges (WiSE-FT) are done in memory: pass `<ckpt>@<alpha>` to the evaluation scripts. No merged checkpoint is kept on disk; `omni_speech/evaluate/merge_stage1_with_base.py` writes one if needed.

## How to train, evaluate and run the demos

Every launcher is a SLURM script driven by environment variables. Set `CONDA_ENV` to `omni-qwen` for the Qwen thinker (the default `omni-snac` is the Llama one), and add `SMOKE=1` for a 2-step test run before any real job. [`README.md`](../README.md) has the full commands.

| Task | Script | Key variables |
| --- | --- | --- |
| Stage 1, LoRA | `omni_speech/train/run_stage1_lora.slurm` | `MODEL_PATH`, `SPEECH_ENCODER_MODEL`, `DATASET`, `STAGE1_ARGS="--no_gradient_checkpointing"` for Qwen |
| SNAC targets | `dataset_generation/dump_snac_tokens.slurm` | `ROOT` |
| Stage 2, talker | `omni_speech/train/run_stage2.slurm` | `MODEL_PATH` (Stage 1 run or checkpoint), `DATASET`; `JOINT=1` also trains the thinker; `--talker-speakers maider,antton,...` for multi-speaker |
| Text forgetting | `omni_speech/evaluate/forgetting_sweep.slurm` | `<ckpt>@<alpha>` for merged weights. Hard-coded to Llama; the Qwen results came from `claude_scratch/qwen_wiseft_sweep.slurm`. |
| Per-task tests | `omni_speech/evaluate/stage1_dev_eval.slurm` | `--split`. Llama only; Qwen used `claude_scratch/stage1_test_eval.slurm`. |
| EusListening | `omni_speech/evaluate/eus_listening_eval.slurm` | |
| End-to-end speech eval | `e2e_generate.slurm` → `e2e_score.slurm` → `e2e_quality.slurm` → `e2e_judge.slurm` | Run in that order; the judge loads Latxa-70B |
| Voice check | `omni_speech/evaluate/speaker_test.py` | Speaks one text per language in every voice of a multi-speaker talker |
| Gradio demo | `omni_speech/serve/run_gradio_demo.slurm` | `MODEL_PATH`, `SHARE=1` for a public link, `CONDA_ENV=omni-qwen-cc` |
| Duplex demo (barge-in) | `omni_speech/serve/run_duplex_demo.slurm` | `MODEL_PATH`, `PORT` (7861) |

The duplex demo is hands-free: you talk over the assistant to interrupt it. Reach it through an SSH tunnel (`ssh -N -L 7861:<node>:7861 <login node>`), open `http://localhost:7861` in Chrome and press "Hasi". Wear headphones, since echo cancellation does not always remove the assistant's own voice. With a multi-speaker talker it shows a voice menu.

Run the unit tests in both environments before committing:

```bash
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p 'test_*.py'
```

## Results so far

The Qwen3.5-4B system beats both the Llama version and the old Latxa-Omni on answer quality, intelligibility and speech quality, and starts speaking in about a third of a second. All numbers, with what each metric measures, are in [`results/EVAL_RESULTS.md`](results/EVAL_RESULTS.md) (as of 2026-11-14). The multi-speaker talker 59016 has not been evaluated end to end yet.

| System | Judge (1–5) | Answer WER | UTMOS | Voice consistency (SECS) | First audio |
| --- | --- | --- | --- | --- | --- |
| Qwen 57497 merged α 0.7 + talker 57634 | **4.40** | 4.83 | 3.01 | 0.73 | not measured cleanly |
| Qwen 57497 + talker 57634 | 4.37 | **4.35** | 3.06 | 0.73 | 344 ms |
| Qwen v3 57592 + talker 57634 | 4.35 | 4.30 | 3.07 | 0.73 | not measured cleanly |
| Llama LoRA 57411 + talker 57393 | 3.68 | 10.82 | 3.08 | 0.73 | 329 ms |
| Old Latxa-Omni | 3.59 | 7.72 | 2.27 | **0.86** | not streamed |

End-to-end on 2,720 spoken test chats (5,485 answers). The judge is Latxa-Llama-70B; WER compares the answer audio with the model's own text.

Other findings:

- **Text forgetting:** LoRA and the Qwen backbone lose far less text knowledge than full fine-tuning. Merging 57497 with its base at α 0.5 is the first thinker within 1.5 points of base (0.620 vs 0.635); α 0.7 is the balanced choice.
- **Long-audio listening (EusListening):** merged 57497 scores 0.629, above an 8B text cascade (0.568) but below a 70B cascade (0.781). v3 lost much of this gain.
- **v3 additions work:** emotion recognition rose from 0.12 to 0.71 accuracy, and the follow-up loss fell. The end-to-end judge did not move, though.
- **The codec is the voice-quality ceiling:** a SNAC round trip alone drops UTMOS 3.25 → 2.78 and voice consistency 0.80 → 0.71. The talker is already at that level.
- **Talker speed:** RTF about 0.76 on an H100 (0.57 for the talker alone). The `--fast-talker` path gave no speedup and stays off.

## Work in progress

All work since 2026-11-14 is committed on the branch `handover-docs-multispeaker`, not yet merged into `main` or pushed. No SLURM jobs are running.

| Area | Files | State |
| --- | --- | --- |
| Multi-speaker talker | `talker.py`, `stage2.py`, `builder.py`, both thinker wrappers, `infer.py`, `e2e_generate.py`, `gradio_demo.py`, `tests/test_talker_speakers.py` | Done and trained (job 59016). A learned speaker embedding is the first position of each talker sequence; a single-speaker checkpoint can be continued with only that embedding new. |
| Duplex demo with barge-in | `serve/duplex_demo.py`, `serve/barge_in.py`, `serve/run_duplex_demo.slurm`, `tests/test_duplex_demo.py`, `tests/test_barge_in.py` | Working. The user interrupts by speaking; the stored answer is cut to what was actually heard. |
| Voice check | `evaluate/speaker_test.py` | Working. |
| Roman numerals before TTS | `dataset_generation/basque_roman.py`, `synthesize_answers.py`, `roman_fix/`, `tests/test_basque_roman.py` | Done; 2,985 answers re-synthesised. |
| Code-switching data | `dataset_generation/codeswitch/` | Done; 30,000 sentences, 28,059 kept. |
| Extra voices | `dataset_generation/speakers/` | Done; built `dataset_snac_multispk`. |

The docs reorganisation and the guides (2026-12-10) are on the same branch. `.gradio/` and `claude_scratch/` should stay out of git.

## Known issues and gotchas

**Decisions to keep**

- **Do not regenerate the Latxa-70B answers.** They are the frozen targets of both stages. Self-distillation with the Qwen thinker (listed in `IDEAL_SETUP.md` §6) was rejected on 2026-11-10. Fight text forgetting with WiSE-FT merges, LoRA size or a KL-to-base loss instead.
- **Answers must be in a spoken register, with no Markdown.** Otherwise the talker reads the markup aloud ("\*\*" becomes "izartso").
- **Stage 1 needs only 2 epochs.** Four epochs overfit; add varied data instead. The current recipe is LoRA r=64 at 2e-4; the early full fine-tuning at 2e-5 lost far more text knowledge.
- **Pair each talker with its thinker.** Talker 57393 has twice the WER with a thinker it was not trained on.

**Model limitations**

- **Spoken multi-turn:** later spoken turns can repeat the previous answer. Use `--transcribe-first` in the demo. v3 follow-up data lowered the loss but did not improve the judge score.
- **Voice drift:** the SNAC talker has no fixed speaker input in the single-speaker version and drifts within an answer (SECS 0.73 vs 0.86 for the old HiFi-GAN system). Most of the gap is the codec.
- **Foreign voices speaking Basque:** in the multi-speaker talker, Cori's Basque is mostly wrong words and Mikel's pitch rises on Basque text. The Spanish and English voices only ever saw short read clips in their own language.
- **Qwen path:** the scripts detect the chat template themselves (except `gradio_compare.py`), but `--base` defaults to the Llama model in every script except `e2e_generate`. Set it for Qwen merges and comparisons. Several Qwen launchers exist only in the git-ignored `claude_scratch/`.

**Cluster traps**

- **Training hangs at step 10** (GPU 0 at 100%, others at 0%): look for orphaned demo processes on the node with `srun -w <node> nvidia-smi --query-compute-apps=pid,used_memory --format=csv`. py-spy is blocked; use `PYTHONFAULTHANDLER=1` and `kill -ABRT <pid>`.
- **`sbatch --wrap` runs under `sh`,** which has no `pipefail`. Wrap scripts in `bash`.
- **`/scratch` has a 2,000 GB quota.** It filled once and killed run 57091. Full Stage 1 checkpoints are about 124 GB each.
- **The Hugging Face cache points the Llama base at a tokenizer-only snapshot.** `~/.cache/huggingface/hub/models--HiTZ--Latxa-Llama-3.1-8B-Instruct/refs/main` names `864a2e7…`, so offline loads of `HiTZ/Latxa-Llama-3.1-8B-Instruct` fail. This breaks the Llama Stage 1 default, `forgetting_sweep.slurm`, the EusListening defaults and two tests in `omni-qwen`. The full weights are in snapshot `1c5b4009…`; see [guide/troubleshooting.md](guide/troubleshooting.md).
- **"Stale file handle"** at the end of a job can mark a finished run as FAILED (57592). Check the checkpoints before rerunning.
- **Rendezvous port** is `29400 + jobid % 1000`, so two jobs can share a node.
- **Gradio 5 and 6** re-encode each streamed chunk; the demo sends a 0.5 s first segment, then segments of at least 1.5 s.

**Process**

- Changes to shared code must work in both environments. Run the unit tests in both, and report a `SMOKE=1` run for model changes (`AGENTS.md`).
- Runs are launched from both this repo and `../Latxa-Omni`, each with its own `saves/` and `.slurm/`. Search both before deciding a result is missing.

## Open tasks and next steps

The first three tasks secure what exists; the rest follow [`plans/IDEAL_SETUP.md`](plans/IDEAL_SETUP.md) §6–7 and the to-dos in Andoni's diary. Already done from that plan: the α merges on Qwen, the training-audio ceiling, the v3 evaluations, speaker conditioning, barge-in and code-switching data.

**Secure what exists**

- [ ] Merge the branch `handover-docs-multispeaker` into `main` and push it to GitHub.
- [ ] Evaluate the multi-speaker talker 59016 end to end (`e2e_generate` → `e2e_score` → `e2e_quality` → `e2e_judge`) against talker 57634. Its voice check (`speaker_test.py`) has already run; the outputs are in `/scratch/andoni.sudupe/speaker_test/59016-checkpoint-*`.
- [ ] Evaluate the published thinker 57592-15542, or note on the model card that its numbers are for 14750.
- [ ] Copy the Git-ignored Qwen launchers from `claude_scratch/` into `omni_speech/`, so the Qwen results can be reproduced from the repo.
- [ ] Clean up `/scratch`: delete smoke run 58993 and DeepSpeed states of finished runs (about 73 GB, listed in [guide/models.md](guide/models.md)).
- [ ] Repoint the Hugging Face cache's `refs/main` for Latxa-Llama-3.1-8B-Instruct to the full snapshot (see Cluster traps).
- [ ] Change the default `DATASET` of `run_stage1_lora.slurm` from multi-task v2 to v3.

**Measurement gaps**

- [ ] Record about 300 real spoken questions (20+ speakers, several dialects) and run the end-to-end suite on them. All current test speech is synthetic.
- [ ] Add a cascade baseline: Whisper-eu → base Latxa-Qwen3.5-4B → OmniVoice, through the same scorer.
- [ ] Calibrate the 70B judge against about 100 human ratings.

**Model work**

- [ ] Use Maider's real recordings in the talker data, so less of the Basque speech is synthetic.
- [ ] Try a long text answer next to the short spoken answer, separated by special tokens (diary, 2026-11-30).
- [ ] Make the talker work with any thinker (mixed hidden states, noise, or a lower layer), so thinker experiments stop needing a new 24-hour Stage 2 run.
- [ ] Speed up the talker: profile a decode step (6.2 ms, mostly outside the matrix products), then try multi-token prediction of a whole SNAC frame.
- [ ] Reduce text forgetting further with a smaller LoRA footprint or a KL-to-base loss, never by changing the answer targets.

**Release**

- [ ] Publish the dataset on Zenodo; how is still to be asked (diary, 2026-11-16).
- [ ] Update the Hugging Face model card once the multi-speaker talker is evaluated.

Agree the order of these with Andoni, along with any deadlines (paper, EuroHPC proposal, demo).
