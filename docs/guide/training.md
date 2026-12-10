# Training

This guide covers how Latxa-Omni-SNAC is trained: Stage 1 (thinker and projector), Stage 2 (talker) and the optional joint stage. It lists every argument of `omni_speech/train/stage1.py` and `stage2.py` with its default, every variable of the three SLURM launchers, the checkpoint formats and how to resume. It then gives the exact commands, settings and run times of the four current runs (57497, 57592, 57634 and 59016), recovered from `.slurm/*.log`, `sacct` and the local W&B metadata, and ends with the lessons learned so far. The model itself and every checkpoint on disk are described in [models.md](models.md). Everything was checked against the code and logs on 2026-12-10.

## Contents

1. [Stages at a glance](#1-stages-at-a-glance)
2. [Before you train](#2-before-you-train)
3. [Stage 1: thinker and projector (`stage1.py`)](#3-stage-1-thinker-and-projector-stage1py)
4. [Stage 1 launchers](#4-stage-1-launchers)
5. [Stage 2: talker (`stage2.py`)](#5-stage-2-talker-stage2py)
6. [Stage 2 launcher (`run_stage2.slurm`)](#6-stage-2-launcher-run_stage2slurm)
7. [Joint training (`JOINT=1`, `--tune_llm`)](#7-joint-training-joint1---tune_llm)
8. [DeepSpeed configs](#8-deepspeed-configs)
9. [Smoke runs (`SMOKE=1`)](#9-smoke-runs-smoke1)
10. [Resuming](#10-resuming)
11. [Checkpoint formats and sizes](#11-checkpoint-formats-and-sizes)
12. [The current runs](#12-the-current-runs)
13. [Weights & Biases](#13-weights--biases)
14. [Lessons learned](#14-lessons-learned)
15. [Open questions](#15-open-questions)

`$CK` = `/scratch/andoni.sudupe/checkpoints`, `$DS` = `/scratch/andoni.sudupe/datasets`.

## 1. Stages at a glance

| Stage | Script | Trains | Frozen | Current recipe |
|---|---|---|---|---|
| 1 | `stage1.py` via `run_stage1_lora.slurm` | Projector (full) + LLM through LoRA r=64 | Whisper encoder, LLM embeddings and `lm_head` | LR 2e-4, 2 epochs, global batch 64, 4 H100 |
| 2 | `stage2.py` via `run_stage2.slurm` | Talker (about 1.11B parameters) | Encoder, projector, LLM | LR 2e-4, 3 epochs, global batch 128, 4 H100 |
| Joint ("Stage 3") | `stage2.py --tune_llm` via `JOINT=1` | Talker + projector + the **whole** LLM (no LoRA) | Encoder | Talker LR 5e-5, LLM LR 5e-6. Never run on a real model. |

Stage 1 can also fine-tune the full LLM (`run_stage1_latxa_omni_omnivoice.slurm`, LR 2e-5); that is the older recipe and it forgets much more text knowledge.

## 2. Before you train

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC
export PYTHONPATH=$(pwd)
mkdir -p .slurm
```

- **Environments.** `CONDA_ENV=omni-qwen` for a Qwen3.5 thinker (transformers 5.18.0), `omni-snac` (the default) for Llama (transformers 4.45). The launchers run `${CONDA_ENVS:-$HOME/.conda/envs}/$CONDA_ENV/bin/torchrun`, so you do not need to activate anything.
- **Accounts.** The launchers have no `--account` or `--partition`. 59016 was submitted with plain `sbatch omni_speech/train/run_stage2.slurm` and ran on `gpu-H100`, so defaults seem to be set for this user. The `claude_scratch` launchers add `--account=external --partition=gpu-H100` explicitly.
- **Offline Hugging Face.** Training reads models from the offline cache. `run_stage2.slurm` sets `HF_HUB_OFFLINE=1` by default; the Stage 1 launcher sets it only when the encoder is a folder (always the case now). Always run tests with `HF_HUB_OFFLINE=1`.
- **Encoder.** Stage 1 needs `SPEECH_ENCODER_MODEL=$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377`. Stage 2 takes it from the Stage 1 config.
- **Qwen base.** Stage 1 for Qwen starts from `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` (see models.md §9).
- **Datasets** are `DatasetDict`s saved with `save_to_disk` and must have a `train` split, plus `dev` (or `test`) for evaluation.

## 3. Stage 1: thinker and projector (`stage1.py`)

### 3.1 What a row looks like

Each row is a conversation: `turns` is a list of `{role, audio, instruction, text}` alternating `user` / `assistant`, starting with `user`. Older rows with `question_audio` and `answer` are turned into one exchange. Optional fields: `id`, `task` (default `chat`).

`user_prompt(turn)` builds each user message:

| User turn | Prompt |
|---|---|
| Audio, `instruction` missing or `None` | `<speech>\nPlease directly answer the questions in the user's speech.` (legacy `USER_PROMPT`) |
| Audio, `instruction == ""` | `<speech>` |
| Audio, non-empty instruction | `<instruction>\n<speech>` |
| No audio (typed) | `<instruction>\n<text>`, or just `<text>` |

`build_prompt_and_labels` applies the chat template (`llama_3`, or `qwen3_5` for a Qwen model, picked from the config unless `--conv-mode` is given) and supervises the body of **every** assistant turn, end-of-turn tokens included. User turns, headers and speech positions get `IGNORE_INDEX`. It raises if the tokenization of a prefix changes when a turn is appended, if the number of `<speech>` tokens differs from the number of audio clips, or if there is no supervised token.

Audio is loaded with `whisper.load_audio`, padded or trimmed to 30 s and turned into a 128-bin log-mel (`--input_type mel`, `--mel_size 128`). A row without audio gets one silent placeholder clip, so every rank runs the projector (ZeRO-2 hangs on unused parameters). Relative audio paths are resolved against `--data-root`.

### 3.2 Model setup

1. The backbone is detected from `--model-path` (`is_qwen3_5`), which picks the config class and the default chat template.
2. Keys of `--model-config` that start with `speech_` or `tokenizer_`, plus `tune_speech_projector`, are copied into the model config. The default file is `configs/config-Llama-3.1-8B-Instruct.json` for both backbones; only these keys are read from it.
3. `--speech-encoder` and `--speech-encoder-type` override the encoder. A `whisper` path must be a file; a `whisper_hf` path must be given.
4. `create_model` loads the LLM in bf16, builds a new projector and attaches the frozen encoder. `tokenizer_model_max_length` is set to `--max_sequence_length`.
5. With `--lora_r > 0`, `add_lora` wraps the model in peft LoRA on every `model.layers.N` attention projection (`self_attn.q/k/v/o_proj`), Qwen's Gated DeltaNet projections (`linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj`) and MLP projection (`mlp.gate/up/down_proj`). The pattern is anchored, so Whisper's own `q/k/v_proj` are never adapted. The projector is set trainable again after wrapping. Trainable parameters: 140,251,648 (Qwen-4B, r=64) and 189,274,112 (Llama-8B, r=64); full fine-tuning of Llama trains 8,051,763,200.

### 3.3 Optimisation

Set in `TrainingArguments` and `omni_speech/train/ds_config.json`:

- AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0.01, gradient clipping 1.0 (from the DeepSpeed config).
- DeepSpeed `WarmupCosineLR`: 1% warmup, cosine down to `cos_min_ratio` 2e-5 of the peak (so 2e-4 ends at 4e-9, as in the 57497 log). This replaces the Trainer's own `cosine` scheduler, because the DeepSpeed config defines one.
- ZeRO stage 2, bf16, seed 3407, logging every 10 steps.
- Gradient checkpointing on (`use_reentrant=False`) unless `--no_gradient_checkpointing`.
- Under transformers 5, `warmup_steps=0.01` replaces `warmup_ratio` and `processing_class` replaces `tokenizer`; both are chosen by signature, so 4.45 still works.

### 3.4 Evaluation and callbacks

With `--eval_steps > 0` (default 250), the dev set is the saved `dev` split cut to its first `--dev_size` rows (default 1,000), or a seeded sample of `test` when there is no `dev` split. `eval_loss` is logged every 250 steps, with `per_device_eval_batch_size` equal to the train micro-batch.

**`SaveOnBestDevCallback`** (added when evaluation is on and `--save_strategy` is not `no`):

- On a new dev-loss minimum it asks the Trainer to save. That checkpoint is **weights only** (`save_only_model`) unless the step is also an epoch end.
- After the save it deletes the previous best checkpoint, unless that one holds a `global_step*` folder (an epoch checkpoint, or one from an older run). So a run keeps one best-dev checkpoint plus every epoch checkpoint.
- On resume it restores the best loss and step from `trainer_state.json`.
- `--early_stopping_patience N` stops training after N evaluations without a new minimum. The default is 0 (off).
- `metric_for_best_model="eval_loss"`, so with `--save_total_limit` the rotation always keeps the best and the latest checkpoint.

**`DevGenerationCallback`** (when `--num_generation_samples > 0`, default 32): after each evaluation it answers the first 32 dev rows of **each task** greedily (`--max_new_tokens`, default 256), spread over the ranks, and scores them with `dev_metrics.py`: `asr_wer`, `st_*_bleu`/`chrf` (sacrebleu-style BLEU and chrF2, no dependencies) and `tts_wer`. Output: `<output_dir>/dev_generations/step-N.jsonl` and `metrics.jsonl`; on W&B `eval/<task>_<metric>` and one `eval/generations_<task>` table per task. These are monitors on 32 rows, not test results.

**Saving with LoRA.** `Stage1Trainer._save` folds every LoRA delta into its weight in fp32 (`merged_state_dict`, without touching the live weights) and saves a plain checkpoint with the same keys as a full fine-tune. Every loader works on it unchanged. Resuming uses the DeepSpeed state in `global_step*`, which still holds the adapters.

### 3.5 `stage1.py` arguments

| Argument | Default | Meaning |
|---|---|---|
| `--model-path` | required | Base LLM (Hub id or folder) or a Stage 1 checkpoint |
| `--model-base` | none | Only for `--is_lora`; ignored otherwise (with a warning) |
| `--model-config` | `configs/config-Llama-3.1-8B-Instruct.json` | Source of the `speech_*` / `tokenizer_*` settings |
| `--speech-encoder` | none | Whisper `.pt` file or Hugging Face folder |
| `--speech-encoder-type` | none | `whisper` or `whisper_hf` |
| `--train-file` | required | Saved `DatasetDict` |
| `--data-root` | none | Base for relative audio paths |
| `--conv-mode` | `llama_3`, or `qwen3_5` for Qwen | Chat template |
| `--input_type` | `mel` | `mel` or `raw` |
| `--mel_size` | 128 | Mel bins |
| `--max_sequence_length` | 4096 | Becomes `tokenizer_model_max_length`; longer sequences are cut after speech expansion |
| `--s2s` | off | Build the S2S class (adds a talker); not used in Stage 1 |
| `--is_lora` | off | `--model-path` is a LoRA adapter folder to merge onto `--model-base` (legacy) |
| `--lora_r` | 0 | LoRA rank; 0 = full fine-tuning |
| `--lora_alpha` | 128 | LoRA alpha |
| `--lora_dropout` | 0.05 | LoRA dropout |
| `--num_train_epochs` | 4 | Epochs (the launcher passes 2) |
| `--max_steps` | -1 | Overrides epochs when > 0 |
| `--train_batch_size` | 1 | Micro-batch per GPU |
| `--gradient_accumulation_steps` | 16 | The launcher computes it from the global batch |
| `--no_gradient_checkpointing` | off | Faster when memory allows (Qwen-4B LoRA: about 2× per micro-step) |
| `--learning_rate` | 2e-5 | Peak LR (the LoRA launcher passes 2e-4) |
| `--dataloader_num_workers` | 2 | Workers per rank |
| `--deepspeed` | `omni_speech/train/ds_config.json` | DeepSpeed config |
| `--report_to` | `wandb` | `none` to disable |
| `--save_strategy` | `epoch` | `epoch` or `no` |
| `--save_total_limit` | none (keep all) | Checkpoint rotation |
| `--eval_steps` | 250 | 0 disables evaluation (and both callbacks) |
| `--early_stopping_patience` | 0 | Evaluations without a new best before stopping; 0 = off |
| `--dev_size` | 1000 | Dev rows used |
| `--dev_seed` | 3407 | Seed for sampling dev from `test` |
| `--num_generation_samples` | 32 | Dev rows generated per task after each eval |
| `--max_new_tokens` | 256 | Length cap for those generations |
| `--resume_from_checkpoint` | none | Full checkpoint to resume |
| `--output_dir` | `saves/stage1` | Run folder (the launcher sets `$CK/latxa_omni_instructs2s_stage1/<job>`) |
| `--run_name` | none | W&B run name |

## 4. Stage 1 launchers

### 4.1 `run_stage1_lora.slurm` (current recipe)

A wrapper: it sets the LoRA variables and `exec`s `run_stage1_latxa_omni_omnivoice.slurm`. Its own `#SBATCH` lines apply: job name `Latxa-Omni-Stage1-LoRA`, 4 GPUs, 2 CPUs and 64 GB per GPU, 4 days, logs `.slurm/latxa-omni-stage1-<job>.{out,err}.log`.

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `${WORK_DIR:-/scratch/$USER}/datasets/latxa_omni_multitask_v2_hf` | Training data |
| `LEARNING_RATE` | `2e-4` | Peak LR |
| `LORA_R` | 64 | Rank |
| `LORA_ALPHA` | 128 | Alpha |
| `LORA_DROPOUT` | 0.05 | Dropout |
| `STAGE1_ARGS` | empty | Extra flags, appended after `--lora_r/--lora_alpha/--lora_dropout` |
| `RUN_NAME` | `latxa_omni_stage1_lora_r${LORA_R}_lr${LEARNING_RATE}` | W&B name; the job id is appended |

Everything else comes from the script below.

### 4.2 `run_stage1_latxa_omni_omnivoice.slurm` (full fine-tuning, and the body of the LoRA run)

`#SBATCH`: job name `Latxa-Omni-Stage1`, `--gres=gpu:4`, `--cpus-per-gpu=2`, `--mem-per-gpu=64GB`, `--time=4-00:00`. It exports `PYTHONPATH=$PWD`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `TORCH_NCCL_BLOCKING_WAIT=1`, `NCCL_TIMEOUT=1800` and `WANDB_PROJECT=latxa-omni`.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` | Base LLM; for Qwen `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` |
| `CONDA_ENV` | `omni-snac` | `omni-qwen` for Qwen |
| `CONDA_ENVS` | `$HOME/.conda/envs` | Where the environments live |
| `SPEECH_ENCODER_MODEL` | required | A file gives type `whisper`; a folder must contain `model.safetensors` and gives `whisper_hf` (and sets `HF_HUB_OFFLINE=1`) |
| `DATASET` | `${WORK_DIR:-/scratch/$USER}/datasets/latxa_omni_stage1_omnivoice_cv_hf` | Must contain `dataset_dict.json` |
| `WORK_DIR` | `/scratch/$USER` | Root for the default dataset and output paths |
| `TRAIN_BATCH_SIZE` | 1 | Micro-batch per GPU |
| `EPOCHS` | 2 | Epochs |
| `EARLY_STOPPING_PATIENCE` | 0 | Off (see §14) |
| `LEARNING_RATE` | `2e-5` | Peak LR (full fine-tuning) |
| `SMOKE` | 0 | 1 = 2-step test (§9) |
| `STAGE1_ARGS` | empty | Extra `stage1.py` flags, e.g. `--no_gradient_checkpointing` for Qwen |
| `RESUME_FROM` | empty | `<run>/checkpoint-N` to resume (§10) |
| `RUN_NAME` | `latxa_omni_stage1_omnivoice_${EPOCHS}ep` | `_<job id>` is appended |

Fixed in the script: global batch **64** (not overridable; `SMOKE=1` sets it to the GPU count), gradient accumulation `64 / (TRAIN_BATCH_SIZE × GPUs)` with integer division, `--max_sequence_length 4096`, and output `${WORK_DIR:-/scratch/$USER}/checkpoints/latxa_omni_instructs2s_stage1/$SLURM_JOB_ID`. The GPU count is `SLURM_GPUS_ON_NODE` (default 4), so `sbatch --gres=gpu:2` changes it. torchrun's rendezvous port is `29400 + jobid % 1000`, so two jobs can share a node.

### 4.3 Commands

```bash
# Qwen3.5-4B, the current recipe (as 57497 and 57592; see §12 for the exact settings)
CONDA_ENV=omni-qwen MODEL_PATH=/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text \
SPEECH_ENCODER_MODEL=$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377 \
DATASET=$DS/latxa_omni_multitask_v3_hf \
STAGE1_ARGS="--no_gradient_checkpointing --dataloader_num_workers 6" \
sbatch --cpus-per-gpu=8 omni_speech/train/run_stage1_lora.slurm

# Latxa-Llama-3.1-8B (as 57411)
SPEECH_ENCODER_MODEL=$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377 \
sbatch omni_speech/train/run_stage1_lora.slurm
```

Six dataloader workers need more than the launcher's 2 CPUs per GPU; the current runs used 8.

## 5. Stage 2: talker (`stage2.py`)

### 5.1 What a row looks like

The Stage 1 fields, plus `answer_snac` (path to an `.npy` of flat SNAC tokens of the **last** assistant turn, written by `dataset_generation/dump_snac_tokens.py`) and, optionally, `answer_snac_len`. For a multi-speaker talker, the last turn's `speaker` field names the voice; empty means the first (default) speaker, and a name not in `talker_speakers` raises.

`--max_units` (default 2460, about 30 s at 82 tokens/s) drops rows whose `answer_snac_len` is larger, in both train and dev. Without an `answer_snac_len` column nothing is filtered.

### 5.2 Model setup

1. The backbone is read from `--model-path`'s `config.json` (`model_type` in `QWEN3_5_MODEL_TYPES`); the chat template defaults to `qwen3_5` or `llama_3`.
2. **From a Stage 1 checkpoint** (`speech_generator_type != "snac_ar"`): the talker settings in `TALKER_CONFIG_KEYS` are copied from `--talker-config`, `talker_base_model` is set to the **resolved** absolute path of `--model-path`, and the decoder is initialised from `--talker-init-from` (embeddings excluded).
3. **From a Stage 2 checkpoint** (`speech_generator_type == "snac_ar"`): the talker settings come from the checkpoint, the talker weights are loaded from it, and `--talker-config` and `--talker-init-from` are ignored. This is how you continue a talker.
4. `--talker-speakers a,b,c` sets `talker_speakers`. If the checkpoint already has a different list, it raises. Continuing a single-speaker talker with a speaker list loads every talker weight and starts only `speaker_embed` fresh (the loader tolerates exactly that missing key).
5. `tune_speech_generator_only = not --tune_llm`. If `talker_attn_implementation` is `flash_attention_2` and flash-attn is not installed (always in `omni-qwen`), it falls back to `sdpa`.
6. Trainable: every `speech_generator.*` parameter; with `--tune_llm` also everything except the speech encoder.

### 5.3 Optimisation

- `Stage2Trainer.create_optimizer`: `torch.optim.AdamW`, betas (0.9, 0.95), weight decay 0.01, two groups: talker at `--learning_rate`, LLM side at `--llm_learning_rate` (only with `--tune_llm`).
- The Trainer's `cosine` schedule with 2% warmup. `ds_config_stage2.json` has no optimizer or scheduler, so these are used. Gradient clipping 1.0 from DeepSpeed; ZeRO-2; bf16.
- Gradient checkpointing is always on (`use_reentrant=False`); there is no flag.
- Seed 3407, logging every 10 steps, `remove_unused_columns=False`.
- The loss is the mean next-token cross-entropy over audio tokens and EOS of the last answer (models.md §6). For Qwen, `accepts_loss_kwargs = False` stops transformers 5 from scaling it by the accumulation steps and GPU count.

### 5.4 Evaluation, saving and callbacks

- Dev: first `--dev_size` (500) rows of `dev` (or a seeded sample of `test`), then the `--max_units` filter (486 rows remain in the current dev set). Evaluation every 500 steps.
- **`DevAudioCallback`** (when `--num_audio_samples > 0`, default 4): after each evaluation, on rank 0, it speaks the first 4 dev answers with teacher-forced text (`synthesize_reference`, `max_tokens=2048`, the row's own speaker for a multi-speaker talker) and writes `<output_dir>/dev_audio/step-N/<id>.wav`; on W&B `eval/audio/<id>`.
- There is no best-dev saving and no early stopping in Stage 2.
- Saves happen once per epoch (`--save_steps 0`) or every `--save_steps` steps; `--save_total_limit 3`.
- **Talker-only checkpoints** (frozen LLM): `Stage2Trainer._save` writes only `speech_generator.*` to `talker.safetensors`, plus `config.json` (with `talker_base_model`), the tokenizer and `training_args.bin`. The DeepSpeed state is saved with `exclude_frozen_parameters=True`, and on resume it is loaded non-strictly. With `--tune_llm` the whole model is saved the normal way.

### 5.5 `stage2.py` arguments

| Argument | Default | Meaning |
|---|---|---|
| `--model-path` | required | Stage 1 checkpoint (new talker) or Stage 2 checkpoint (continue a talker) |
| `--talker-config` | `configs/talker-snac.json` | Talker settings for a new talker |
| `--talker-speakers` | none | Comma-separated voices, default first; makes the talker multi-speaker |
| `--talker-init-from` | none | Pretrained Llama for the decoder (the launcher passes `meta-llama/Llama-3.2-1B-Instruct`); only for a new talker |
| `--train-file` | required | Saved `DatasetDict` with `answer_snac` |
| `--data-root` | none | Base for relative audio and `.npy` paths |
| `--conv-mode` | `llama_3`, or `qwen3_5` for Qwen | Chat template |
| `--input_type` | `mel` | `mel` or `raw` |
| `--mel_size` | 128 | Mel bins |
| `--max_sequence_length` | 4096 | Thinker sequence cap |
| `--max_units` | 2460 | Skip answers longer than this many SNAC tokens (about 30 s) |
| `--tune_llm` | off | Joint training: also train the LLM and projector |
| `--learning_rate` | 2e-4 | Talker LR |
| `--llm_learning_rate` | 1e-5 | LLM LR with `--tune_llm` (the launcher's `JOINT=1` passes 5e-6) |
| `--num_train_epochs` | 3 | Epochs |
| `--max_steps` | -1 | Overrides epochs when > 0 |
| `--train_batch_size` | 4 | Micro-batch per GPU |
| `--gradient_accumulation_steps` | 4 | The launcher computes it from the global batch |
| `--dataloader_num_workers` | 4 | Workers per rank |
| `--deepspeed` | `omni_speech/train/ds_config_stage2.json` | DeepSpeed config |
| `--report_to` | `wandb` | `none` to disable |
| `--save_steps` | 0 | 0 = save once per epoch |
| `--save_total_limit` | 3 | Checkpoint rotation |
| `--save_only_model` | off | Skip the optimizer and resume state (about 15 GB per checkpoint for the 1B talker) |
| `--eval_steps` | 500 | 0 disables evaluation |
| `--dev_size` | 500 | Dev rows |
| `--dev_seed` | 3407 | Seed for sampling dev from `test` |
| `--num_audio_samples` | 4 | Dev answers spoken after each evaluation |
| `--resume_from_checkpoint` | none | Checkpoint to resume |
| `--output_dir` | `saves/stage2` | Run folder (the launcher sets `$CK/latxa_omni_snac_stage2/<job>`) |
| `--run_name` | none | W&B run name |

## 6. Stage 2 launcher (`run_stage2.slurm`)

`#SBATCH`: job name `Latxa-Omni-SNAC-Stage2`, `--gres=gpu:4`, `--cpus-per-gpu=4`, `--mem-per-gpu=64GB`, `--time=4-00:00`, logs `.slurm/latxa-omni-snac-stage2-<job>.{out,err}.log`. It exports `PYTHONPATH=$PWD`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `TORCH_NCCL_BLOCKING_WAIT=1`, `NCCL_TIMEOUT=1800`, `WANDB_PROJECT=latxa-omni-snac` and `HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}`.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | required | Stage 1 or Stage 2 checkpoint. A run folder (no `config.json`) resolves to its **highest-step** checkpoint (`ls -1dv`), not the best-dev one. |
| `DATASET` | required | Dataset with `answer_snac` |
| `CONDA_ENV` | `omni-snac` | `omni-qwen` for a Qwen thinker |
| `CONDA_ENVS` | `$HOME/.conda/envs` | |
| `TALKER_INIT` | `meta-llama/Llama-3.2-1B-Instruct` | Decoder init (the Instruct model is the one in the offline cache; the base 1B is not, which failed 57361) |
| `TRAIN_BATCH_SIZE` | 4 | Micro-batch per GPU |
| `GLOBAL_BATCH_SIZE` | 128 | Gradient accumulation = `GLOBAL / (TRAIN_BATCH_SIZE × GPUs)`, integer division |
| `EPOCHS` | 3 | Epochs |
| `SMOKE` | 0 | 1 = 2-step test (§9) |
| `JOINT` | 0 | 1 adds `--tune_llm --learning_rate 5e-5 --llm_learning_rate 5e-6` (§7) |
| `STAGE2_ARGS` | empty | Extra `stage2.py` flags, e.g. `--talker-speakers ...` or `--save_steps 1000` |
| `RESUME_FROM` | empty | Checkpoint to resume; output goes to its parent folder |
| `WORK_DIR` | `/scratch/$USER` | Root for the output folder |

Integer division matters on 3 GPUs: 128 / (4 × 3) = 10, so the global batch becomes 120 (as in 57634).

```bash
# New talker on a Qwen Stage 1 checkpoint (as 57634)
CONDA_ENV=omni-qwen MODEL_PATH=$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000 \
DATASET=$DS/latxa70b_answers_short_tts/dataset_snac_tts \
sbatch omni_speech/train/run_stage2.slurm

# Continue a single-speaker talker as a multi-speaker one (as 59016)
CONDA_ENV=omni-qwen MODEL_PATH=$CK/latxa_omni_snac_stage2/57634/checkpoint-11859 \
DATASET=$DS/latxa70b_answers_short_tts/dataset_snac_multispk \
STAGE2_ARGS="--talker-speakers maider,antton,aintzane_es,mikel_es,cori_en,phil_en" \
sbatch omni_speech/train/run_stage2.slurm
```

## 7. Joint training (`JOINT=1`, `--tune_llm`)

`JOINT=1` passes `--tune_llm --learning_rate 5e-5 --llm_learning_rate 5e-6`. `MODEL_PATH` should then be a Stage 2 checkpoint, so the talker is not random. What changes:

- The thinker and projector are trainable (all parameters except the encoder). This is **full fine-tuning of the LLM**; `stage2.py` has no LoRA option.
- The forward runs the full causal LM, and the loss is LM loss + `talker_loss_weight` (1.0) × talker loss. The talker gets gradients through the hidden states.
- Checkpoints hold the whole model, not just the talker.

`IDEAL_SETUP.md` §4 plans global batch 64 and "stop at the first text-benchmark regression"; the launcher keeps `GLOBAL_BATCH_SIZE=128` unless you change it. The joint mode is unit-tested (`tests/test_qwen3_5_s2s.py`, talker loss with a trained LLM) but has never been run on the real 4B or 8B, and Stage 3 is "not started" in `IDEAL_SETUP.md` §0. Given how much full fine-tuning forgets (§14), run the text benchmarks before trusting it.

## 8. DeepSpeed configs

| | `ds_config.json` (Stage 1) | `ds_config_stage2.json` (Stage 2) |
|---|---|---|
| ZeRO | stage 2, `overlap_comm`, `contiguous_gradients`, `reduce_bucket_size` 5e8 | same |
| Precision | bf16 | bf16 |
| Gradient clipping | 1.0 | 1.0 |
| Optimizer | AdamW (lr auto, betas 0.9/0.95, eps 1e-8, wd 0.01) | none (from `Stage2Trainer`) |
| Scheduler | `WarmupCosineLR` (`warmup_min_ratio` 0, `cos_min_ratio` 2e-5) | none (Trainer cosine) |
| Other | `activation_checkpointing` block, `aio` block, `zero_allow_untested_optimizer` | `zero_allow_untested_optimizer` |

Micro-batch and accumulation are `auto` (from the Trainer).

## 9. Smoke runs (`SMOKE=1`)

Run one before any real job and after any model change (`AGENTS.md` asks you to report it with the checkpoint used).

| | Stage 1 | Stage 2 |
|---|---|---|
| Global batch | GPU count (1 micro-batch per GPU, no accumulation) | `TRAIN_BATCH_SIZE × GPUs` |
| Flags added | `--max_steps 2 --save_strategy no --report_to none --dataloader_num_workers 0 --eval_steps 1 --dev_size 8 --num_generation_samples 4 --max_new_tokens 16` | `--max_steps 2 --report_to none --dataloader_num_workers 0 --eval_steps 1 --dev_size 8 --num_audio_samples 1 --save_steps 1000000` |
| Saves | Nothing (add `STAGE1_ARGS="--save_strategy epoch"` to test saving and loading) | One checkpoint at the end (58993 wrote an 18 GB `checkpoint-2`; delete it afterwards) |

`STAGE1_ARGS` / `STAGE2_ARGS` are appended after the smoke flags, so they win. Use fewer GPUs and a short limit, for example:

```bash
SMOKE=1 CONDA_ENV=omni-qwen MODEL_PATH=$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000 \
DATASET=<small dataset> sbatch --gres=gpu:1 --time=01:00:00 --job-name=stage2-smoke omni_speech/train/run_stage2.slurm
```

The smoke still loads the whole `DATASET` (with its filters), so a small dataset starts faster. The small sets used before (`claude_scratch/smoke_stage1_tts`) no longer exist.

## 10. Resuming

**Stage 1:** `RESUME_FROM=<run>/checkpoint-N`. The launcher checks that `<checkpoint>/$(cat latest)` exists (a `global_stepN` folder), writes into the same run folder (`dirname $RESUME_FROM`) and passes `--resume_from_checkpoint`. Only epoch checkpoints have that state; best-dev checkpoints are weights only and cannot be resumed. Keep the same `DATASET`, `EPOCHS` and GPU count, or the step count and schedule change. Example from the log: 57389 was cancelled after `checkpoint-7029` and resumed as 57392:

```bash
RESUME_FROM=$CK/latxa_omni_instructs2s_stage1/57389/checkpoint-7029 \
SPEECH_ENCODER_MODEL=... DATASET=$DS/latxa_omni_multitask_v2_hf \
sbatch --job-name=Latxa-Omni-Stage1-v2-resume omni_speech/train/run_stage1_latxa_omni_omnivoice.slurm
```

**Stage 2:** `RESUME_FROM=<run>/checkpoint-N`, plus the same `MODEL_PATH` and `DATASET`. The launcher does not check for the DeepSpeed state; the checkpoint must have its `global_stepN` folder. The frozen thinker is not in that state, so it is rebuilt from `MODEL_PATH` and the state is loaded non-strictly. Resuming from `checkpoint-1` was tested in the Qwen smoke 57442.

Of the current checkpoints, only `57592/checkpoint-15542` and the three 59016 checkpoints can be resumed; the others had their DeepSpeed state deleted.

**Continuing is not resuming.** Passing a Stage 2 checkpoint as `MODEL_PATH` (as 59016 did) loads only its talker weights and starts a new optimizer, a new LR schedule (with warmup) and a new run folder.

## 11. Checkpoint formats and sizes

| Kind | Files | Size |
|---|---|---|
| Stage 1, Qwen-4B, weights only | `model.safetensors` (merged LoRA; also holds the projector and the Whisper encoder), `config.json`, tokenizer, `chat_template.jinja`, `trainer_state.json`, `training_args.bin` | 9.1 GB |
| Stage 1, Qwen-4B, with resume state | the above + `global_stepN/` (LoRA and projector optimizer state), `latest`, `rng_state_*.pth`, `zero_to_fp32.py` | 13 GB |
| Stage 1, Llama-8B, weights only | 4 safetensors shards + the same metadata | 17 GB |
| Stage 1, Llama-8B full fine-tuning, with resume state | + full optimizer state | about 124 GB (`$CK/latxa_omni_instructs2s_stage1/README.md`) |
| Stage 2, talker only | `talker.safetensors` (only `speech_generator.*`), `config.json` with `talker_base_model`, tokenizer, `trainer_state.json`, `training_args.bin`, `scheduler.pt` | 2.1–2.2 GB |
| Stage 2, talker only, with resume state | + `global_stepN/` (frozen weights excluded), `latest`, `rng_state_*.pth` | 18 GB (16 GB of it the DeepSpeed state) |
| Joint | the whole model | not measured |

`trainer_state.json` in each checkpoint has the full loss history (`log_history`), which is the quickest way to see a run's curve without W&B.

## 12. The current runs

All ran on `nej80nv-01113` (H100 80 GB). Exact arguments come from `wandb/run-*/files/wandb-metadata.json`; times from `sacct` and the `train_runtime` line of each log. `.slurm/`, `wandb/` and `claude_scratch/` are all git-ignored, so this section is the only versioned record of them.

### 12.1 Summary

| Job | Stage | Launched with | GPUs | Micro-batch × accumulation × GPUs | Steps | Wall time | Training time | Result |
|---|---|---|---|---|---|---|---|---|
| 57497 | 1, Qwen LoRA, v2 data | `sbatch claude_scratch/qwen_stage1_4gpu.slurm` | 4 | 1 × 16 × 4 = 64 | 14,060 (2 epochs) | 21 h 18 min (2026-11-06 08:52 → 11-07 06:10) | 21.1 h (76,130 s) | Kept `checkpoint-13000`, dev 0.5771 |
| 57592 | 1, Qwen LoRA, v3 data | `sbatch --dependency=afterany:57497 claude_scratch/qwen_stage1_v3.slurm` | 4 | 1 × 16 × 4 = 64 | 15,542 (2 epochs) | 25 h 23 min, of which 238 min waiting for the dataset (11-07 06:10 → 11-08 07:32) | 21.4 h (77,010 s) | Kept `checkpoint-15542`, dev 0.5800. Marked FAILED by "Stale file handle" after training finished. |
| 57634 | 2, talker on 57497-13000 | `sbatch --gres=gpu:3 --job-name=Latxa-Omni-Qwen-Stage2 omni_speech/train/run_stage2.slurm` | 3 | 4 × 10 × 3 = 120 | 11,859 (3 epochs) | 23 h 50 min (11-07 13:26 → 11-08 13:16) | 23.8 h (85,700 s), about 7.2 s/step | Kept `checkpoint-11859`, dev 3.172 |
| 59016 | 2, multi-speaker, continued from 57634 | `sbatch omni_speech/train/run_stage2.slurm` | 4 | 4 × 8 × 4 = 128 | 13,821 (3 epochs) | 20 h 4 min (11-27 11:43 → 11-28 07:47) | 20.0 h (72,070 s), about 5.2 s/step | All 3 epoch checkpoints kept, dev 3.177 (best 3.154 at step 9,000) |

### 12.2 57497: Qwen3.5-4B LoRA on multi-task v2

`claude_scratch/qwen_stage1_4gpu.slurm` (`--account=external --partition=gpu-H100`, 4 GPUs, 8 CPUs and 64 GB per GPU) first ran `claude_scratch/bench_qwen_batching.py` on one GPU, which picked micro-batch 1 (batch 2 ran out of memory on 5-clip rows; log `.slurm/qwen-bench-57497.log`). It then set `CONDA_ENV=omni-qwen`, `MODEL_PATH=/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text`, `TRAIN_BATCH_SIZE=1`, `STAGE1_ARGS="--no_gradient_checkpointing --dataloader_num_workers 6"` and `RUN_NAME=latxa_omni_stage1_qwen3_5_4b_lora_r64_lr2e-4_bs1_nogc`, and called `run_stage1_lora.slurm`. `SPEECH_ENCODER_MODEL` came from the submitting shell. Resulting `stage1.py` call:

```
--model-path /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text
--speech-encoder $CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377 --speech-encoder-type whisper_hf
--train-file $DS/latxa_omni_multitask_v2_hf --train_batch_size 1 --gradient_accumulation_steps 16
--max_sequence_length 4096 --learning_rate 2e-4 --num_train_epochs 2 --early_stopping_patience 0
--output_dir $CK/latxa_omni_instructs2s_stage1/57497 --run_name latxa_omni_stage1_qwen3_5_4b_lora_r64_lr2e-4_bs1_nogc_57497
--lora_r 64 --lora_alpha 128 --lora_dropout 0.05 --no_gradient_checkpointing --dataloader_num_workers 6
```

- Data: 449,862 train rows; 140,251,648 trainable parameters.
- Dev loss: 0.897 at step 250, best 0.5771 at step 13,000 (epoch 1.85), 0.5774 at the end. Average train loss 0.49.
- Dev monitors at the last step (32 rows per task): ASR WER 3.06, st_en BLEU 48.2, st_es BLEU 54.4.
- Speed: about 4.4 s per step of training (log at step 2,522: 4.30 s/step); the tqdm average including evaluations is 5.41 s/step.
- Only `checkpoint-13000` (best dev) is left; the epoch and final checkpoints were deleted later.

### 12.3 57592: Qwen3.5-4B LoRA on multi-task v3

`claude_scratch/qwen_stage1_v3.slurm` (same resources) waited up to 12 h for `$DS/latxa_omni_multitask_v3_hf/dataset_dict.json` (built by `claude_scratch/build_v3_pipeline.sh`), then ran the 57497 recipe with `TRAIN_BATCH_SIZE=1` fixed (no benchmark) and `RUN_NAME=latxa_omni_stage1_qwen3_5_4b_lora_r64_lr2e-4_v3`. The `stage1.py` call is the same as 57497's except `--train-file $DS/latxa_omni_multitask_v3_hf`, the output folder and the run name `latxa_omni_stage1_qwen3_5_4b_lora_r64_lr2e-4_v3_57592`.

- Data: 497,283 train rows (v2 + follow-ups + paralinguistic rows).
- Dev loss: 0.904 at step 250, best 0.5797 at step 14,750, 0.5800 at the end (15,542). Average train loss 0.49.
- Dev monitors at the last step: ASR WER 2.75, st_en BLEU 50.4, st_es BLEU 44.9.
- After training, bash hit "Stale file handle" re-reading the SLURM script, so SLURM marked the job FAILED. The checkpoints are complete. Check them before rerunning anything marked FAILED.
- Left on disk: `checkpoint-15542` with its DeepSpeed state. `checkpoint-14750` (the one in the evaluation tables) was deleted.

### 12.4 57634: Qwen talker

Submitted from the repo with `CONDA_ENV=omni-qwen`, `MODEL_PATH=$CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000` and `DATASET=$DS/latxa70b_answers_short_tts/dataset_snac_tts`, on the only 3 free H100s. `stage2.py` call:

```
--model-path $CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000
--talker-init-from meta-llama/Llama-3.2-1B-Instruct
--train-file $DS/latxa70b_answers_short_tts/dataset_snac_tts
--train_batch_size 4 --gradient_accumulation_steps 10 --num_train_epochs 3
--output_dir $CK/latxa_omni_snac_stage2/57634 --run_name latxa_omni_snac_stage2_57634
```

- Data: 485,521 rows, 474,329 after `--max_units 2460`; 1,113,671,680 trainable parameters. Talker attention fell back to `sdpa`.
- Dev loss: 4.694 at step 500, 3.334 at epoch 1, 3.172 at the end. Average train loss 3.414.
- It replaced 57616, cancelled at step 1,545 because it predated the loss-scaling fix (commit 35f1344): its logged loss was ×30 and every step was clipped.
- Left on disk: `checkpoint-11859` without its DeepSpeed state.

### 12.5 59016: multi-speaker talker (continued from 57634)

Submitted with `CONDA_ENV=omni-qwen`, `MODEL_PATH=$CK/latxa_omni_snac_stage2/57634/checkpoint-11859`, `DATASET=$DS/latxa70b_answers_short_tts/dataset_snac_multispk` and `STAGE2_ARGS="--talker-speakers maider,antton,aintzane_es,mikel_es,cori_en,phil_en"`. `stage2.py` call:

```
--model-path $CK/latxa_omni_snac_stage2/57634/checkpoint-11859
--talker-init-from meta-llama/Llama-3.2-1B-Instruct          (ignored: the checkpoint already has a talker)
--train-file $DS/latxa70b_answers_short_tts/dataset_snac_multispk
--train_batch_size 4 --gradient_accumulation_steps 8 --num_train_epochs 3
--output_dir $CK/latxa_omni_snac_stage2/59016 --run_name latxa_omni_snac_stage2_59016
--talker-speakers maider,antton,aintzane_es,mikel_es,cori_en,phil_en
```

- The thinker loaded from 57634's `talker_base_model` (`/raid/scratch/.../57497/checkpoint-13000`), then the 57634 talker weights; only the 6-row speaker embedding was new (1,113,683,968 trainable parameters).
- Data: 602,016 rows, 589,588 after `--max_units`. In a 1-in-50 sample of train rows, the last turn's speaker is Maider 86%, Antton 9%, and the four Spanish and English voices about 1–2% each.
- Dev loss: 3.305 at step 500 (a fresh talker starts near 4.7), 3.213 at epoch 1, best 3.1535 at step 9,000 (epoch 2), 3.177 at the end. Average train loss 3.105. The dev rows are all Maider and almost the same as 57634's, so it ends level with 57634 (3.172).
- In effect the talker has seen 6 epochs: 3 in 57634 and 3 here, with a new warmup and cosine schedule.
- Needs the uncommitted talker code to load or train.
- Smoke run 58993 (1 GPU, 2 steps, speakers `maider,antton`, on a 64-row set) preceded it.

### 12.6 Baseline runs (for reference)

| Job | Command | Notes |
|---|---|---|
| 57411 | `sbatch omni_speech/train/run_stage1_lora.slurm` (Llama defaults, v2 data) | About 6.15 s/step. Cancelled at epoch 1.68 after 23 h 30 min: dev loss 0.737 vs its best 0.723 at `checkpoint-7000`. |
| 57389 + 57392 | `run_stage1_latxa_omni_omnivoice.slurm` (full FT, LR 2e-5, v2 data); 57389 with patience 4, cancelled at `checkpoint-7029` (12 h 57 min); 57392 resumed it with patience 0 (12 h 17 min) | `checkpoint-14058` is the base of talker 57393. |
| 57393 | `run_stage2.slurm` with `MODEL_PATH=$CK/latxa_omni_instructs2s_stage1/57389` (a run folder, resolved to `checkpoint-14058`), `dataset_snac_tts`, 4 GPUs × 4 × 8 | Cancelled after 7 h 11 min at step ~5,000 of 11,115; `checkpoint-3705` (epoch 1) kept. |

## 13. Weights & Biases

- Entity `ehu`. Stage 1 logs to project `latxa-omni`, Stage 2 to `latxa-omni-snac` (set in the launchers).
- From 57497 (2026-11-06) on, runs log to `https://forge.coreweave.com/wandb/ehu/...`; earlier runs (57389, 57411, 57393) logged to `wandb.ai` (`https://wandb.ai/ehu/...`).

| Job | W&B run |
|---|---|
| 57497 | `https://forge.coreweave.com/wandb/ehu/latxa-omni/runs/ngngvxgv` |
| 57592 | `https://forge.coreweave.com/wandb/ehu/latxa-omni/runs/wdoc0pc6` |
| 57634 | `https://forge.coreweave.com/wandb/ehu/latxa-omni-snac/runs/d3n5ih1d` |
| 59016 | `https://forge.coreweave.com/wandb/ehu/latxa-omni-snac/runs/p8das1c9` |

- Logged: train loss, grad norm and LR every 10 steps; `eval_loss` at each evaluation; Stage 1 per-task dev metrics and generation tables; Stage 2 dev audio (`eval/audio/<id>`).
- Local copies are in `wandb/run-<date>-<id>/` (git-ignored). `files/wandb-metadata.json` has the exact command line, which is how the commands in §12 were recovered.
- `SMOKE=1` sets `--report_to none`.

## 14. Lessons learned

From `docs/logs/MULTITASK_LOG.md`, the early session notes (to 2026-11-02, now folded into these guides) and `docs/plans/IDEAL_SETUP.md` §3–4.

**Epochs and stopping**

- **Two epochs for Stage 1.** Four epochs overfit (56114/56115: dev 0.728 at epoch 2, then about 0.85 and 1.05). Add varied data instead of epochs.
- **Early stopping is off by default.** Dev loss jumps at the start of each new epoch and then falls again. With patience 4, 57347 stopped inside the jump (0.620 → 0.640 → 0.626) and lost the end of the schedule. Runs now finish the cosine schedule, and the best-dev checkpoint is still saved.
- **Which checkpoint to use.** For the full-FT runs the end of training gave better results, so `run_stage2.slurm` takes a run folder's final checkpoint. For the LoRA runs the evidence is mixed: Llama 57411 was worse in epoch 2 (0.737 at epoch 1.68 vs 0.723 at epoch 1.0, and `IDEAL_SETUP.md` §4 says "LoRA overfits in epoch 2"), while Qwen 57497 and 57592 reached their best dev loss late in epoch 2, within 0.0003 of the final one.

**Learning rate and forgetting**

- Full fine-tuning at 2e-5 loses most of the text multiple-choice knowledge (Llama chat-template mean 0.547 base → 0.273–0.284), and more training makes it worse.
- LoRA r=64, alpha 128 at 2e-4 keeps more (0.402) and learns faster (dev 1.305 at step 250 vs 1.534 for full FT). Qwen LoRA keeps 0.494 of base 0.635. A WiSE-FT merge at α 0.7 brings Qwen 57497 back to 0.590 with no speech cost (models.md §13).
- Never regenerate the Latxa-70B answers to fight forgetting (decision of 2026-11-10; see HANDOVER). Use merges, a smaller LoRA footprint or a KL-to-base loss.
- `IDEAL_SETUP.md` §4 target recipe: Stage 1a projector-only at 1e-3 for 1 epoch (not done today; the projector trains with the LoRA), Stage 1b at 2e-4 with global batch 64–128, Stage 2 at 2e-4 (cosine, 2% warmup, about 128 utterances, ≤ 2460 SNAC tokens, about 3 epochs), an optional talker fine-tune at 5e-5, joint at 5e-6 / 5e-5 with global batch 64.

**Qwen3.5 specifics**

- **Gradient checkpointing off.** Without it a micro-step takes 0.189 s per row instead of 0.371 s (benchmark in `.slurm/qwen-bench-57497.log`). Qwen on 2 GPUs with checkpointing took 17 s/step (57477); on 4 GPUs without it, 4.4 s/step. The step is launch-bound (thousands of small LoRA matmuls), not kernel-bound.
- **Memory.** The benchmark measured 41 GiB on the longest rows, but one rank of 57497 peaked at 71.7 GiB (some rows are longer than the benchmark found). Micro-batch 2 runs out of memory on 5-clip rows, so stay at 1.
- **Kernels on Hopper.** `omni-qwen` has `flash-linear-attention==0.5.2` and `tilelang==0.1.15` (`requirements-qwen.txt`). fla 0.6.0 does not import on the GPU nodes (it needs a newer Triton than torch 2.8's 3.4); without fla, transformers silently falls back to a slow PyTorch path. With Triton 3.4, fla's gated delta-rule backward gives wrong gradients on Hopper ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)), and fla uses tilelang for it instead; nothing in this repo selects it. Checked on an H100 against the PyTorch reference: within 0.6% in bf16 (job 57431).
- `causal-conv1d` is not installed (the prebuilt wheels need glibc 2.32; RHEL 8 has 2.28), so the short convolution uses the PyTorch fallback (about 2% of GPU time).
- No flash-attn in `omni-qwen`: the talker uses `sdpa`.
- transformers 5 loss scaling: see `accepts_loss_kwargs` (§5.3).

**Cluster**

- **Submit the replacement before cancelling a job.** When 57411 and 57477 were cancelled, their GPUs went to another user's 16-hour array within seconds.
- **GPUs are not isolated per job** on `nej80nv-01113`: every job sees all 8. A benchmark with `CUDA_VISIBLE_DEVICES=0` used another job's GPU and crashed it. Use the first GPU of your own job's list.
- **Training hangs at step 10** (GPU 0 at 100%, the others at 0%): look for orphaned demo processes with `srun -w <node> nvidia-smi --query-compute-apps=pid,used_memory --format=csv`. py-spy is blocked; use `PYTHONFAULTHANDLER=1` and `kill -ABRT <pid>`.
- **`sbatch --wrap` runs under `sh`,** which has no `pipefail`; wrap scripts in `bash`.
- **"Stale file handle"** at the end of a job can mark a finished run FAILED (57592). Dependencies on `afterok` then never start; clear them with `scontrol update JobId=<id> Dependency=`.
- **`/scratch` quota.** It filled once and killed run 57091. A Stage 2 checkpoint with resume state is 18 GB; delete the DeepSpeed state of finished runs (models.md §14).
- **Offline cache.** Run the tests with `HF_HUB_OFFLINE=1`; a run without it once moved the cached `refs/main` of Latxa-8B to a revision without `config.json`, and offline jobs 57407 and 57408 failed.

## 15. Open questions

- The exact `SPEECH_ENCODER_MODEL`, `DATASET` and `CONDA_ENV` values were not written to any log; they were inferred from the `stage1.py`/`stage2.py` command lines in the W&B metadata and the interpreter path in the error logs.
- Which 64-row dataset smoke run 58993 used is not recorded.
- How W&B is pointed at `forge.coreweave.com` (for example `WANDB_BASE_URL` in the shell profile) is not in the repo. Ask Andoni.
- Whether plain `sbatch` without `--account`/`--partition` works for a new user depends on their SLURM defaults.
- Joint training (§7) has never run on a real model; its memory needs and checkpoint size are unknown.
