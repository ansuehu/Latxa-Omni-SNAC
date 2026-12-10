# Environment guide

This guide covers everything you need before you can train, evaluate or run a demo: the two SLURM clusters, where code, data and checkpoints live, the conda environments and their versions, the environment variables every launcher reads, logs, Weights & Biases, the Hugging Face cache, how hyperion is kept in sync, and how to run the unit tests. It expands the "Access and environment" section of [`../HANDOVER.md`](../HANDOVER.md). Everything here was checked on 2026-12-10 against the scripts, `pip`/`importlib.metadata`, `sacctmgr`, `scontrol` and the files on disk. Things that could not be checked are marked **Open question**. Known failures and their fixes are in [`troubleshooting.md`](troubleshooting.md).

## Contents

1. [Clusters](#1-clusters)
2. [Filesystem layout](#2-filesystem-layout)
3. [Conda environments](#3-conda-environments)
4. [Requirements files](#4-requirements-files)
5. [Working as a different user](#5-working-as-a-different-user)
6. [Environment variables read by the launchers](#6-environment-variables-read-by-the-launchers)
7. [SLURM: logs, job folders, ports](#7-slurm-logs-job-folders-ports)
8. [Weights & Biases](#8-weights--biases)
9. [Hugging Face cache and offline mode](#9-hugging-face-cache-and-offline-mode)
10. [ffmpeg](#10-ffmpeg)
11. [hyperion](#11-hyperion)
12. [Unit tests](#12-unit-tests)
13. [Open questions](#13-open-questions)

## 1. Clusters

| | Main cluster | hyperion |
| --- | --- | --- |
| Host | `itbatera.euskadi.eus` | `hyperion.sw.ehu.es` (ssh alias `hyperion`) |
| User | `andoni.sudupe` | `asudupe` |
| Account / partition | `--account=external --partition=gpu-H100` | `--account=hitz-exclusive --partition=hitz-exclusive --constraint=a100-sxm4` |
| GPUs | One node, `nej80nv-01113.itbatera.euskadi.eus`: 8×H100 80 GB, 224 CPUs, ~2 TB RAM, shared with other users | A100-SXM4 nodes (`hyperion-255`, `hyperion-256` seen in logs) |
| GPU limit | None set in SLURM (QOS `normal` has no TRES limit); in practice 4 per job | At most 4 GPUs at once |
| Home | `/shared/home/andoni.sudupe` (`/home/andoni.sudupe` is a symlink to it) | `/dipc/asudupe` |
| Work dir | `/scratch/andoni.sudupe` | `/scratch/asudupe` |
| Used for | Training, evaluation, demos, NeMo ASR | Latxa-70B generation (vLLM), OmniVoice TTS, some demos |

**Main cluster.** Your SLURM association is `external` on partition `gpu-h100` only (`sacctmgr show assoc user=$USER`). `gpu-H100` is the default partition and `external` the default account, so most launchers carry no `-A`/`-p` and `sbatch` works without them. The `e2e_*.slurm` scripts set `#SBATCH --account=external --partition=gpu-H100` explicitly. There is also a `gpu-A100` partition (node `nej00nv-00993`), but it rejects account `external` (MULTITASK_LOG, 2026-11-07).

- The node has 8 GPUs, but other users' jobs share it. All launchers are written for 4 GPUs (`--gres=gpu:4` for training).
- The driver supports CUDA 12.8. The CUDA 12.8 builds in use are torch 2.8.0+cu128 (`omni-qwen`, `omni-qwen-cc`, `omnivoice`, `nemo`) and vLLM 0.11.0 (`latxa-txat`). `omni-snac` runs torch 2.1.2 built for CUDA 12.1, which also works on this driver.
- The login node has internet access. Whether compute nodes do is an **open question**; all launchers set `HF_HUB_OFFLINE=1` or expect it.
- The OS is RHEL 8.10 with glibc 2.28. That rules out prebuilt wheels that need glibc 2.32 (for example `causal-conv1d`).

**hyperion.** All hyperion scripts in the repo pass the account, partition and constraint explicitly (see `dataset_generation/speakers/run_hyperion.sh`, `omni_speech/serve/run_gradio_demo_hyperion.slurm`). The data-generation `.slurm` files that carry only `#SBATCH --constraint=a100-sxm4` (`expand_instructions.slurm`, `translate_eu_en.slurm`, `followups/*.slurm`, `paralinguistics/generate_emotion_replies.slurm`) were run on hyperion; how account and partition were passed for them is an **open question** (probably `sbatch -A hitz-exclusive -p hitz-exclusive ...` or a default account). See [section 11](#11-hyperion).

Handy aliases from Andoni's `~/.bashrc` on the main cluster:

```bash
alias info='cat /shared/home/monitorizacionhpc/quota_check/info/$(whoami)-quota_data.txt'   # /scratch quota
alias ni='squeue -u ${USER} -O "JobArrayID:.14  ","Name:.30  ","StateCompact:.2  ","TimeUsed:.8      ","ReasonList","GRes:.10   ","Priority:8   ","StartTime"'
srungpu() { srun --pty --overlap --jobid "$1" bash; }   # simplified: a shell inside a running job
```

## 2. Filesystem layout

All paths are on the main cluster unless marked otherwise.

| Short form | Path | What is there |
| --- | --- | --- |
| repo | `/shared/home/andoni.sudupe/Latxa-Omni-SNAC` | This repo. Run everything from here. |
| `LATXA_OMNI_DIR` | `/shared/home/andoni.sudupe/Latxa-Omni` | The predecessor repo, next to this one. Supplies `dataset_generation/omnivoice/` (OmniVoice TTS helpers, `asr_wer.py`, `basque_numbers`, `modulo1y2`). Scripts default to `../Latxa-Omni`. |
| `$CK` | `/scratch/andoni.sudupe/checkpoints` | Checkpoints. Run folders are named after the SLURM job id. |
| `$DS` | `/scratch/andoni.sudupe/datasets` | Datasets, as `datasets.load_from_disk` folders, plus raw audio and SNAC `.npy` files. |
| models | `/scratch/andoni.sudupe/models` | Base models: `Latxa-Llama-3.1-70B-Instruct`, `Latxa-Qwen3.5-4B-text`, `Latxa-3.1-8B-Omni` (old system), `HiFiGAN-Basque-Maider-Antton`, `hifigan`, `hubert_pretrain`, `kmeans`, `vits`. |
| bin | `/scratch/andoni.sudupe/bin` | `ffmpeg` and `ffprobe`, symlinks to `~/.conda/envs/llama-omni/bin/`. |
| Gradio temp | `/scratch/andoni.sudupe/gradio_tmp` | `GRADIO_TEMP_DIR` of `run_gradio_demo.slurm` and `run_gradio_compare.slurm`. |
| demo bundle | `/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542` | Thinker + talker in one folder, kept in home because `/scratch` once went over quota. Copy in `/shared/home/andoni.sudupe/demo_ckpts/`. |
| HF staging | `/shared/home/andoni.sudupe/demo_checkpoints/hf_Latxa-Omni-SNAC-Qwen3.5-4B` | The folder uploaded to `Ansu/Latxa-Omni-SNAC-Qwen3.5-4B`. |
| older demos | `$CK/latxa_omni_snac_demo/` | `talker-57393-3705-on-57411-7000`, `talker-57634-11859-on-57592-14750`, `compare_57261_audio`. |
| HF cache | `/shared/home/andoni.sudupe/.cache/huggingface` | Default cache (`HF_HOME` is not set). See [section 9](#9-hugging-face-cache-and-offline-mode). |
| conda envs | `/shared/home/andoni.sudupe/.conda/envs` | See [section 3](#3-conda-environments). |

Repo folders that are not code:

| Folder | Tracked by git | Contents |
| --- | --- | --- |
| `.slurm/` | No (`.gitignore`) | SLURM logs of jobs launched from this repo |
| `saves/` | No (`.gitignore`) | Evaluation outputs (`saves/forgetting_sweep/<job>/`, `saves/eus_listening/<job>/`, ...) |
| `wandb/` | No (`.gitignore`) | Local W&B run files |
| `claude_scratch/` | No (`.git/info/exclude`) | One-off scripts and probes |
| `.gradio/` | No (untracked; add it to `.gitignore`) | Gradio's local state |

`.git/info/exclude` also hides these files from git, so a fresh clone does not have them: `omni_speech/serve/hyperion_fix_paths.py`, `omni_speech/serve/qwen3_omni_demo.py`, `omni_speech/serve/*_hyperion.slurm`, `omni_speech/evaluate/calculate_wer.py`, `omni_speech/evaluate/latxa_evaluate.*`, `omni_speech/evaluate/transcribe*`. Copy them by hand if you move the checkout.

Runs are launched from both this repo and `../Latxa-Omni`, and each has its own `saves/` and `.slurm/`. For example, the end-to-end outputs are in `../Latxa-Omni/saves/e2e_eval/<model>/`. Search both before deciding a result is missing.

**Disk quotas.**

- `/scratch` is an NFS export of `nej80nv-01113:/raid/scratch` (28 TB, shared). Your quota there is **2,000 GB hard, 1,800 GB alert** (group `aholab`). On 2026-12-10, 965 GB were used. Check with the `info` alias above.
- `/shared/home` is a separate 45 TB filesystem, 94% full on 2026-12-10. Your own home quota is an **open question**.
- A full Stage 1 checkpoint with DeepSpeed optimizer state is about 124 GB; a weights-only one is about 17 GB (`$CK/latxa_omni_instructs2s_stage1/README.md`).

## 3. Conda environments

All environments live in `~/.conda/envs` (the base conda is `/data/environments/conda`). Launchers call `${CONDA_ENVS:-$HOME/.conda/envs}/<env>/bin/python` (or `torchrun`) directly, so you never need to `conda activate` for a job. Andoni's login shell activates `llama-omni` by default (`~/.bashrc`), which is also where `ffmpeg` on `PATH` comes from.

### Environments this repo uses

| Env | Python | Used for | Picked by |
| --- | --- | --- | --- |
| `omni-snac` | 3.10.19 | Llama thinker: Stage 1/2 training, evaluation, demos. Also SNAC dumps, dataset builds, UTMOS, `e2e_score.py summary`, the Whisper ASR in `codeswitch/asr_whisper.py`. Default of every `CONDA_ENV`. | `CONDA_ENV` default; hard-coded in many data and eval scripts |
| `omni-qwen` | 3.10.22 | Qwen3.5 thinker: Stage 1/2 training. Also `eus_listening_qwen_omni.slurm` (Qwen3-Omni). **No Gradio, no FastAPI.** | `CONDA_ENV=omni-qwen` |
| `omni-qwen-cc` | 3.10.22 | Copy of `omni-qwen` plus Gradio 6, FastAPI and `causal-conv1d`. Qwen demos (Gradio and duplex), `e2e_generate.slurm`, `eus_listening_eval.slurm` on Qwen. | `CONDA_ENV=omni-qwen-cc` |
| `omnivoice` | 3.10.22 | OmniVoice 0.2.1 TTS: `synthesize_answers.py`, `followups/synthesize_followups.py` | hard-coded |
| `nemo` | 3.10.22 | NeMo 3.0.0 Basque ASR: `../Latxa-Omni/dataset_generation/omnivoice/asr_wer.py` (via `answers_wer.slurm`, `run_answers_pipeline.sh`, `codeswitch/`, `roman_fix/`, `speakers/`), `e2e_score.py asr` and `e2e_score.py quality` (NISQA, TitaNet) | hard-coded |
| `latxa-txat` | 3.10.19 | vLLM 0.11.0 for Latxa-Llama-3.1-70B: `generate_latxa_answers.py`, `translate_eu_en.py`, `expand_instructions.py`, `followups/generate_followups.py`, `paralinguistics/generate_emotion_replies.py`, `codeswitch/generate_text.py`, the e2e judge (`e2e_judge.slurm`). Also `synthesize_answers.py --prepare/--build` and the SNAC shard merge in `run_answers_pipeline.sh`. | hard-coded |

Key package versions (2026-12-10; "–" means not installed):

| Package | `omni-snac` | `omni-qwen` | `omni-qwen-cc` | `omnivoice` | `nemo` | `latxa-txat` |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 2.1.2 (CUDA 12.1) | 2.8.0+cu128 | 2.8.0+cu128 | 2.8.0+cu128 | 2.8.0+cu128 | 2.8.0 |
| torchaudio | 2.1.2 | 2.8.0+cu128 | 2.8.0+cu128 | 2.8.0+cu128 | 2.8.0+cu128 | 2.8.0 |
| triton | 2.1.0 | 3.4.0 | 3.4.0 | 3.4.0 | 3.4.0 | 3.4.0 |
| transformers | 4.45.0 | 5.18.0 | 5.18.0 | 5.18.0 | 5.19.0 | 4.57.1 |
| tokenizers | 0.20.3 | 0.23.3 | 0.23.3 | 0.23.2 | 0.23.2 | 0.22.1 |
| huggingface-hub | 0.36.0 | 2.4.0 | 2.4.0 | 1.33.0 | 1.33.0 | 0.35.3 |
| accelerate | 0.34.2 | 1.15.0 | 1.15.0 | 1.15.0 | – | – |
| datasets | 4.4.1 | 5.1.0 | 5.1.0 | – | 5.1.0 | 4.3.0 |
| peft | 0.11.1 | 0.21.2 | 0.21.2 | – | – | – |
| deepspeed | 0.15.4 | 0.18.9 | 0.18.9 | – | – | – |
| flash-attn | 2.7.3 | – | – | – | – | – |
| flash-linear-attention (fla-core) | – | 0.5.2 (0.5.2) | 0.5.2 (0.5.2) | – | – | – |
| tilelang | – | 0.1.15 | 0.1.15 | – | – | – |
| causal-conv1d | – | – | 1.6.2.post1 | – | – | – |
| snac | 1.2.1 | 1.2.1 | 1.2.1 | – | – | – |
| openai-whisper | 20250625 | 20250625 | 20250625 | – | – | – |
| gradio | 4.43.0 | – | 6.31.0 | 6.29.1 | – | – |
| vllm | – | – | – | – | – | 0.11.0 |
| nemo_toolkit | – | – | – | – | 3.0.0 | – |
| omnivoice | – | – | – | 0.2.1 | – | – |
| wandb | 0.23.0 | 0.31.0 | 0.31.0 | – | 0.30.0 | – |
| numpy | 1.26.4 | 2.2.6 | 2.2.6 | 2.2.6 | 2.2.6 | 2.2.6 |

Notes on these envs:

- **`omni-snac` needs your user site-packages.** Its `torch` imports `sympy`, which needs `mpmath`, and `mpmath` is only in `~/.local/lib/python3.10/site-packages`. With `PYTHONNOUSERSITE=1` or `python -I`/`-s`, `import torch` fails with `SymPy now depends on mpmath as an external library`. A different user has no such `~/.local`, so install `mpmath` into the env.
- `omni-snac` has FastAPI, uvicorn and `silero_vad`, so the Llama duplex demo runs there. `omni-qwen` has `silero_vad` but no Gradio or FastAPI, so `test_duplex_demo` is skipped there and Qwen demos need `omni-qwen-cc`.
- `omni-snac` has no `jiwer` or `sacrebleu`; that is why `omni_speech/train/dev_metrics.py` computes WER, BLEU and chrF itself.
- fla 0.6.0 does not import on the GPU nodes (it needs a newer Triton than 3.4), so `omni-qwen` pins fla 0.5.2. On Hopper with Triton 3.4, fla's gated delta-rule backward gives wrong gradients ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)); fla then uses tilelang, which was checked against the PyTorch reference (job 57431, within 0.6% in bf16).
- `causal-conv1d` 1.6.2.post1 is installed in `omni-qwen-cc`, but its CUDA extension needs `GLIBC_2.32` (checked with `objdump -T`) and the nodes have glibc 2.28. So it cannot load; Qwen3.5's short convolution uses the PyTorch fallback (about 2% of GPU time, profile 57488). Demos and e2e runs in `omni-qwen-cc` work, so the failed import is handled.
- Gradio 6.31.0 in `omni-qwen-cc` was added on 2026-11-09 together with `mpmath` and `sniffio`. Gradio 5 needs `huggingface_hub<2`, which is why `omni-qwen` (hub 2.4.0) has no Gradio.

### Other envs in `~/.conda/envs`

| Env | What it is |
| --- | --- |
| `omni` | The Latxa-Omni (predecessor) env: torch 2.1.2, transformers 4.45.0, gradio 4.43.0. Used by `../Latxa-Omni` scripts. |
| `llama-omni` | The original LLaMA-Omni env (torch 2.1.2, transformers 4.45.0, gradio 4.43.0, accelerate 0.21.0). Used by `../Latxa-Omni/omni_speech/evaluate/e2e_generate_old.slurm`. Its `bin/` provides `ffmpeg`. |
| `whisper`, `whisper_new` | Python 3.9, transformers 4.36 / 4.38. Not used by this repo; probably the Whisper fine-tuning that produced the speech encoder (**open question**). |
| `hubert`, `mhubert` | HuBERT unit work for the old system. Not used by this repo. |

## 4. Requirements files

`requirements-llama.txt` and `requirements-qwen.txt` describe the two thinker environments. They match `omni-snac` and `omni-qwen` closely:

| | `requirements-llama.txt` | `omni-snac` | `requirements-qwen.txt` | `omni-qwen` |
| --- | --- | --- | --- | --- |
| torch | 2.1.2 | 2.1.2 | 2.8.0 | 2.8.0+cu128 |
| transformers | 4.45.0 | 4.45.0 | 5.18.0 | 5.18.0 |
| accelerate | 0.34.2 | 0.34.2 | 1.15.0 | 1.15.0 |
| deepspeed | 0.15.4 | 0.15.4 | 0.18.9 | 0.18.9 |
| peft | 0.11.1 | 0.11.1 | 0.21.2 | 0.21.2 |
| datasets | 4.4.1 | 4.4.1 | 5.1.0 | 5.1.0 |
| flash-linear-attention | – | – | 0.5.2 | 0.5.2 |
| tilelang | – | – | 0.1.15 | 0.1.15 |
| snac | 1.2.1 | 1.2.1 | 1.2.1 | 1.2.1 |
| gradio | 4.43.0 | 4.43.0 | `>=5` | not installed (see `omni-qwen-cc`: 6.31.0) |

`flash-attn==2.7.3` is an optional extra for the Llama env (`pip install flash-attn==2.7.3 --no-build-isolation`); `omni-snac` has it. The README creates the envs under the names `latxa-omni-llama` and `latxa-omni-qwen`; on this cluster they are called `omni-snac` and `omni-qwen`. There is no requirements file for `omni-qwen-cc`, `omnivoice`, `nemo` or `latxa-txat`.

To rebuild the Qwen env:

```bash
conda create -n omni-qwen python=3.10 -y
~/.conda/envs/omni-qwen/bin/pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
~/.conda/envs/omni-qwen/bin/pip install -r requirements-qwen.txt
```

## 5. Working as a different user

Almost every launcher derives its paths from `$USER` and `$HOME`. If you work under your own account, decide whether to reuse Andoni's files or copy them, then set:

```bash
export CONDA_ENVS=/shared/home/andoni.sudupe/.conda/envs   # or build your own envs
export WORK_DIR=/scratch/andoni.sudupe                     # default is /scratch/$USER
export LATXA_OMNI_DIR=/shared/home/andoni.sudupe/Latxa-Omni
export HF_HOME=/shared/home/andoni.sudupe/.cache/huggingface   # or your own cache, see section 9
export HF_HUB_OFFLINE=1
```

`sbatch` exports your shell's environment to the job, so variables set before `sbatch` reach the script. Permissions: the `$CK` and `$DS` folders and the conda envs are group-writable for `aholab`; `/scratch/andoni.sudupe` itself is `drwxr-xr-x`.

These scripts ignore `WORK_DIR`/`CONDA_ENVS` and need editing (or running as `andoni.sudupe`):

| Script | Hard-coded |
| --- | --- |
| `omni_speech/evaluate/e2e_generate.slurm` | `cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC`; `/home/andoni.sudupe/.conda/envs/${CONDA_ENV:-omni-snac}` |
| `omni_speech/evaluate/e2e_score.slurm`, `e2e_quality.slurm`, `e2e_judge.slurm` | `ENVS=/home/andoni.sudupe/.conda/envs`; `LATXA_OMNI_DIR=/shared/home/andoni.sudupe/Latxa-Omni` (score, quality) |
| `dataset_generation/codeswitch/run_full.sh`, `run_pilot.sh`, `after_hyperion.sh`; `roman_fix/run.sh`; `speakers/after_hyperion.sh` | `DS=/scratch/$USER/datasets` (not `WORK_DIR`) |
| `omni_speech/evaluate/forgetting_sweep.slurm`, `stage1_dev_eval.slurm`, `stage1_best_dev_eval.slurm`, `eus_listening_cascade.slurm`, `serve/run_gradio_compare.slurm`, `dataset_generation/build_multitask.slurm`, `dump_snac_tokens.slurm` | Always `omni-snac` (Llama only; no `CONDA_ENV`) |
| All `*hyperion*` scripts | `/scratch/asudupe/...`, `$HOME/Latxa-Omni-SNAC` on hyperion |
| `omni_speech/evaluate/transcribe*.slurm`, `latxa_evaluate.slurm` | `/dipc/asudupe/...` paths and an e-mail address; legacy, git-excluded |

Andoni's `~/.bashrc` exports an `HF_TOKEN`. Use your own token (`huggingface-cli login` or `export HF_TOKEN=...`); the HiTZ gated datasets (EusListening and others) need access granted to your account.

## 6. Environment variables read by the launchers

Common to most scripts:

| Variable | Default | Read by | Meaning |
| --- | --- | --- | --- |
| `CONDA_ENVS` | `$HOME/.conda/envs` | almost all | Folder that holds the envs. Not read by the `e2e_*.slurm` scripts or the hyperion scripts. |
| `CONDA_ENV` | `omni-snac` | `run_stage1_*.slurm`, `run_stage2.slurm`, `run_gradio_demo.slurm`, `run_duplex_demo.slurm`, `e2e_generate.slurm`, `eus_listening_eval.slurm`, `run_gradio_demo_hyperion.slurm` | Env name inside `CONDA_ENVS`. `omni-qwen` to train Qwen, `omni-qwen-cc` for Qwen demos and evals. |
| `WORK_DIR` | `/scratch/$USER` | training, data and most eval scripts | Root for `checkpoints/`, `datasets/`, `models/`, `gradio_tmp/`, `st_en_latxa/`, `followups_v3/`, `paralinguistic_v3/`. |
| `HF_HUB_OFFLINE` | `1` in `run_stage2.slurm` and the demos (`${HF_HUB_OFFLINE:-1}`); forced to `1` in most eval and data scripts | | See [section 9](#9-hugging-face-cache-and-offline-mode). **Not set** by `run_stage1_latxa_omni_omnivoice.slurm` (unless the speech encoder is a HF folder), `dump_snac_tokens.slurm`, `synthesize_answers.slurm`, `answers_wer.slurm` or `run_answers_pipeline.sh`. Export it yourself. |
| `HF_DATASETS_OFFLINE` | forced to `1` | `forgetting_sweep.slurm`, `eus_listening_eval.slurm` | |
| `LATXA_OMNI_DIR` | `../Latxa-Omni` | `synthesize_answers.py`, `basque_roman.py` (default: `Latxa-Omni` next to the repo), `e2e_score.py`, `answers_wer.slurm`, `run_answers_pipeline.sh` | Checkout of the predecessor repo |
| `SMOKE` | `0` | `run_stage1_*.slurm`, `run_stage2.slurm`, `forgetting_sweep.slurm`, `eus_listening_eval.slurm`, `eus_listening_cascade.slurm`, `eus_listening_qwen_omni.slurm` | `1` runs a tiny version (2 training steps, no W&B, no saving in Stage 1) |
| `SLURM_SUBMIT_DIR` | set by SLURM | almost all | Scripts `cd` there, so submit from the repo root |

Training:

| Variable | Default | Script | Meaning |
| --- | --- | --- | --- |
| `MODEL_PATH` | `HiTZ/Latxa-Llama-3.1-8B-Instruct` | `run_stage1_latxa_omni_omnivoice.slurm` | Thinker to start from. Qwen: `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text`. |
| `SPEECH_ENCODER_MODEL` | required | Stage 1 | A Whisper `.pt` file (`whisper`) or a HF folder with `model.safetensors` (`whisper_hf`, which also sets `HF_HUB_OFFLINE=1`). Current: `$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377`. |
| `DATASET` | `$WORK_DIR/datasets/latxa_omni_stage1_omnivoice_cv_hf` (full FT script), `$WORK_DIR/datasets/latxa_omni_multitask_v2_hf` (LoRA script) | Stage 1 | Must contain `dataset_dict.json`. The current data is `latxa_omni_multitask_v3_hf`; pass it explicitly. |
| `LEARNING_RATE` | `2e-4` (LoRA), `2e-5` (full FT) | Stage 1 | |
| `LORA_R`, `LORA_ALPHA`, `LORA_DROPOUT` | `64`, `128`, `0.05` | `run_stage1_lora.slurm` | |
| `EPOCHS` | `2` | Stage 1 | |
| `EARLY_STOPPING_PATIENCE` | `0` (off) | Stage 1 | |
| `TRAIN_BATCH_SIZE` | `1` | Stage 1 | Micro-batch per GPU. Global batch is fixed at 64. |
| `STAGE1_ARGS` | empty | Stage 1 | Extra `stage1.py` flags, e.g. `--no_gradient_checkpointing` for Qwen |
| `RUN_NAME` | `latxa_omni_stage1_lora_r${LORA_R}_lr${LEARNING_RATE}` (LoRA) | Stage 1 | W&B run name; `_$SLURM_JOB_ID` is appended |
| `RESUME_FROM` | empty | Stage 1, Stage 2 | `<run>/checkpoint-N`; the run keeps writing into that folder. Stage 1 checks for `<ckpt>/$(cat latest)`. |
| `MODEL_PATH` | required | `run_stage2.slurm` | Stage 1 checkpoint, or a run folder (its highest-step checkpoint is used). With `JOINT=1`, a Stage 2 checkpoint. |
| `DATASET` | required | Stage 2 | A dataset written by `dump_snac_tokens.py`. Current: `$DS/latxa70b_answers_short_tts/dataset_snac_multispk`. |
| `TALKER_INIT` | `meta-llama/Llama-3.2-1B-Instruct` | Stage 2 | Must be in the offline HF cache (the base `Llama-3.2-1B` is not) |
| `TRAIN_BATCH_SIZE`, `GLOBAL_BATCH_SIZE`, `EPOCHS` | `4`, `128`, `3` | Stage 2 | |
| `JOINT` | `0` | Stage 2 | `1` adds `--tune_llm --learning_rate 5e-5 --llm_learning_rate 5e-6` |
| `STAGE2_ARGS` | empty | Stage 2 | Extra `stage2.py` flags, e.g. `--talker-speakers maider,antton,aintzane_es,mikel_es,cori_en,phil_en` |

Both training scripts also export `CUDA_DEVICE_MAX_CONNECTIONS=1`, `TORCH_NCCL_BLOCKING_WAIT=1`, `NCCL_TIMEOUT=1800` and a fixed `WANDB_PROJECT` ([section 8](#8-weights--biases)). Outputs go to `$WORK_DIR/checkpoints/latxa_omni_instructs2s_stage1/$SLURM_JOB_ID` and `$WORK_DIR/checkpoints/latxa_omni_snac_stage2/$SLURM_JOB_ID`.

Demos:

| Variable | Default | Script | Meaning |
| --- | --- | --- | --- |
| `MODEL_PATH` | required | `run_gradio_demo.slurm`, `run_duplex_demo.slurm` | Stage 2 checkpoint (a Stage 1 one gives a text-only Gradio demo) |
| `PORT` | `7860` (Gradio), `7861` (duplex) | | |
| `SHARE` | `0` | Gradio | `1` prints a public `gradio.live` link |
| `BENCH` | empty | Gradio | Space-separated WAVs: prints latency and RTF instead of serving |
| `MODELS`, `DEMO`, `LOG_DIR` | see script | `run_gradio_compare.slurm` | `name=<ckpt>` pairs, one GPU each |
| `GRADIO_TEMP_DIR` | set to `$WORK_DIR/gradio_tmp` | Gradio scripts | |

Evaluation (details in [`evaluation.md`](evaluation.md)):

| Variable | Script | Meaning |
| --- | --- | --- |
| `CHECKPOINT`, `ALPHAS` (`0 0.3 0.5 0.7 0.85`), `DATASET` | `forgetting_sweep.slurm` | Base is hard-coded to `HiTZ/Latxa-Llama-3.1-8B-Instruct` |
| `CHECKPOINTS`, `ALPHAS` (`0.7`), `BASE` | `eus_listening_eval.slurm` | |
| `CHECKPOINT` (`final` or `best`), `DATASET` | `stage1_best_dev_eval.slurm` | |
| `MODEL_PATH`, `OUT_DIR`, `PER_GPU` (`1`), `LIMIT`, `GEN_ARGS` | `e2e_generate.slurm` | |

Data generation:

| Variable | Script | Meaning |
| --- | --- | --- |
| `DATASET`, `OUT_DIR`, `MODEL`, `TP` | `generate_latxa_answers.slurm` | `MODEL` defaults to `$WORK_DIR/models/Latxa-Llama-3.1-70B-Instruct`; the script waits until all shards are downloaded |
| `OUT_DIR` | `synthesize_answers.slurm`, `answers_wer.slurm` | |
| `ROOT`, or `DATASET` + `SNAC_DIR` + `OUTPUT_PREFIX` | `dump_snac_tokens.slurm` | |
| `DATASET`, `OUT_DIR`, `REUSE_DIR`, `WER_THRESHOLD` (`0.3`), `TTS_JOB`, `SBATCH_ARGS` | `run_answers_pipeline.sh` | Run with `bash`, not `sbatch --wrap` |
| `CHAT_DATASET`, `OUT` | `build_multitask.slurm` | |
| `TARGET` (`en`), `LIMIT`, `OUT_PREFIX`, `NUM_SHARDS` | `translate_eu_en.slurm` | |
| `SPLIT` (`train`), `LIMIT`, `OUT_PREFIX` | `followups/generate_followups.slurm` | |
| `OUT`, `SHARDS` (`4`), `N_EU`/`N_ES`/`N_EN` (`21000`/`6000`/`3000`), `TEXT_ARGS` | `codeswitch/run_full.sh` | |
| `ROOT`, `SHARDS` | `codeswitch/run_hyperion.sh` | |
| `R`, `PARTS` (`rec,answers`) | `speakers/run_hyperion.sh` | |
| `JOBS` (required), `REMOTE`, `OUT` | `codeswitch/after_hyperion.sh`, `speakers/after_hyperion.sh` | |
| `FIX` | `roman_fix/run.sh` | |

Variables the scripts set for you: `PYTHONPATH=$PWD`, `PYTHONUNBUFFERED=1` (demos, so the `gradio.live` link reaches the log), `TOKENIZERS_PARALLELISM=true` and `VLLM_WORKER_MULTIPROC_METHOD=spawn` (vLLM jobs), `PYTHONNOUSERSITE=1` (`synthesize_followups.slurm`, hyperion scripts). `omni_speech/model/builder.py` sets `TOKENIZERS_PARALLELISM=false` on import.

## 7. SLURM: logs, job folders, ports

From the repo root, before any `sbatch`:

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC
export PYTHONPATH=$(pwd)
mkdir -p .slurm
```

- Every launcher writes `--output`/`--error` to `.slurm/` relative to the submit directory, for example `.slurm/latxa-omni-stage1-<job>.out.log` and `.err.log`, `.slurm/latxa-omni-snac-stage2-<job>.{out,err}.log`, `.slurm/latxa-omni-snac-demo-<job>.{out,err}.log`. If `.slurm/` does not exist, SLURM cannot open the log and the job fails at once with no output.
- Array jobs use `%A_%a` (`.slurm/tts-answers-<array>_<task>.out.log`).
- Scripts submitted from the login node with `--wrap` (in `run_answers_pipeline.sh`, `codeswitch/`, `speakers/`, `roman_fix/`) write `.slurm/<name>-<job>.log`.
- Older runs (before 57250) and the old-system e2e runs logged to `../Latxa-Omni/.slurm/`.
- Checkpoint and output folders are named after the SLURM job id (`$CK/latxa_omni_snac_stage2/59016`, `saves/forgetting_sweep/57396`).
- Training uses `torchrun --rdzv_endpoint=localhost:$((29400 + SLURM_JOB_ID % 1000))`, so two jobs on the node do not clash on the rendezvous port.
- Demo ports: Gradio `7860`, duplex `7861`. From your machine: `ssh -N -L 7860:nej80nv-01113.itbatera.euskadi.eus:7860 <login node>` (for hyperion: `ssh -N -L 7860:<node>:7860 hyperion`). The duplex demo needs `http://localhost:7861` in Chrome, because the browser only gives the microphone to `localhost` or HTTPS.
- Default time limits: training 4 days, demos 8 hours, e2e generation 2 days.

Useful commands:

```bash
squeue -u $USER                                       # your jobs
sacct -j <job> -X -o JobID,JobName%30,State,Elapsed   # how a job ended
srun --pty --overlap --jobid <job> bash               # a shell inside a running job
srun -w nej80nv-01113 nvidia-smi --query-compute-apps=pid,used_memory --format=csv
scontrol update JobId=<job> Dependency=              # clear a dependency that can no longer be met
```

## 8. Weights & Biases

- Entity `ehu`. Stage 1 logs to project `latxa-omni` (`wandb.ai/ehu/latxa-omni`), Stage 2 to `latxa-omni-snac` (`wandb.ai/ehu/latxa-omni-snac`).
- `WANDB_PROJECT` is set with a plain `export` inside `run_stage1_latxa_omni_omnivoice.slurm` and `run_stage2.slurm`, so you cannot override it from outside; edit the script.
- Run names: Stage 1 `<RUN_NAME>_<job>` (for example `latxa_omni_stage1_omnivoice_2ep_57347`), Stage 2 `latxa_omni_snac_stage2_<job>`.
- Login is through `~/.netrc` (Andoni's has a W&B entry). Run `wandb login` under your own account and ask for access to the `ehu` entity.
- `stage1.py` and `stage2.py` default to `--report_to wandb`; `SMOKE=1` passes `--report_to none`. Local run files go to `wandb/` in the repo (git-ignored).
- Stage 1 logs per-task dev metrics (`eval/asr_wer`, `eval/st_en_bleu`, `eval/st_en_chrf`, ...) and generation tables; Stage 2 logs dev audio samples (`--num_audio_samples`).

## 9. Hugging Face cache and offline mode

- `HF_HOME` is not set on the main cluster, so the cache is `~/.cache/huggingface` (`/shared/home/andoni.sudupe/.cache/huggingface`), shared by all envs. It holds, among others, `HiTZ/Latxa-Llama-3.1-8B-Instruct`, `HiTZ/Latxa-Llama-3.1-70B-Instruct`, `HiTZ/Latxa-Qwen3.5-4B`, `meta-llama/Llama-3.2-1B-Instruct` (talker init), `hubertsiuzdak/snac_24khz`, `HiTZ/whisper-large-v3-eu`, `openai/whisper-large-v3`, `Qwen/Qwen3-Omni-30B-A3B-Instruct`, the `HiTZ/composite_corpus_eu_v2.1` parquet files (87 GB) and the Magpie translation.
- Jobs run with `HF_HUB_OFFLINE=1`: models must already be in the cache. Download on the login node first (`huggingface-cli download <repo>`), then submit.
- **Never run anything without `HF_HUB_OFFLINE=1` on the login node unless you mean to download.** An online run moves `refs/main` of a cached repo to the newest hub revision. For `HiTZ/Latxa-Llama-3.1-8B-Instruct`, the newest revision (`864a2e7…`) holds only tokenizer files, so offline jobs can no longer find `config.json`. This happened on 2026-11-05 and again on 2026-11-07, and **`refs/main` still points at `864a2e7…` on 2026-12-10**. The fix is in [`troubleshooting.md`](troubleshooting.md#hugging-face-cache).
- hyperion uses its own caches: `HF_HOME=/scratch/asudupe/hf_home` in the data scripts and `HF_HOME=/scratch/asudupe/latxa-omni-snac/hf_home` in `run_gradio_demo_hyperion.slurm`. They are two different folders.
- Gated datasets need your own token: EusListening (HiTZ), FLORES+ (not used; the public FLORES-200 tarball was used instead).
- The published model is [Ansu/Latxa-Omni-SNAC-Qwen3.5-4B](https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B).

## 10. ffmpeg

Several things shell out to `ffmpeg`: `whisper.load_audio` in Stage 1 data loading (`omni_speech/train/stage1.py`), EusListening audio loading (`eus_listening_data.py`), and Gradio 5/6, which re-encodes every streamed audio chunk. `ffmpeg` must be on `PATH` inside the job.

- On the main cluster, Andoni's login `PATH` has it twice: from the active `llama-omni` env and from `/data/FFmpeg-release-7.1`. `sbatch` exports `PATH`, so jobs find it.
- The launchers do not add it themselves (only the hyperion demo scripts do, with `$ROOT/bin`). If your shell has no `ffmpeg`, run `export PATH=/scratch/andoni.sudupe/bin:$PATH` before `sbatch`.

## 11. hyperion

Layout on hyperion (from the hyperion scripts and MULTITASK_LOG):

| What | Path |
| --- | --- |
| Code | `~/Latxa-Omni-SNAC` and `~/Latxa-Omni` (home is `/dipc/asudupe`) |
| Envs | `/scratch/asudupe/conda-env/{omni-snac,omni-qwen,omnivoice,latxa-txat,nemo}` |
| Work root | `/scratch/asudupe/latxa-omni-snac/` with `checkpoints/`, `hf_home/`, `gradio_tmp/`, `bin/`, `speakers/`, `codeswitch_30k/`, `followups_v3/` |
| HF cache | `/scratch/asudupe/hf_home` (data scripts) |
| ffmpeg | `/scratch/asudupe/latxa-omni-snac/bin` (links to the `llama-omni2` env's binaries) |

- `omni-snac` on hyperion has the same pins as the main cluster's, minus fairseq's `omegaconf==2.0.6`. `omni-qwen` there was copied from the main cluster and has Gradio 5 added.
- hyperion scripts set `PYTHONNOUSERSITE=1`.
- `dataset_generation/codeswitch/run_hyperion.sh` (2026-11-25) says hyperion has no NeMo env, but `dataset_generation/speakers/run_hyperion.sh` (2026-11-26) runs `/scratch/asudupe/conda-env/nemo` and its jobs completed. Assume a `nemo` env exists there now (**open question**: not checked from this session).
- Each `ssh hyperion` prints `module: command not found` from `/dipc/asudupe/.bashrc`; the watcher scripts filter it out. It is harmless.
- Checkpoints copied from the main cluster carry main-cluster paths in `config.json` (`speech_encoder`, `talker_base_model`). Fix them once after copying:

```bash
python omni_speech/serve/hyperion_fix_paths.py <ckpt> [--encoder <whisper dir>] [--base <stage1 ckpt on hyperion>]
# defaults: --encoder /scratch/asudupe/latxa-omni-snac/checkpoints/whisper-encoder-54377
#           --base    /scratch/asudupe/latxa-omni-snac/checkpoints/stage1-57347-4750
```

**Syncing code.** There is no sync script. Code was copied to hyperion by hand when needed, and this has gone wrong once: on 2026-11-09 `omni_speech2s_qwen3_5.py` was stale on hyperion and `omni_speech/model/` had to be re-synced. Before any hyperion job, sync the whole tree from the main cluster, for example:

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC
rsync -av --exclude .git --exclude .slurm --exclude saves --exclude wandb --exclude claude_scratch \
    --exclude .gradio --exclude __pycache__ ./ hyperion:Latxa-Omni-SNAC/
```

This command is a suggestion, not something taken from the logs. Include the git-excluded hyperion files (`hyperion_fix_paths.py`, `*_hyperion.slurm`); a plain `git pull` on hyperion would not bring them.

**Copying data back.** The data that hyperion makes (TTS audio, SNAC tokens, Latxa-70B text) comes back with the watcher scripts, run under `nohup` on the main cluster's login node:

```bash
JOBS=<rec>,<tts>,<asr>,<enc> nohup bash dataset_generation/speakers/after_hyperion.sh > .slurm/spk-after-hyperion.log 2>&1 &
JOBS=<text>,<tts> nohup bash dataset_generation/codeswitch/after_hyperion.sh > .slurm/cs-after-hyperion.log 2>&1 &
```

They poll `sacct` on hyperion every 5 minutes over `ssh -o BatchMode=yes hyperion`, `rsync` the outputs, rewrite `/scratch/asudupe/...` paths in the metadata with `sed`, then build or submit the next steps here. `ssh hyperion` uses the `~/.ssh/config` entry (`HostName hyperion.sw.ehu.es`, `User asudupe`, key `~/.ssh/omarchy_zenbook`). On 2026-12-10 a `BatchMode` ssh from this session was refused (`Permission denied (publickey,...)`), while the same watchers worked on 2026-11-25/26. Check `ssh -o BatchMode=yes hyperion true` before relying on a watcher (**open question**: the key may need an agent or a passphrase).

## 12. Unit tests

Run the suite in both thinker envs before every commit (`AGENTS.md`):

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC
export PYTHONPATH=$(pwd) HF_HUB_OFFLINE=1
~/.conda/envs/omni-snac/bin/python -m unittest discover -s tests -p 'test_*.py'
~/.conda/envs/omni-qwen/bin/python -m unittest discover -s tests -p 'test_*.py'
```

- Always set `HF_HUB_OFFLINE=1` (see [section 9](#9-hugging-face-cache-and-offline-mode)).
- GPU tests are skipped without a GPU. To run them, submit the same command in a 1-GPU job (job 57441 ran 60/60 in `omni-qwen` that way).
- Qwen tests are skipped when transformers has no Qwen3.5 (that is, in `omni-snac`). `test_duplex_demo` is skipped without FastAPI (`omni-qwen`). `test_basque_roman`'s spelling tests need `../Latxa-Omni` (its `modulo1y2` module).
- `test_stage1_dev` and `test_text_turns` take their tokenizer from `LATXA_TOKENIZER` (default `HiTZ/Latxa-Llama-3.1-8B-Instruct`). `test_text_turns` needs it to be a local folder, otherwise it is skipped. Example: `LATXA_TOKENIZER=/scratch/andoni.sudupe/checkpoints/latxa_omni_instructs2s_stage1/57411/checkpoint-7000`.
- `test_snac_talker.py` runs on CPU and does not download SNAC.

Status on 2026-12-10 (login node, no GPU):

- In `omni-qwen`, `test_eus_listening_eval` and `test_stage1_dev` **error** with `LocalEntryNotFoundError` / `OSError: We couldn't connect to 'https://huggingface.co'`. The tokenizer files are in the shared cache, but `refs/main` of `HiTZ/Latxa-Llama-3.1-8B-Instruct` points at a tokenizer-only revision, and transformers 5's `AutoTokenizer` also needs `config.json`. Loading with `revision="1c5b400941581218a960b328d579e87e141292cc"` works. The fix (one line) is in [`troubleshooting.md`](troubleshooting.md#hugging-face-cache); the same broken ref also stops offline `AutoConfig` loads of that model in `omni-snac`.
- The whole suite did not finish within 20 minutes in either env when run on the login node's CPUs (both runs were stopped by `timeout 1200`, with no failure printed up to that point). Run it in a SLURM job instead, for example `sbatch --gres=gpu:1 --time=01:00:00 --output=.slurm/tests-%j.log --wrap "~/.conda/envs/omni-qwen/bin/python -m unittest discover -s tests -p 'test_*.py'"` after exporting `PYTHONPATH` and `HF_HUB_OFFLINE=1`. Which test is slow on CPU is an **open question**.

## 13. Open questions

- Do the main cluster's compute nodes have internet access? (All jobs are run offline, so it has not mattered.)
- How were account and partition passed for the hyperion data jobs whose scripts only carry `--constraint=a100-sxm4`?
- What is the home-directory quota on `/shared/home` (94% full overall)?
- Is there still a NeMo env on hyperion, and does `ssh hyperion` work non-interactively from the login node?
- What were the `whisper` and `whisper_new` envs used for (presumably the Whisper fine-tuning sweep that produced encoder 54377)?
- Is GPU isolation per job still missing on `nej80nv-01113`? On 2026-11-06 every job saw all 8 GPUs ([troubleshooting](troubleshooting.md#gpus-are-not-isolated-between-jobs)).
