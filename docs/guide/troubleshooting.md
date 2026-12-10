# Troubleshooting

This guide lists every failure seen so far in Latxa-Omni-SNAC and how it was fixed or avoided: cluster and SLURM traps, disk quota, environment and package problems, the Hugging Face cache, training, data generation, demos and evaluation, and the model's known limitations. Each entry gives the symptom you will see, the cause and the fix, with the job ids where it happened so you can read the original logs in `.slurm/`. It collects the rules from the early session notes (to 2026-11-02), the failures logged in `docs/logs/MULTITASK_LOG.md`, "Known issues and gotchas" in [`../HANDOVER.md`](../HANDOVER.md) and "Known limitations" in [`../../README.md`](../../README.md). Facts were checked against the scripts and the files on disk on 2026-12-10. Setup itself (envs, paths, variables) is in [`environment.md`](environment.md).

## Contents

1. [First steps when a job fails](#1-first-steps-when-a-job-fails)
2. [Cluster and SLURM](#2-cluster-and-slurm)
3. [Disk quota and storage](#3-disk-quota-and-storage)
4. [Environments and packages](#4-environments-and-packages)
5. [Hugging Face cache](#hugging-face-cache)
6. [Training](#6-training)
7. [Data generation](#7-data-generation)
8. [Demos and serving](#8-demos-and-serving)
9. [Evaluation](#9-evaluation)
10. [Model limitations](#10-model-limitations)
11. [Rules to keep](#11-rules-to-keep)

## 1. First steps when a job fails

1. Read both logs: `.slurm/<name>-<job>.out.log` and `.err.log` (arrays: `<name>-<array>_<task>`). Scripts submitted with `--wrap` write one `.slurm/<name>-<job>.log`.
2. Check how SLURM saw it: `sacct -j <job> -X -o JobID,JobName%30,State,Elapsed,ExitCode`.
3. A FAILED training job may have finished. Look at its checkpoints before you rerun anything (see [Stale file handle](#stale-file-handle-marks-a-finished-job-as-failed)).
4. If a result seems missing, search both repos: runs were launched from this repo and from `../Latxa-Omni`, each with its own `saves/` and `.slurm/`. Example: the forgetting sweep for 57250 is in this repo's `saves/forgetting_sweep/57253/`, while the multi-turn probe results are in `../Latxa-Omni/saves/multiturn_switch_eval/`.
5. For a model change, reproduce with `SMOKE=1` first (2 steps, a few minutes).

## 2. Cluster and SLURM

### Training hangs at step 10

- **Symptom:** a multi-GPU run stops making progress around step 10. `nvidia-smi` shows GPU 0 at 100% and the others at 0%.
- **Cause:** orphaned processes from earlier interactive jobs (demos, workers) still hold the node's GPUs. SLURM does not reap processes left behind by interactive jobs.
- **Fix:** look for them, then kill the ones you own:

```bash
srun -w nej80nv-01113 nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

- **Getting a stack trace:** `py-spy` is blocked on the cluster. Start the job with `PYTHONFAULTHANDLER=1` exported, then send `kill -ABRT <pid>` to the stuck rank; Python prints every thread's stack to the job's `.err.log`. To get a shell on the node of a running job: `srun --pty --overlap --jobid <job> bash`.

### `set: Illegal option -o pipefail` (`sbatch --wrap`)

- **Symptom:** the job fails at once with `set: Illegal option -o pipefail` (57290, `.slurm/short-answers-chain-57290.log`).
- **Cause:** `sbatch --wrap` runs its command under `sh`, which has no `pipefail`.
- **Fix:** run chain scripts directly from the login node with `bash` (they only call `sbatch`), for example `bash dataset_generation/run_answers_pipeline.sh`. Inside `--wrap` strings use only `set -e`, as the repo scripts do. Put anything that needs bash in a `#!/usr/bin/env bash` script and `sbatch` that.

### Rendezvous port clash

- **Symptom:** a second training job on the same node dies at start-up (56116, a duplicate resume, "died on a port clash" per `$CK/latxa_omni_instructs2s_stage1/README.md`).
- **Fix (in place):** the launchers use `--rdzv_endpoint=localhost:$((29400 + SLURM_JOB_ID % 1000))`, so jobs get different ports. Keep this if you write a new launcher. Two jobs whose ids differ by a multiple of 1000 would still clash.

### Stale file handle marks a finished job as FAILED

- **Symptom:** the job ends FAILED, and `.err.log` has `Stale file handle`, after training finished (57592 trained all 15,542 steps, then failed).
- **Cause:** `/scratch` and the home directory are network filesystems. bash re-reads the batch script at the end, and the file handle had gone stale.
- **Fix:** check the run folder. If the last checkpoint and `trainer_state.json` are there, the run is fine. Jobs queued with `--dependency=afterok:<job>` will now wait forever; clear the dependency with `scontrol update JobId=<waiting job> Dependency=` (done for 57645).

### GPUs are not isolated between jobs

- **Symptom:** a job crashes with CUDA OOM although it asked for a whole GPU (57500, `.slurm/latxa-omni-forgetting-57500.err.log`).
- **Cause:** on 2026-11-06, every job on `nej80nv-01113` could see all 8 GPUs. The benchmark inside 57497 set `CUDA_VISIBLE_DEVICES=0`, meaning physical GPU 0, which SLURM had given to 57500. It used up to 72 GiB there.
- **Fix:** never hard-code device numbers. Use the GPUs SLURM gives the job (the first of the job's own list). Whether isolation is still missing is unverified.

### Freed GPUs are gone within seconds

- **Symptom:** after cancelling a job to restart it, the replacement waits for hours.
- **Cause:** the node is shared. On 2026-11-06 the six GPUs freed by cancelling 57411 went to another user's 1-GPU array within seconds.
- **Fix:** submit the replacement before you cancel the old job. To collect GPUs for a multi-GPU job, 1-GPU placeholder jobs were used (57537–57540), and hold jobs that run `afternotok:<job>` to keep GPUs if a run fails (`claude_scratch/gpu_hold.slurm`, `claude_scratch/judge_hold.slurm`).

### Fewer GPUs than the launcher expects

- Only the `gpu-H100` partition is usable; `gpu-A100` rejects account `external` (2026-11-07).
- When only 3 H100s were free, Stage 2 57616/57634 ran on 3 GPUs. The global batch then became 120 instead of 128, because the gradient accumulation is computed as `GLOBAL_BATCH_SIZE / (TRAIN_BATCH_SIZE * GPUS)` with integer division. Pick a global batch that divides evenly, or accept the change.
- Arrays are throttled to 4 tasks at once (`%4`, for example `e2e_generate.slurm` `--array=0-3%4`) so they never take more than 4 GPUs.

### Demos stop after 8 hours

- **Symptom:** `CANCELLED ... DUE TO TIME LIMIT` in a demo log (57818, 58450, 59462).
- **Cause:** `run_gradio_demo.slurm` and `run_duplex_demo.slurm` have `--time=08:00:00`.
- **Fix:** resubmit, or pass `sbatch --time=...`. A `gradio.live` link dies with the job.

## 3. Disk quota and storage

### `/scratch` over quota

- **Symptom:** checkpoint saving fails with `PytorchStreamWriter failed writing file data/1: file write failed` and `safetensors_rust.SafetensorError: Error while serializing: I/O error: Disk quota exceeded (os error 122)`. This killed Stage 2 run 57091. On 2026-11-16 `/scratch` was over quota again, which is why the demo bundle lives in home (`/shared/home/andoni.sudupe/demo_checkpoints/`).
- **The limit:** 2,000 GB hard, 1,800 GB alert, per user (group `aholab`). Check with:

```bash
cat /shared/home/monitorizacionhpc/quota_check/info/$(whoami)-quota_data.txt
```

  On 2026-12-10, 965 GB were used.
- **Sizes to plan for:** a full Stage 1 checkpoint with DeepSpeed optimizer state is about 124 GB; a weights-only one about 17 GB. A Stage 2 talker-only checkpoint is a 2.2 GB `talker.safetensors` plus DeepSpeed state.
- **What can go:** smoke run `$CK/latxa_omni_snac_stage2/58993` (2 steps) and the DeepSpeed states (`global_step*/`) of finished runs. Do not delete the checkpoints listed in [`../HANDOVER.md`](../HANDOVER.md#models-and-checkpoints).
- `$CK/latxa_omni_instructs2s_stage1/README.md` is out of date: it lists `56132_epoch1_best`, `57250` and `57347`, which are no longer on disk, and the merged folder `$CK/latxa_omni_merged/` is gone. Trust `ls`, not that README.

### `/shared/home` is nearly full

The home filesystem (45 TB, shared) was 94% full on 2026-12-10. Keep large outputs on `/scratch`. The per-user home quota is unknown.

## 4. Environments and packages

### `omni-snac`: `SymPy now depends on mpmath`

- **Symptom:** `import torch` fails with `ImportError: SymPy now depends on mpmath as an external library`.
- **Cause:** `mpmath` is only in Andoni's user site-packages (`~/.local/lib/python3.10/site-packages`), not in the env. `PYTHONNOUSERSITE=1`, `python -I` or `python -s` hide it, and other users do not have it.
- **Fix:** `~/.conda/envs/omni-snac/bin/pip install mpmath`, or do not set `PYTHONNOUSERSITE` for `omni-snac` jobs.

### Qwen3.5 runs on the slow PyTorch path

- **Symptom:** no error, but Qwen3.5 is much slower than expected (57415/57416).
- **Cause:** fla 0.6.0 fails to import on the GPU nodes (it needs a newer Triton than torch 2.8's 3.4), and transformers silently falls back to PyTorch.
- **Fix:** keep `flash-linear-attention==0.5.2` (as in `requirements-qwen.txt`). Check with `~/.conda/envs/omni-qwen/bin/python -c "import fla"` on a GPU node. fla's kernels need a GPU, so Qwen3.5 does not run on the login node.

### Wrong gradients from fla on Hopper

fla's gated delta-rule backward gives wrong gradients on Hopper with Triton 3.4 ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)) and refuses to run it; it uses tilelang (0.1.15) instead. This was checked against the PyTorch reference on an H100 (job 57431: outputs and q/k/v/g/beta gradients within 0.6% in bf16). Do not remove tilelang.

### `causal-conv1d` cannot load

The source build fails, and the prebuilt wheels need glibc 2.32 while RHEL 8 has 2.28. `causal-conv1d` 1.6.2.post1 is installed in `omni-qwen-cc`, but its CUDA extension links against `GLIBC_2.32`, so it cannot load. Qwen3.5's short convolution uses the PyTorch fallback, which costs about 2% of GPU time (profile 57488). Nothing to fix.

### No Gradio in `omni-qwen`

Gradio 5 needs `huggingface_hub<2`, and `omni-qwen` has hub 2.4.0, so `omni-qwen` has no Gradio and no FastAPI. Run Qwen demos and the end-to-end generation in `omni-qwen-cc` (Gradio 6.31.0). `test_duplex_demo` is skipped in `omni-qwen` for the same reason.

### Other package notes

- `omni-qwen` has no flash-attn; the talker falls back to sdpa automatically.
- `omni-snac` has no `jiwer` or `sacrebleu`; `omni_speech/train/dev_metrics.py` reimplements WER, BLEU and chrF (checked equal to sacrebleu 2.5.1 and jiwer).
- `Detected kernel version 4.18.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang` is printed by accelerate on these RHEL 8 machines, in both thinker envs. Runs complete despite it; it has not been linked to any hang.
- `You are using a model of type omni_speech_llama to instantiate a model of type omni_speech2s_llama` is expected when Stage 2 loads a Stage 1 checkpoint.

<a id="hugging-face-cache"></a>
## 5. Hugging Face cache

### Offline jobs cannot find `config.json` of Latxa-Llama-8B

- **Symptom:** jobs that load `HiTZ/Latxa-Llama-3.1-8B-Instruct` offline fail with `LocalEntryNotFoundError: Cannot find the requested files in the disk cache` and `OSError: We couldn't connect to 'https://huggingface.co' ...`. In `omni-qwen` (transformers 5) even `AutoTokenizer` fails, which is why `test_eus_listening_eval` and `test_stage1_dev` error there.
- **Cause:** something ran on the login node without `HF_HUB_OFFLINE=1`. That moved `refs/main` of the cached repo to the newest hub revision, `864a2e7ac89d1c889582cdbbd4190aabba86a7f9`, which holds only `special_tokens_map.json`, `tokenizer_config.json` and `tokenizer.json`. The full model is in snapshot `1c5b400941581218a960b328d579e87e141292cc`. It first happened on 2026-11-05 (a unit-test run; Stage 1 jobs 57407 and 57408 failed). It happened again on 2026-11-07 12:17, and **`refs/main` still points at `864a2e7…` on 2026-12-10**. In `omni-snac`, `AutoConfig.from_pretrained("HiTZ/Latxa-Llama-3.1-8B-Instruct")` fails offline today.
- **What it breaks right now:** the default `MODEL_PATH` of the Llama Stage 1 launcher, `BASE` in `forgetting_sweep.slurm`, the default `BASE` of `eus_listening_eval.slurm`, the default 8B model of `eus_listening_cascade.py`, and the two tests above. The Qwen path does not use this cached repo.
- **Fix:**

```bash
echo -n 1c5b400941581218a960b328d579e87e141292cc \
    > ~/.cache/huggingface/hub/models--HiTZ--Latxa-Llama-3.1-8B-Instruct/refs/main
```

- **Prevention:** export `HF_HUB_OFFLINE=1` in every shell you run Python from, tests included. Download on purpose only, with `huggingface-cli download`, and check `refs/main` afterwards.

### Talker init model not in the cache

- **Symptom:** Stage 2 fails at start-up looking for `meta-llama/Llama-3.2-1B` (57361).
- **Cause:** only `meta-llama/Llama-3.2-1B-Instruct` is in the offline cache.
- **Fix (in place):** `run_stage2.slurm` defaults `TALKER_INIT=meta-llama/Llama-3.2-1B-Instruct`, the model 56979, 57251 and 57265 used too.

### Gated data

EusListening (HiTZ) is gated; ask for access with your own HF account. FLORES+ on the Hub is gated with terms that were not accepted, so the public FLORES-200 tarball was used for the translation tests.

## 6. Training

### Stage 1 recipe

The early recipe (to 2026-11-02) trained the full LLM in Stage 1 at learning rate 2e-5. **That is outdated.** The current recipe is LoRA r=64, alpha 128, dropout 0.05, learning rate 2e-4, 2 epochs, global batch 64 on 4 GPUs (`run_stage1_lora.slurm`). Full fine-tuning (`run_stage1_latxa_omni_omnivoice.slurm`, 2e-5) still works but loses much more text knowledge: chat-template text mean 0.273–0.284 against 0.402 for LoRA and 0.547 for base Latxa-8B. In both, Whisper is frozen and the projector is trained in full. Two older lessons still hold:

- **The LLM must be trained.** A projector-only run (55953, 21.5M trainable parameters) plateaued at loss ≈1.1.
- **Two epochs are enough.** Four epochs overfit (train loss 0.04, eval loss 1.05, run 56114/56115). Add unique data (text replay, varied tasks) instead of more epochs.

### Dev loss jumps at every new epoch

- **Symptom:** dev loss rises at the start of each epoch, then falls again. With early-stopping patience 4, 57347 stopped at epoch 1.19 inside such a jump (0.620 → 0.640 → 0.626), and 56132 stopped at epoch 1.24.
- **Fix (in place):** `EARLY_STOPPING_PATIENCE` defaults to 0, so runs reach the end of the cosine schedule, which gives better results. Best-dev weights are still saved. `run_stage2.slurm` and `stage1_best_dev_eval.slurm` take the final (highest-step) checkpoint of a run folder, not the best-dev one.

### Checkpoint kinds and resuming

`SaveOnBestDevCallback` saves weights only (about 17 GB) on each new best dev loss, and a full checkpoint (weights plus DeepSpeed state, about 124 GB for Llama) every epoch. Only a full checkpoint can be resumed: `RESUME_FROM=<run>/checkpoint-N` checks that `<run>/checkpoint-N/$(cat latest)` exists and keeps writing into the same run folder. LoRA checkpoints are saved with the adapters merged into the weights, so they load like full fine-tuning checkpoints; resuming uses the DeepSpeed state in `global_step*`, which keeps the adapters.

### LoRA run crashes on `metric_for_best_model`

- **Symptom:** smoke 57406 crashed because no eval loss was computed.
- **Cause:** the peft wrapper's `forward(*args, **kwargs)` hid `labels` from the Trainer.
- **Fix (in place):** `stage1.py` passes `label_names=["labels"]`.

### Qwen3.5 eval loss about 12.9 from the start

- **Symptom:** a Qwen3.5 run starts at eval loss 12.9 instead of about 2.5 (smokes 57432/57433).
- **Cause:** Qwen3.5 weights are stored as `model.language_model.*` and renamed on load, but transformers 5 skips the renaming for classes defined outside it unless the class name is registered. Every weight stayed random.
- **Fix (in place):** the Qwen classes register the renaming; `tests/test_qwen3_5.py` loads a checkpoint shaped like the real one. If you add a new model class, register it too and check the first eval loss.
- Also under transformers 5: models are built on the meta device, so `create_model` attaches the Whisper encoder after loading.

### Qwen3.5 answers run past the end of the turn

The original Latxa-Qwen3.5-4B has no EOS in its generation config (57416). `extract_qwen3_5_text.py` sets EOS to `<|im_end|>` (248046) and `<|endoftext|>`; always start from the extracted `Latxa-Qwen3.5-4B-text`, not the Hub model.

### Stage 2 loss logged 30 times too high (transformers 5)

- **Symptom:** a Qwen Stage 2 run logs train loss around 120 and eval around 12, and every step is clipped (grad norm about 35) (57616).
- **Cause:** the model's `forward` takes `**kwargs`, so the Trainer assumes the model normalises over gradient accumulation. It then neither divides by the accumulation steps (10) nor stops multiplying by the GPU count (3).
- **Fix (in place, commit 35f1344):** `OmniSpeech2SQwen3_5ForCausalLM.accepts_loss_kwargs = False`. 57616 was cancelled and restarted as 57634. A correct run starts near 11.5 and reaches about 4.0 at epoch 0.26.

### Qwen3.5 Stage 1 is slow

- 57477 on 2 GPUs with gradient checkpointing ran at 17 s/step (about 66 h). The step is launch-bound (thousands of small LoRA matmuls), not kernel-bound (profile 57488).
- **Fix:** `STAGE1_ARGS="--no_gradient_checkpointing"` on 4 GPUs: 4.4 s/step, about 17 h (57497). Micro-batch 2 OOMs on rows with 5 audio clips, so keep `TRAIN_BATCH_SIZE=1`. One rank peaked at 71.7 GiB, so it only just fits in 80 GB.

### Dev metrics come only from one task

If a multi-task dev split is stored task by task, `--dev_size` keeps only the first rows and the run evaluates almost only chat. `build_multitask.py` now shuffles dev with its own seed. Check the task mix of the first rows of any new dev split.

### Talker paired with the wrong thinker

A talker learns the hidden states of the thinker it was trained on. Talker 57393 has twice the WER with a thinker it was not trained on. Always pair talker and thinker as listed in [`../HANDOVER.md`](../HANDOVER.md#models-and-checkpoints); a new thinker needs a new Stage 2 run (about 24 h).

### Talker sizes and lengths

Stage 2 skips answers over 30 s (`--max_units 2460`). With the interleaved layout, `talker_write` must be a multiple of 7, and `talker_write / talker_read` must stay below the real audio-to-text token ratio (`AGENTS.md`).

## 7. Data generation

### Answer audio chain: three bugs at once (57290)

Besides the `pipefail` failure above, the first short-answer chain would have failed in two more ways: `synthesize_answers.py --prepare` had never been run for the output folder, and the `--build` step passed no `--dataset`, so it would have rebuilt from the original `latxa70b_answers_hf`. `run_answers_pipeline.sh` now takes `DATASET` and `REUSE_DIR`, runs a `--prepare` CPU job when `$OUT_DIR/input` is missing (hard-linking the audio of unchanged turns with `--reuse-dir`), and passes `--dataset` to `--build`. It was resubmitted as 57310–57315.

### Missing TTS audio after a sharded run

- **Symptom:** the first follow-up speech run (7916045, hyperion) left 14,446 of 50,664 turns without audio.
- **Cause:** each shard sliced a list of pending turns computed at its own start time, so shards overlapped and skipped turns.
- **Fix (in place):** shards are assigned by a crc32 of the wav name. Build scripts refuse to build while turns are missing; `codeswitch/after_hyperion.sh` refuses when more than 2% of clips are missing.

### vLLM CUDA OOM with Latxa-70B

- **Symptom:** `torch.OutOfMemoryError` inside vLLM's top-k/top-p sampler (56977).
- **Fix:** `generate_latxa_answers.py` defaults to `--gpu-memory-utilization 0.85`; 0.92 hit OOM spikes with fp8 on 2 H100s. Use `--quantization fp8` with TP 2, or bf16 with TP 4.
- `generate_latxa_answers.slurm` waits until every shard of the model is on disk, so you can submit while the model downloads.

### Answers cut off or too long

With `--max-tokens 320`, 8.5% of the first Latxa-70B answers were cut off. `generate_latxa_answers.slurm --retry` re-answers cut-off turns with a "2-3 sentences" prompt, and `--shorten --short-words 60` rewrites cut-off, Markdown or over-60-word answers into `answers.short.shard*.jsonl`, which `--build` prefers. The short answers (job 57287) have 0 cut-offs and a median of 38 words.

### Speech reads markup and digits aloud

- Answers must be in a spoken register without Markdown, or the talker reads it aloud: "\*\*" becomes "izartso" and list numbers become "bat".
- OmniVoice read Roman numerals letter by letter. `basque_roman.py` now spells them before TTS, and `roman_fix/` re-synthesised 2,985 answers.
- Numbers are spelled out for TTS only (`tts_text`); the dataset text keeps digits.

### Bad TTS turns

Synthesised answers go through Basque NeMo ASR; turns over 30% WER (`WER_THRESHOLD=0.3`) are dropped from the SNAC data. On the first answer set that removed 6,259 turns.

### Rebuilding a dataset changed the test splits

- **Symptom:** a trial build (57386) changed the instructions of `test`, `test_mt` and the InstructS2S st_en test.
- **Cause:** reusing `--st-en-train` for a new source changed the shuffle length of the base build.
- **Fix:** each new source has its own size flag (`--latxa-st-en-train`, `--latxa-text-st-en-train`) and its own random generator. After any rebuild, verify that old rows and test splits are byte-identical (done for 57387 and 57388).

### Slow or wrong dataset builds

- Reading whole parquet files of the 87 GB composite corpus was far too slow; the builder reads only the row groups it needs.
- `Sequence(dict)` stored turns as a dict of lists; the feature is now `[TURN]`.

### Templates still to review

The `RECALL` multi-turn templates and the hand-written Basque templates and instructions of the v3 follow-up and paralinguistic data still need review by a native speaker. 12 flagged expanded instructions were dropped (`docs/data/INSTRUCTIONS_REVIEW.md`).

### Old Latxa-Omni re-vocoding

The old system's vocoder crashed on a 4-unit answer (now left silent and logged), and re-vocoding with relative wav paths broke scoring 57701. The vocoder writes absolute paths now.

## 8. Demos and serving

### Gradio 5/6: first spoken answer fails or plays choppily

- **Failure:** Gradio 5 runs every streamed audio chunk through ffmpeg on its own, so the Gradio 4 style stream (one header, then raw PCM) could not be decoded (hyperion demo 7932224). Fix in place: each chunk is sent as a complete WAV, and empty chunks as `None`.
- **Choppy audio, jumpy text:** Gradio 5 re-encodes every piece as its own AAC segment, with a gap at each seam, and each conversion holds up the chat update. Fix in place: audio goes out in segments of at least `--segment-seconds` (1.5 s), after a first segment of `--first-segment-seconds` (0.5 s) so audio does not start 2–3 s after the text.
- **ffmpeg must be on `PATH`** (`/scratch/andoni.sudupe/bin` on the main cluster, `$ROOT/bin` on hyperion).

### Playback pauses on hyperion

The talker runs at RTF about 0.78 on an H100 but about 1.2 on hyperion's A100, so audio comes out slower than real time there. Run live demos on the H100 node.

### Harmless demo log noise

h11 `Content-Length` errors when Gradio serves files (hyperion 7874044); the demo keeps running.

### Wrong prompt or template for older models

- Models trained before the multi-task data need `--legacy-prompt`. `gradio_compare.py` always sets it, and it is the one script that still defaults to `--conv-mode llama_3`; pass `--conv-mode qwen3_5` there for a Qwen model.
- `infer.py`, `gradio_demo.py`, `duplex_demo.py`, `stage1_dev_eval.py`, `eus_listening_eval.py`, `e2e_generate.py` and `speaker_test.py` now pick the template from the checkpoint config. The README and HANDOVER still say to pass `--conv-mode qwen3_5` to `infer.py`; it does no harm.
- A Stage 1 checkpoint (no `snac_ar` talker) loads as a text-only demo.
- Old checkpoints (for example 57347-4750) never saw a typed user turn and translate typed text poorly. The text tasks (`chat_text`, `st_en_text`, `st_es_text`) were added for this.

### Duplex demo

Open it as `http://localhost:7861` through an SSH tunnel (`ssh -N -L 7861:<node>:7861 <login node>`) in Chrome: the browser only gives the microphone to `localhost` or HTTPS. Wear headphones, since echo cancellation does not always remove the assistant's own voice and it then interrupts itself.

### No browser on the cluster

The cluster has no JS runtime and the Chrome tool timed out, so the demo pages could not be checked in a browser from there. Check published pages with `curl` (HTML has the content, media files return 200) or from your own machine.

## 9. Evaluation

Full details are in [`evaluation.md`](evaluation.md). The traps:

- **`forgetting_sweep.slurm`** is Llama only: it hard-codes `omni-snac` and `BASE=HiTZ/Latxa-Llama-3.1-8B-Instruct`. The Qwen merges used `claude_scratch/qwen_wiseft_sweep.slurm`.
- **Text means are not comparable across benchmark sets.** The early forgetting checks (to 2026-11-02) used EusProficiency, EusTrivia, Belebele-eu and XNLI-eu (base 0.549); since 2026-11-04 the set is EusProficiency, EusTrivia, EusReading and EusExams-v2 (base Llama 0.500 plain, 0.547 chat). Base Latxa is re-scored in every sweep; compare with that.
- **Speech losses are not comparable across datasets** (or across tokenizers, so not Llama vs Qwen). Use a task metric.
- **EusListening letter scoring** gave no signal for the full fine-tuning thinkers (57404): every model was at chance (0.311), and answers collapsed onto one letter (57347 picked A 954/981 times).
- **Small samples mislead:** 8 generated rows per task gave WER 4.7 and BLEU 34.9; 300 rows gave 9.37 and 39.58.
- `test_tts` has no text target: its loss 0 and WER 0 mean nothing.
- `PER_GPU>1` in `e2e_generate.slurm` roughly doubles throughput, but latency and RTF of such a run are not comparable.
- UTMOS falls with answer length (3.75 under 5 s, 2.88 over 20 s), and a SNAC round trip alone drops it 3.25 → 2.78. Compare systems on the same test set.
- `--fast-talker` gave no speedup and stays off.

## 10. Model limitations

### Spoken multi-turn: later turns repeat the previous answer

- **Symptom:** in a spoken chat, later turns copy the previous answer, or ignore a topic switch or a question about the conversation. Example replay: "Zein da Espainiako presidentea?" → "Eta zenbat neurtzen du?" → "Neurtu, ez zenbat urte dituen" → "Ze partidukoa da?" gave Qwen 4×"64 urte ditu". The same chat typed is answered well; each recording alone is understood.
- **Ruled out:** serving bugs, weight merging, and transcribing the history (`--history-asr` does not fix it; typed history plus a spoken last turn still repeats). The problem is the current audio turn.
- **Cause:** InstructS2S follow-ups never depend on the earlier turns (they are unrelated questions or templated recall questions). The `cv_mt` augmentation helped on the templated `test_mt` set (recall 94–100% for 56132), but that set uses fixed phrasings, so the problem is not proven solved.
- **Workaround:** `--transcribe-first` in the demo ("Transkribatu lehenik"): the model transcribes the spoken turn, then answers it with the history as text and the transcript on the instruction line.
- **Tried:** v3 context-dependent follow-up data lowered the follow-up loss (0.606 → 0.532) but did not move the end-to-end judge score.
- **Next options:** splice topic switches into 20–30% of the data; contrastive pairs with the same history; a "transcribe then answer" auxiliary task (Step-Audio, SLAM-Omni and GLM-4-Voice do some form of this); distillation. The closest benchmark is ContextDialog (arXiv 2502.19759).
- **Probe set:** 467 conversations in 5 categories (follow-up, topic switch in another voice, switch with demo audio, switch in the same voice, recall), scored with a Latxa judge and a near-copy check: `../Latxa-Omni/omni_speech/evaluate/multiturn_switch_eval.py`, results in `../Latxa-Omni/saves/multiturn_switch_eval/` (jobs 57269–57271, rescore 57293).

### Voice drift

The single-speaker talker has no speaker input and drifts within an answer: speaker similarity (SECS) 0.73 against 0.86 for the old HiFi-GAN system. Most of the gap is the SNAC codec. The multi-speaker talker 59016 adds a learned speaker embedding but has not been evaluated end to end.

### Foreign voices speaking Basque

In the multi-speaker talker, Cori's Basque is mostly wrong words and Mikel's pitch rises on Basque text. The Spanish and English voices only saw short read clips in their own language.

### Text forgetting

Stage 1 still costs text knowledge, even with LoRA. Fight it with WiSE-FT merges (`<ckpt>@<alpha>`, `merge_stage1_with_base.py`), LoRA size or a KL-to-base loss, never by changing the answer targets.

## 11. Rules to keep

- **Do not regenerate or change the Latxa-70B answers.** They are the frozen targets of both stages.
- **Use the LoRA recipe** (r=64, 2e-4, 2 epochs), not the early full fine-tuning at 2e-5.
- **Spoken register, no Markdown** in any answer text.
- **Pair each talker with its thinker.**
- **Always `HF_HUB_OFFLINE=1`**, tests included.
- **`SMOKE=1` before every real run**, and report it for model changes (`AGENTS.md`).
- **Run the unit tests in both environments** (`omni-snac` and `omni-qwen`) before committing.
- **Run chain scripts with `bash`, never inside `sbatch --wrap`.**
- **Submit a replacement before cancelling a job.**
- **Check checkpoints before rerunning a FAILED job.**
- **Watch `/scratch`** with the quota file before long runs; keep 130 GB free per full Stage 1 checkpoint.
