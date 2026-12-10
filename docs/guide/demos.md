# Demos guide

This guide covers every way to run Latxa-Omni-SNAC interactively or on a handful of files: offline inference (`omni_speech/infer/infer.py`), the streaming Gradio demo (`omni_speech/serve/gradio_demo.py`) and its launchers, the side-by-side comparison demo, the hands-free duplex demo with barge-in (`omni_speech/serve/duplex_demo.py`, new and uncommitted), the Qwen3-Omni reference demo, the SNAC codec round trip, and the public sample pages built from `demo_page/`. For each it gives the command, every flag with its default, how it works inside, and what went wrong before (from [`../logs/MULTITASK_LOG.md`](../logs/MULTITASK_LOG.md)). Everything was checked against the code on 2026-12-10; nothing was launched while writing it. Items that could not be checked are marked **Open question**.

## Contents

1. [Which demo to use](#1-which-demo-to-use)
2. [Before you start](#2-before-you-start)
3. [Offline inference: `infer.py`](#3-offline-inference-inferpy)
4. [Streaming Gradio demo: `gradio_demo.py`](#4-streaming-gradio-demo-gradio_demopy)
5. [Comparison demo: `gradio_compare.py`](#5-comparison-demo-gradio_comparepy)
6. [Duplex demo with barge-in: `duplex_demo.py`](#6-duplex-demo-with-barge-in-duplex_demopy)
7. [Qwen3-Omni reference demo](#7-qwen3-omni-reference-demo)
8. [SNAC codec round trip](#8-snac-codec-round-trip)
9. [Public demo pages](#9-public-demo-pages)
10. [History of demo problems and fixes](#10-history-of-demo-problems-and-fixes)
11. [Open questions](#11-open-questions)

## 1. Which demo to use

| You want to | Use | Launcher | GPUs |
| --- | --- | --- | --- |
| Talk to the model in a browser, push-to-talk, with text and streamed speech | `serve/gradio_demo.py` | `serve/run_gradio_demo.slurm` (main cluster), `serve/run_gradio_demo_hyperion.slurm` | 1 |
| Talk hands-free and interrupt the answer | `serve/duplex_demo.py` | `serve/run_duplex_demo.slurm` | 1 |
| Compare two or more (Llama) checkpoints on the same question | `serve/gradio_compare.py` | `serve/run_gradio_compare.slurm` | 1 per model |
| Show what an off-the-shelf SpeechLM does in Basque | `serve/qwen3_omni_demo.py` | `serve/run_qwen3_omni_demo_hyperion.slurm` | 2 A100-80GB |
| Measure time to first audio and real-time factor | `gradio_demo.py --benchmark` | `BENCH="a.wav b.wav"` on `run_gradio_demo.slurm` | 1 |
| Answer a list of audio files, no UI | `infer/infer.py` (Llama) or `demo_page/replay_demo.py` | none | 1 |
| Hear what the codec alone does to speech | `python -m omni_speech.model.speech_generator.snac_codec` | none | 0–1 |
| Publish samples on a web page | `demo_page/replay_demo.py` + `demo_page/build.py` | none | 1 |

**Which checkpoint.** The current demo model is the Qwen v3 thinker 57592-15542 with talker 57634-11859, in the bundle `/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542`. This is the same pair as the Hugging Face release. A bundle is a talker-only folder: symlinks to `$CK/latxa_omni_snac_stage2/57634/checkpoint-11859/{talker.safetensors,chat_template.jinja,tokenizer.json,tokenizer_config.json}` and a `config.json` whose `talker_base_model` points at the thinker (`$CK/latxa_omni_instructs2s_stage1/57592/checkpoint-15542`). So it still needs `/scratch`. `/shared/home/andoni.sudupe/demo_ckpts/` holds another copy made the same way. `$CK` is `/scratch/andoni.sudupe/checkpoints`.

Note that talker 57634 was trained on the hidden states of thinker 57497-13000, not 57592. The pair works (judge 4.35 end to end with 57592-14750), but for the cleanest speech use `$CK/latxa_omni_snac_stage2/57634/checkpoint-11859` itself, which loads thinker 57497-13000. The multi-speaker talker 59016 (`$CK/latxa_omni_snac_stage2/59016/checkpoint-13821`) also runs on 57497-13000 and needs the uncommitted talker code.

## 2. Before you start

From the repo root:

```bash
cd /shared/home/andoni.sudupe/Latxa-Omni-SNAC
export PYTHONPATH=$(pwd)
mkdir -p .slurm
```

**Environments and Gradio versions.** The Gradio major version changes how streamed audio is sent (section 4.2), so pick the environment on purpose:

| Environment | Gradio | FastAPI / uvicorn | silero-vad | Use for |
| --- | --- | --- | --- | --- |
| `omni-snac` (main cluster) | 4.43.0 | yes | 6.2.3 | Llama checkpoints: Gradio demo, comparison demo, duplex demo |
| `omni-qwen-cc` (main cluster) | 6.31.0 | yes | 6.2.3 | Qwen checkpoints: Gradio demo and duplex demo |
| `omni-qwen` (main cluster) | not installed | not installed | 6.2.3 | Offline scripts only; no demo runs in it |
| `/scratch/asudupe/conda-env/omni-qwen` (hyperion) | 5 | | | Qwen Gradio demo and Qwen3-Omni demo on hyperion |
| `/scratch/asudupe/conda-env/omni-snac` (hyperion) | | | | Llama Gradio demo on hyperion |

The hyperion versions come from the log (2026-11-06, 2026-11-09); they could not be checked from here.

**ffmpeg.** Gradio 5 and 6 run every streamed audio segment through ffmpeg, and `demo_page/build.py` uses it to make mp3s. On the main cluster it is in `/scratch/andoni.sudupe/bin` (`ffmpeg`, `ffprobe`). `run_gradio_demo.slurm` does not add it to `PATH`, so export it before `sbatch` (sbatch passes your environment on):

```bash
export PATH=/scratch/andoni.sudupe/bin:$PATH
```

On hyperion, `run_gradio_demo_hyperion.slurm` and `run_qwen3_omni_demo_hyperion.slurm` add `/scratch/asudupe/latxa-omni-snac/bin` themselves.

**Account and partition.** The demo launchers have no `--account` or `--partition` lines for the main cluster. Add them on the command line: `sbatch --account=external --partition=gpu-H100 ...`. The hyperion launchers already set `--account=hitz-exclusive --partition=hitz-exclusive --constraint=a100-sxm4`.

**Reaching a demo.** The node's port is not open to you directly. Either ask for a public Gradio link (`SHARE=1`, Gradio demos only) or open an SSH tunnel and browse to `http://localhost:<port>`:

```bash
ssh -N -L 7860:<node>:7860 <login node>      # Gradio demo
ssh -N -L 7861:<node>:7861 <login node>      # duplex demo
```

The node name is printed at the top of the job log (`Demo on http://<node>:<port>`). The H100 node used so far is `nej80nv-01113`. The browser only allows the microphone on `localhost` or `https`, so a plain `http://<node>:7860` URL cannot record.

**Stop demos properly.** Each demo holds a GPU for up to 8 h (`--time=08:00:00`). An orphaned demo process on a node made training jobs hang at step 10. Cancel demo jobs with `scancel`, and if you start a demo as a step inside another job (`srun --jobid=<job> --overlap ...`), make sure it ends with the job.

**Other files.** `run_gradio_demo.slurm` sets `GRADIO_TEMP_DIR=${WORK_DIR:-/scratch/$USER}/gradio_tmp`. A `.gradio/` folder in the repo root is Gradio's own cache; keep it out of git.

## 3. Offline inference: `infer.py`

Speech in, text and 24 kHz speech out, one question at a time, single turn, no streaming. It uses the model's plain `generate` (text first, then the talker) and decodes the SNAC tokens at the end.

```bash
python omni_speech/infer/infer.py --model-path <stage 2 ckpt> \
    --question-file questions.json --answer-file out/answers.jsonl
```

`questions.json` is a JSON list of `{"id": ..., "speech": <audio path>, ...}` (the LLaMA-Omni format; other keys are ignored).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model-path` | required | Stage 2 checkpoint (talker-only or full) |
| `--question-file` | required | The question list |
| `--answer-file` | required | Output JSONL; audio goes to `wav/<id>.wav` next to it |
| `--conv-mode` | auto | `qwen3_5` if `model_type` is a Qwen3.5 type, else `llama_3` |
| `--mel_size` | 128 | Mel bins of the Whisper input |
| `--temperature` | 0.0 | LLM temperature; 0 is greedy |
| `--top_p` | none | LLM top-p |
| `--max_new_tokens` | 512 | Text tokens per answer |
| `--talker_temperature` | 0.7 | Talker sampling temperature |
| `--speaker` | first in `talker_speakers` | Voice of a multi-speaker talker (uncommitted code) |
| `--max_units` | 4096 | Talker tokens per answer (about 50 s) |

Each output line has `question_id`, `prediction` (text), `prediction_wav` and `num_units`.

Two limits to know:

- **It always uses the old fixed prompt** (`USER_PROMPT`: `<speech>` then "Please directly answer the questions in the user's speech."). Multi-task checkpoints were trained with bare `<speech>` for plain chat, as the Gradio demo sends it. For those, `demo_page/replay_demo.py` (section 9) is closer to how the model is used.
- **It feeds the speech as float16.** Llama checkpoints load in float16, but Qwen checkpoints load in bfloat16 (`builder.load_pretrained_model`). **Open question:** whether `infer.py` runs on a Qwen checkpoint at all; no Qwen run of it is recorded. Use `replay_demo.py` for Qwen.

The README's "add `--conv-mode qwen3_5` for Qwen" is no longer needed: the template is detected from the checkpoint since commit 8e5bea2.

## 4. Streaming Gradio demo: `gradio_demo.py`

### 4.1 How streaming works

One process holds the whole model on one GPU. When a recording stops, the answer starts:

1. **Encode.** The recording is resampled to 16 kHz, padded or cut to 30 s, turned into a 128-bin log-mel and passed through the Whisper encoder and projector (`Assistant.encode`). The features are kept on the CPU in the session state, so earlier turns stay in the prompt.
2. **Think and talk.** `model.stream_generate` decodes the LLM one token at a time with a KV cache. Each answer token's last hidden state goes to the talker one step after the token is sampled. The talker reads conditions as it needs them: `talker_read` 3 text conditions, then `talker_write` 28 audio tokens (4 SNAC frames of 7 tokens), repeated (`configs/talker-snac.json`). So audio starts after a few text tokens.
3. **Decode.** `SnacStreamDecoder` turns the growing token stream into audio. A SNAC frame is 2,048 samples at 24 kHz (about 85 ms). Because the SNAC decoder is non-causal, each decode covers 2 frames already sent (context), the new frames and 2 frames of lookahead, and only the new frames' samples are returned, so the pieces join without seams. The first chunk is 2 frames (`--first-chunk-frames`), later chunks 4 frames (`--chunk-frames`).
4. **Send.** Text and audio are yielded to the browser as they come (section 4.2). At the end, the whole answer is also added to the chat as a playable audio message.

Measured on an H100 over the 5,485 test answers: first text after 149 ms and first audio after 344 ms (median, encoder included), and RTF 0.76 (Qwen 57497 + talker 57634). On a hyperion A100 the RTF is about 1.2, which makes playback pause (log, 2026-11-09). The talker alone needs about 82 tokens/s for real-time playback and gives about 145 tokens/s on an H100.

`queue(default_concurrency_limit=1)`: one answer is generated at a time. Several people can open the page, but they wait for each other.

### 4.2 Gradio 4, 5 and 6

| | Gradio 4 (`omni-snac`) | Gradio 5 (hyperion `omni-qwen`) and 6 (`omni-qwen-cc`) |
| --- | --- | --- |
| Audio transport | One growing WAV: a header with unknown sizes (`0xFFFFFFFF`), then raw 16-bit PCM bytes appended on every yield | Each streamed chunk must be a complete WAV file, because Gradio re-encodes every chunk on its own (as an AAC segment) through ffmpeg |
| Chunk size | Every decoder chunk as it comes | Buffered: a first segment of at least `--first-segment-seconds` (0.5 s), then segments of at least `--segment-seconds` (1.5 s); the rest is flushed at the end |
| Silent yields | `b""` | `None` (an empty chunk would go through ffmpeg) |
| `gr.Chatbot` | `type="messages"` | Gradio 5: `type="messages"`; Gradio 6: no `type=` argument (messages is the only format) |
| ffmpeg needed | no | yes |

The version is read from `gr.__version__` at start-up, so the same code runs in all three. Short segments under Gradio 5+ play with gaps and each conversion holds up the text update; that is why audio is buffered. The cost is that speech only starts once 0.5 s of audio is ready, instead of after the first 2-frame chunk.

`patch_gradio_schema_bug` works around a crash of `gradio_client` 1.3 on boolean JSON schemas (newer pydantic) that broke `launch()` under Gradio 4.

### 4.3 The page

All labels are in Basque.

| Element | What it does |
| --- | --- |
| "Zure galdera" (audio in, microphone or upload) | The answer starts as soon as a recording stops. An uploaded file needs the "Bidali" button. |
| "Erantzuna" (audio out) | Streams and autoplays the answer |
| "Edo idatzi (aukerakoa)" | Type the turn instead of recording it. A typed text wins over a recording left in the box. Enter also sends. |
| "Agindua (aukerakoa)" | Instruction for this turn, prompted as `<instruction>\n<speech>` as in multi-task Stage 1. Empty means plain chat (bare `<speech>`). Examples: `Transkribatu audioa.`, `Itzuli ingelesera esaten dena.`, or `Irakurri ozen testu hau.` with a typed text for TTS. |
| "Testua bakarrik" | Text only: skips the talker and streams text with `TextIteratorStreamer`. Always on, and locked, for a Stage 1 checkpoint (no talker). The talker is trained on chat answers only, so use this for transcription and translation. |
| "Transkribatu lehenik" | Transcribe first (default from `--transcribe-first`). See below. |
| "Bidali" / "Garbitu" | Send / clear the conversation |
| "Ezarpenak" (settings) | LLM temperature (default 0, greedy), LLM top-p (0.9, used only when temperature > 0), talker temperature (0.7), and "Ahotsa" (voice menu, shown only for a multi-speaker talker) |

**Transcribe first.** With spoken follow-ups, both thinkers tend to repeat their previous answer, because no training follow-up depended on the earlier turns. A text history alone does not fix it (log, 2026-11-06). With "Transkribatu lehenik", the demo first transcribes the spoken turn with the same model (instruction `Transkribatu audioa.`, greedy, text only), puts the transcript on the instruction line above `<speech>`, answers, and keeps the turn in the history as text. The transcript is shown in italics under the recording. On the test chat ("Zein da Espainiako presidentea?" → "Eta zenbat neurtzen du?" → …) this removed the repetitions. It adds one text decode before each answer, so the first audio comes later. Use it in every live demo.

**Multi-speaker talkers.** With `talker_speakers` in the checkpoint config (59016: `maider`, `antton`, `aintzane_es`, `mikel_es`, `cori_en`, `phil_en`), the "Ahotsa" menu appears. `--speakers` limits the menu and `--speaker` sets the starting voice. Cori's and Mikel's Basque is poor (HANDOVER, known issues), so offer only the Basque voices to an audience: `--speakers maider,antton`.

### 4.4 Flags

```bash
python omni_speech/serve/gradio_demo.py --model-path <ckpt> [--share] [--transcribe-first]
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model-path` | required | Stage 2 checkpoint (talker-only or full), or a Stage 1 checkpoint (text only) |
| `--legacy-prompt` | off | Empty instructions use the old fixed prompt; only for models trained before the multi-task data |
| `--conv-mode` | auto | `qwen3_5` or `llama_3`, from the checkpoint config |
| `--mel_size` | 128 | Mel bins |
| `--max_new_tokens` | 512 | Text tokens per answer |
| `--max_units` | 4096 | Talker tokens per answer (about 50 s) |
| `--chunk-frames` | 4 | SNAC frames (about 85 ms each) per decoded chunk |
| `--fast-talker` | off | CUDA-graph talker decoding. Gave no speedup (`EVAL_RESULTS.md` §7); keep off. |
| `--speaker` | first in `talker_speakers` | Starting voice of a multi-speaker talker |
| `--speakers` | all | Comma-separated voices to offer in the menu; an unknown name is an error |
| `--first-chunk-frames` | 2 | Frames in the first decoded chunk |
| `--segment-seconds` | 1.5 | Gradio 5+ only: shortest audio segment sent to the browser |
| `--first-segment-seconds` | 0.5 | Gradio 5+ only: shortest first segment (lower starts speech sooner but can stutter) |
| `--host` | `0.0.0.0` | |
| `--port` | 7860 | |
| `--share` | off | Public `gradio.live` link, printed in the job log |
| `--transcribe-first` | off | Default of the "Transkribatu lehenik" checkbox |
| `--benchmark WAV [WAV ...]` | none | Print latency and RTF for these files, then exit (no server) |

`--benchmark` answers each file as a first turn and prints one line per file: time to first text, time to first audio, seconds of speech, total time, RTF, an estimate of talker tokens per second (seconds × 82 / total) and the answer text. There is no warm-up run, so the first file can be slower; pass it twice and ignore the first line.

### 4.5 Launchers

**Main cluster: `run_gradio_demo.slurm`** (1 GPU, 8 CPUs, 64 GB, 8 h). Extra arguments go to `gradio_demo.py`.

```bash
export PATH=/scratch/andoni.sudupe/bin:$PATH
CONDA_ENV=omni-qwen-cc SHARE=1 \
MODEL_PATH=/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542 \
sbatch --account=external --partition=gpu-H100 omni_speech/serve/run_gradio_demo.slurm --transcribe-first

grep -h "gradio.live\|Demo on" .slurm/latxa-omni-snac-demo-<jobid>.*.log
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_PATH` | required | Checkpoint |
| `CONDA_ENV` | `omni-snac` | `omni-qwen-cc` for Qwen |
| `CONDA_ENVS` | `$HOME/.conda/envs` | Where the environments are |
| `PORT` | 7860 | |
| `SHARE` | 0 | 1 adds `--share` |
| `BENCH` | none | Space-separated wav files; runs `--benchmark` instead of serving |
| `WORK_DIR` | `/scratch/$USER` | Parent of `gradio_tmp` |
| `HF_HUB_OFFLINE` | 1 | SNAC (`hubertsiuzdak/snac_24khz`) and the Whisper encoder must be cached |

The script sets `PYTHONUNBUFFERED=1` so the share link reaches the log. Logs: `.slurm/latxa-omni-snac-demo-<jobid>.{out,err}.log`. Loading a talker-only checkpoint prints a load report with the Whisper weights as `UNEXPECTED` and the talker as `MISSING`; this is normal, since the talker is loaded in a second step.

Benchmark only:

```bash
CONDA_ENV=omni-qwen-cc MODEL_PATH=<ckpt> BENCH="q1.wav q1.wav q2.wav" \
sbatch --account=external --partition=gpu-H100 omni_speech/serve/run_gradio_demo.slurm
```

**hyperion: `run_gradio_demo_hyperion.slurm`** (user `asudupe`, 1 A100-SXM4, 8 h). It works from `~/Latxa-Omni-SNAC` on hyperion, a separate copy of the code that must be kept in sync by hand (on 2026-11-09 `omni_speech2s_qwen3_5.py` was stale there).

```bash
ssh hyperion
cd ~/Latxa-Omni-SNAC
PYTHONNOUSERSITE=1 CONDA_ENV=omni-qwen SHARE=1 \
MODEL_PATH=/scratch/asudupe/latxa-omni-snac/checkpoints/<stage 2 ckpt> \
sbatch omni_speech/serve/run_gradio_demo_hyperion.slurm --transcribe-first
```

| Variable | Default |
| --- | --- |
| `MODEL_PATH` | `/scratch/asudupe/latxa-omni-snac/checkpoints/stage1-57347-4750` (an old Llama Stage 1 thinker, text only) |
| `CONDA_ENV` | `omni-snac`, from `/scratch/asudupe/conda-env/` |
| `PORT`, `SHARE`, `BENCH` | as above |

It sets `HF_HOME=/scratch/asudupe/latxa-omni-snac/hf_home`, `GRADIO_TEMP_DIR=/scratch/asudupe/latxa-omni-snac/gradio_tmp` and puts `/scratch/asudupe/latxa-omni-snac/bin` (ffmpeg and ffprobe linked from the llama-omni2 environment) first on `PATH`.

A checkpoint copied from the main cluster still names its Whisper encoder and, for a talker-only checkpoint, its thinker by main-cluster paths. Fix them once:

```bash
python omni_speech/serve/hyperion_fix_paths.py /scratch/asudupe/latxa-omni-snac/checkpoints/<ckpt> \
    --base /scratch/asudupe/latxa-omni-snac/checkpoints/<its stage 1 thinker>
```

| Flag | Default |
| --- | --- |
| `checkpoint` (positional) | required |
| `--encoder` | `/scratch/asudupe/latxa-omni-snac/checkpoints/whisper-encoder-54377` |
| `--base` | `/scratch/asudupe/latxa-omni-snac/checkpoints/stage1-57347-4750` |

The `--base` default is the old Llama thinker. Always pass the thinker the talker belongs to; the script rewrites `talker_base_model` only when the config has one. **Open question:** which checkpoints are currently on hyperion; the hyperion file system could not be checked from here.

## 5. Comparison demo: `gradio_compare.py`

One spoken question, several models answering in parallel, each in its own column with its own history. Each model gets its own GPU (`cuda:0`, `cuda:1`, …) and its own thread. Every question and answer can be logged.

```bash
MODELS="unmerged=<ckpt> merged-0.7=<ckpt>" SHARE=1 \
sbatch --account=external --partition=gpu-H100 omni_speech/serve/run_gradio_compare.slurm
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model NAME=PATH` | required, repeat per model | Stage 2 checkpoints; one GPU each |
| `--conv-mode` | `llama_3` | Not auto-detected here |
| `--mel_size`, `--max_new_tokens`, `--max_units`, `--chunk-frames`, `--first-chunk-frames` | 128, 512, 4096, 4, 2 | As in the Gradio demo |
| `--host`, `--port`, `--share` | `0.0.0.0`, 7860, off | |
| `--log-dir` | none | Keep every question and answer (wav) there, indexed in `log.jsonl` |

| Launcher variable | Default |
| --- | --- |
| `MODELS` | `unmerged=$DEMO/new-thinker-unmerged merged-0.7=$DEMO/new-thinker-merged07`, with `DEMO=${WORK_DIR:-/scratch/$USER}/checkpoints/latxa_omni_snac_demo`. These folders no longer exist; always set `MODELS`. |
| `PORT` | 7860 |
| `LOG_DIR` | `$DEMO/compare_logs/<jobid>` |
| `SHARE` | 0 |

The launcher asks for `--gres=gpu:2`; for more models, pass `--gres=gpu:<n>` to sbatch.

Limits: it is written for the older Llama models. It always sets `--legacy-prompt` and bare-speech turns, defaults to `llama_3`, uses the Gradio 4 audio stream (WAV header plus raw PCM) and passes `type="messages"` to `gr.Chatbot`. So it runs only in `omni-snac` (Gradio 4), which is what the launcher hardcodes. It was used for compare demo 57261 (thinker 57250 with talker 56979, against its α 0.7 merge with talker 57091), whose answers became the first public page (section 9).

## 6. Duplex demo with barge-in: `duplex_demo.py`

New and uncommitted (`serve/duplex_demo.py`, `serve/barge_in.py`, `serve/run_duplex_demo.slurm`, `tests/test_duplex_demo.py`, `tests/test_barge_in.py`). A hands-free page: you just talk, the server detects when your turn ends, and you can talk over the answer to interrupt it. When you interrupt, the stored answer is cut to what you actually heard, so the next turn only sees that part.

### 6.1 Run it

```bash
CONDA_ENV=omni-qwen-cc \
MODEL_PATH=/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542 \
sbatch --account=external --partition=gpu-H100 omni_speech/serve/run_duplex_demo.slurm

# on your laptop
ssh -N -L 7861:<node>:7861 <login node>
# then open http://localhost:7861 in Chrome, press "Hasi" and allow the microphone
```

| Variable | Default |
| --- | --- |
| `MODEL_PATH` | required (a Stage 2 checkpoint; a Stage 1 checkpoint is refused) |
| `CONDA_ENV` | `omni-snac`; use `omni-qwen-cc` for Qwen (`omni-qwen` has no FastAPI or uvicorn) |
| `PORT` | 7861 |
| `HF_HUB_OFFLINE` | 1 |

1 GPU, 8 CPUs, 64 GB, 8 h. Extra arguments go to `duplex_demo.py`. Log: `.slurm/latxa-omni-snac-duplex-<jobid>.{out,err}.log`, starting with `Duplex demo on http://<node>:<port>`.

It uses a WebSocket, not WebRTC, and has no share link, so it only works through an SSH tunnel. The microphone needs `localhost` or `https`. **Wear headphones**: the browser's echo cancellation does not always remove the assistant's own voice, and the echo then counts as you interrupting.

The page buttons: "Hasi" (start: microphone and WebSocket), "Garbitu" (clear the conversation on both sides), and "Ahotsa / Voice" (voice menu, multi-speaker only). The status line shows "entzuten…" (listening), "pentsatzen…" (thinking) and "hizketan…" (speaking). The page follows the system light or dark theme.

### 6.2 How it works

```
browser mic (16 kHz) ──Int16 PCM──► Silero VAD (32 ms chunks) ─► TurnDetector
                                                                   │ start: barge in
                                                                   │ end:   answer
                                                                   ▼
browser speaker (24 kHz) ◄──Int16 PCM── SnacStreamDecoder ◄── stream_generate (thread)
```

1. The page records mono audio at 16 kHz with echo cancellation, noise suppression and automatic gain, and sends it as 16-bit PCM in batches of at least 512 samples.
2. The server cuts it into 512-sample (32 ms) chunks and gives each to the VAD: Silero when `silero-vad` is installed (it is in all three environments), otherwise an energy threshold. Each browser connection gets its own VAD, because Silero keeps a recurrent state.
3. `TurnDetector` turns the per-chunk speech probabilities into events. A turn **starts** after `--min-speech-ms` (250 ms, 8 chunks) of voiced chunks in a row, so breaths, clicks and most echo do not count. It **ends** after `--min-silence-ms` (700 ms, 22 chunks) of silence.
4. The audio of a turn starts with a pre-roll of `--min-speech-ms` + 300 ms (17 chunks, about 0.54 s), so the first syllables, heard before the turn was confirmed, are kept.
5. At the end of the turn, the audio is encoded and the answer is generated in a thread, exactly as in the Gradio demo (same `Assistant`, `stream_generate` and `SnacStreamDecoder`), and streamed back as text messages and raw 24 kHz PCM. The page schedules the PCM pieces back to back, 50 ms ahead.
6. One GPU lock is shared by every connection, so two browsers take turns on the GPU.

**Barge-in.** When a turn starts while an answer is still being generated or played:

1. The server stops generation (a cancel event checked between tokens) and sends `interrupt`.
2. The page stops playback, drops the audio it has not played, and reports how many samples it played (`played`). It counts samples from the scheduled start times and the audio clock minus the output latency.
3. The server maps played samples to SNAC frames (2,048 samples each) and frames to text: `text_lengths[i]` is the number of text tokens that existed when frame `i` was made (`heard_text_tokens`). The stored answer becomes those tokens plus "…", and the server sends `truncated`. The page shows the unheard rest struck through.

The cut is an upper bound: the talker speaks a frame only after reading the text it conditions on, so up to `talker_read` (3) tokens not yet spoken may be kept.

If the answer plays to the end, the page reports `played` when the last piece finishes and the answer is kept whole. The next turn waits for that report for up to `--report-timeout` (3 s); after that it goes ahead without it.

There is no "transcribe first" option in the duplex demo; every turn is answered from its audio with the history as stored. `--instruction` sets one instruction for every turn.

### 6.3 WebSocket protocol

HTTP routes: `GET /` (the page), `GET /speakers` (returns `{"speakers": [...], "current": <name or null>}`), and the WebSocket `/ws`.

Browser to server:

| Message | Meaning |
| --- | --- |
| binary | Microphone audio: mono 16 kHz, little-endian Int16 |
| `{"type": "played", "id": <n>, "samples": <k>}` | How many samples of answer `n` the listener heard. Sent after an interruption, or when the whole answer has played. |
| `{"type": "reset"}` | Forget the conversation (the "Garbitu" button); cancels any answer in flight |
| `{"type": "speaker", "name": <voice>}` | Use this voice from the next answer on. Sent when the socket opens and when the menu changes. Unknown names are ignored. |

Server to browser:

| Message | Meaning |
| --- | --- |
| `{"type": "vad", "speaking": true/false}` | The user's turn started or ended |
| `{"type": "begin", "id": <n>, "user_seconds": <s>}` | Answer `n` starts; the user's turn lasted `s` seconds |
| `{"type": "text", "id": <n>, "text": <all text so far>}` | Answer text, sent again in full after each token |
| binary | Answer audio: mono 24 kHz, little-endian Int16, for the current answer |
| `{"type": "done", "id": <n>, "samples": <k>}` | Generation finished; `k` samples were sent |
| `{"type": "interrupt", "id": <n>}` | The user cut in; stop playback and report `played` |
| `{"type": "truncated", "id": <n>, "text": <kept text>…}` | The stored answer was cut to what was heard |

### 6.4 Voice menu

With a multi-speaker talker the page fetches `/speakers` and shows a menu. Names are shown capitalised, with the language after an underscore spelled out: `aintzane_es` becomes "Aintzane (gaztelania)", `cori_en` "Cori (ingelesa)". The choice applies from the next answer. `--speaker` sets the starting voice and `--speakers` limits the list (checked by `Assistant`).

### 6.5 Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model-path` | required | Stage 2 checkpoint (with the talker) |
| `--legacy-prompt` | off | Old fixed prompt for empty instructions |
| `--conv-mode` | auto | `qwen3_5` or `llama_3` |
| `--instruction` | `""` | Instruction for every turn (empty: just talk) |
| `--mel_size` | 128 | |
| `--max_new_tokens` | 512 | |
| `--max_units` | 4096 | Talker tokens per answer (about 50 s) |
| `--chunk-frames` | 4 | SNAC frames per audio chunk |
| `--first-chunk-frames` | 2 | |
| `--fast-talker` | off | Keep off |
| `--temperature` | 0.0 | LLM temperature |
| `--top-p` | 0.9 | Note the hyphen (the Gradio demo has no such flag; it is a slider there) |
| `--talker-temperature` | 0.7 | Note the hyphen |
| `--speaker` | first voice | Starting voice |
| `--speakers` | all | Voices offered in the menu |
| `--vad-threshold` | 0.5 | Silero speech probability that counts as voiced |
| `--energy-threshold` | -45.0 | dBFS that counts as speech for the energy VAD (only without silero-vad) |
| `--min-speech-ms` | 250 | Speech needed to start a turn or interrupt. Raise it if "mhm" or echo interrupts the answer. |
| `--min-silence-ms` | 700 | Silence that ends a turn. Raise it if the model answers while you pause mid-sentence. |
| `--report-timeout` | 3.0 | Seconds to wait for the page's `played` report before the next answer |
| `--host` | `0.0.0.0` | |
| `--port` | 7861 | |

### 6.6 Past runs

Duplex demo 58450 (2026-11-16, port 7862, 8 h) ran the bundle `talker-57634-11859-on-57592-15542`; it replaced 58447 (57497-13000 with talker 57634 checkpoint-7906, port 7861). A Gradio demo with a share link ran as a step inside the same job (`srun --overlap`, log `.slurm/latxa-omni-snac-demo-in58450.log`), because no other GPU was free.

## 7. Qwen3-Omni reference demo

The original Qwen3-Omni-30B-A3B-Instruct with no Basque training, to show what an off-the-shelf SpeechLM does. Speak or type; it answers in text and, optionally, in speech with Qwen's own talker (English, Chinese and a few other languages, not Basque). Not streamed: the answer appears when complete. The model (about 80 GB in bf16) is spread over every visible GPU with `device_map="auto"`; two A100-80GB hold it with the talker. It reuses the audio-only processor of `evaluate/eus_listening_qwen_omni.py`.

```bash
ssh hyperion
cd ~/Latxa-Omni-SNAC && SHARE=1 sbatch omni_speech/serve/run_qwen3_omni_demo_hyperion.slurm
# without SHARE: ssh -N -L 7862:<node>:7862 hyperion
```

The launcher asks for 2 A100-SXM4 GPUs with 96 GB each for 8 h, uses `/scratch/asudupe/conda-env/omni-qwen`, sets `PYTHONNOUSERSITE=1`, `HF_HOME=/scratch/asudupe/latxa-omni-snac/hf_home`, `HF_HUB_OFFLINE=1` and the ffmpeg path, and takes `PORT` (default 7862) and `SHARE`.

| Flag | Default |
| --- | --- |
| `--model` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| `--system-prompt` | `""` (no system turn) |
| `--max_new_tokens` | 512 |
| `--host`, `--port`, `--share` | `0.0.0.0`, 7862, off |

The page has a "Ahotsez erantzun (ez euskaraz)" checkbox (answer with speech; not in Basque), a voice menu (Ethan, Chelsie, Aiden), and temperature and top-p sliders. It passes `type="messages"` to `gr.Chatbot`, so it does not start under Gradio 6 (`omni-qwen-cc`); run it under Gradio 5. Last run: hyperion job 7913967 on hyperion-255:7862 (2026-11-06).

## 8. SNAC codec round trip

To hear what the codec alone does to a recording (encode to SNAC tokens, decode back to 24 kHz):

```bash
python -m omni_speech.model.speech_generator.snac_codec in.wav out.wav
```

It reads any rate and channel count (channels are averaged, the audio is resampled to 24 kHz), encodes with `hubertsiuzdak/snac_24khz`, flattens to talker tokens (7 per frame, slot × 4096 + code, Orpheus order), decodes, writes `out.wav` and prints `<n> tokens for <s>s -> out.wav`. That is about 82 tokens per second of speech. It runs on the GPU if one is visible, otherwise on the CPU. Run it in any environment with the `snac` package and the cached model.

On the 5,406 test answers, a round trip alone drops UTMOS from 3.25 to 2.78 and speaker similarity from 0.80 to 0.71 (`EVAL_RESULTS.md` §6). The talker is at that level already, so the codec is the ceiling.

## 9. Public demo pages

There are two sample pages from this project, both in the GitHub Pages repo `ansuehu/ansuehu.github.io` (checkout at `/shared/home/andoni.sudupe/ansuehu.github.io`, level with its last fetch of `origin/main`):

| URL | Folder | Built from | Content |
| --- | --- | --- | --- |
| https://ansuehu.github.io/Latxa-Omni-SNAC/ | `Latxa-Omni-SNAC/` | Answers of the comparison demo 57261, not `demo_page/` | 2026-11-02 (commit 1111ff1). "Spoken answers with SNAC": thinker 57250-5500 with talker 56979, against the same thinker merged α 0.7 with talker 57091, side by side. |
| https://ansuehu.github.io/Latxa-Omni-SNAC-Qwen/ | `Latxa-Omni-SNAC-Qwen/` | `demo_page/replay_demo.py` + `demo_page/build.py` | 2026-11-07 (commit 39da18e). The same 11 questions answered by Latxa-Qwen3.5-4B "with an early SNAC talker (run 57591, step 400)". |

Both pages show older models. Neither has talker 57634 or the v3 thinker, so they are worse than the current demo. Rebuilding the Qwen page with the current bundle is a quick win:

```bash
export PATH=/scratch/andoni.sudupe/bin:$PATH   # ffmpeg, for the mp3s
# 1. Answer the questions through the demo's Assistant, keeping each conversation's history (1 GPU, omni-qwen-cc)
python demo_page/replay_demo.py \
    --model-path /shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542 \
    --questions demo_page/questions_snac_demo.json --answer-file <tmp>/answers.jsonl
# 2. Build the static page
python demo_page/build.py --questions demo_page/questions_snac_demo.json --answers <tmp>/answers.jsonl \
    --out ../ansuehu.github.io/Latxa-Omni-SNAC-Qwen --model "Latxa-Qwen3.5-4B (57592) + SNAC talker 57634"
# 3. Review the page, then commit and push in ../ansuehu.github.io; GitHub Pages serves its main branch
```

Run both steps from the repo root: the question file's audio paths are relative to it (`../ansuehu.github.io/Latxa-Omni-SNAC/audio/q1.mp3`, …).

**`demo_page/questions_snac_demo.json`** has 11 questions in 4 categories ("Single questions", "Follow-up chain: the highest mountain", "Follow-up chain: what to cook for dinner", "Follow-up: artificial intelligence"). Each item has `id`, `speech`, `text` (transcript), `conversation` and `category`, and may have `translation` and `answer_translation`. Items with the same `conversation` value are asked in order in one chat.

**`replay_demo.py`** flags: `--model-path`, `--questions`, `--answer-file` (all required), `--conv-mode` (auto), `--legacy-prompt`, `--mel_size` 128, `--max_new_tokens` 512, `--max_units` 4096, `--chunk-frames` 4, `--first-chunk-frames` 2, `--temperature` 0.0, `--top_p` 1.0, `--talker_temperature` 0.7. Every turn is plain chat (empty instruction). It writes `answers.jsonl` in `infer.py`'s format, with `wav/<id>.wav` next to it. It has no `--speaker` flag, so a multi-speaker talker speaks in its first voice.

**`build.py`** flags: `--questions`, `--answers`, `--out` (required) and `--model` (the name shown above the examples). It copies each question's audio as `audio/<id>_q.<ext>`, converts each answer to a 64 kbit/s mp3 (`audio/<id>_a.mp3`) when ffmpeg is on `PATH` (otherwise it copies the wav), writes `examples.js` (`window.EXAMPLES = {...}`, a script so the page also opens from `file://`), copies `demo_page/index.html` and touches `.nojekyll`. The page has a filter tab per category. Its docstring still says the output goes to the Latxa-Omni repo; the real target is a folder of `ansuehu.github.io`.

Related pages: the datasets page https://ansuehu.github.io/Latxa-Omni-Datasets/ (same Pages repo) and the model card https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B (staging folder `/shared/home/andoni.sudupe/demo_checkpoints/hf_Latxa-Omni-SNAC-Qwen3.5-4B`).

## 10. History of demo problems and fixes

From `MULTITASK_LOG.md` and the early session notes, oldest first.

| Date | Problem | Fix |
| --- | --- | --- |
| 2026-11-02 | First public page needed (unmerged vs merged thinker) | Compare demo 57261; answers published at `/Latxa-Omni-SNAC/` |
| 2026-11-03 | The demo could not do the multi-task instructions; Stage 1 checkpoints had no demo | Instruction box, "Testua bakarrik", text-only mode for Stage 1 checkpoints, `--legacy-prompt` for older models (always set by `gradio_compare.py`) |
| 2026-11-03 | The H100 node was full | Demo moved to hyperion: code in `~/Latxa-Omni-SNAC`, environments in `/scratch/asudupe/conda-env/`, models in `/scratch/asudupe/latxa-omni-snac/`, `hyperion_fix_paths.py`. Job 7874044 logged two h11 "Content-Length" errors while serving files; the demo kept running. |
| 2026-11-03 | Typed translation was poor (57347 had never seen a written user turn) | Written task variants added to the data (`chat_text`, `st_en_text`, later `st_es_text`) |
| 2026-11-06 | Spoken follow-ups: both thinkers repeated their previous answer | "Transkribatu lehenik" (`--transcribe-first`). Text history alone did not help; the transcript on the instruction line next to the audio did. |
| 2026-11-09 | Gradio 5 failed on the first spoken answer: it runs each streamed chunk through ffmpeg, so the Gradio 4 style header-then-raw-PCM stream could not be decoded | Under Gradio 5 each chunk is a complete WAV; silent chunks are `None` |
| 2026-11-09 | Choppy playback and jumpy text under Gradio 5. The speech itself was fine (`claude_scratch/demo_stream_probe.py`). Audio came out slower than real time on the A100 (13.1 s in 15.7 s) in 0.17–0.34 s pieces, and each piece became its own AAC segment. | Audio sent in segments of at least `--segment-seconds` (first 2 s); demo moved to an H100 (RTF 0.78 vs about 1.2 on the A100) |
| 2026-11-09 | Gradio 6 installed into `omni-qwen-cc` (Gradio 5 needs `huggingface_hub<2`) | `gr.Chatbot` without `type=` under Gradio 6; `run_gradio_demo.slurm` takes `CONDA_ENV` and unbuffers output; ffmpeg from `/scratch/andoni.sudupe/bin` |
| 2026-11-09 | Audio started 2–3 s after the text (the 2 s first segment) | First segment 0.5 s (`--first-segment-seconds`), later segments at least 1.5 s |
| 2026-11-16 | Hands-free use and interruptions wanted; `/scratch` over quota | Duplex demo with barge-in (job 58450); demo bundle under `/shared/home/andoni.sudupe/demo_checkpoints` (symlinks to `/scratch` plus its own config) |
| Any time | A demo process left running on a node made training hang at step 10 | Cancel demo jobs; check with `srun -w <node> nvidia-smi --query-compute-apps=pid,used_memory --format=csv` |

## 11. Open questions

- Whether `infer.py` runs on a Qwen checkpoint (it passes float16 speech to a bfloat16 model; no run recorded).
- Which checkpoints and which code version are on hyperion now (`/scratch/asudupe/latxa-omni-snac/checkpoints`, `~/Latxa-Omni-SNAC`).
- The exact Gradio 5 version in hyperion's `omni-qwen` environment.
- The duplex demo has been run with a single-speaker talker only (58447, 58450). The voice menu is covered by `tests/test_duplex_demo.py`, but no live run with 59016 is recorded.
- Whether the duplex demo works on browsers other than Chrome (it relies on `AudioWorklet` and `AudioContext({sampleRate})`).
