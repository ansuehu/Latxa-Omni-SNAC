# Models and checkpoints

This guide describes the Latxa-Omni-SNAC model in full and every checkpoint on disk. The model has four parts: a frozen Whisper encoder, a projector, a Basque LLM "thinker" (Latxa-Llama-3.1-8B or Latxa-Qwen3.5-4B) and an autoregressive SNAC "talker". The first half follows the code in `omni_speech/model/`: how a checkpoint is loaded, how speech enters the thinker, how the talker turns the thinker's hidden states into SNAC tokens, and how audio streams. The second half lists every checkpoint with its job id, what it pairs with, its data, its size and whether to keep it. Everything here was checked against the code and the files on 2026-12-10. Training itself is in [training.md](training.md); the summary is in [../HANDOVER.md](../HANDOVER.md).

## Contents

1. [Overview](#1-overview)
2. [Loading a checkpoint (`builder.py`)](#2-loading-a-checkpoint-builderpy)
3. [Speech encoder](#3-speech-encoder)
4. [Projector](#4-projector)
5. [Thinker wrappers](#5-thinker-wrappers)
6. [Talker (`talker.py`)](#6-talker-talkerpy)
7. [Generation and streaming](#7-generation-and-streaming)
8. [SNAC codec (`snac_codec.py`)](#8-snac-codec-snac_codecpy)
9. [Preparing the Qwen base model](#9-preparing-the-qwen-base-model)
10. [`configs/talker-snac.json`](#10-configstalker-snacjson)
11. [Checkpoints](#11-checkpoints)
12. [Pairing thinkers and talkers](#12-pairing-thinkers-and-talkers)
13. [WiSE-FT merges](#13-wise-ft-merges)
14. [What can be deleted](#14-what-can-be-deleted)
15. [Open questions](#15-open-questions)

`$CK` = `/scratch/andoni.sudupe/checkpoints`, `$DS` = `/scratch/andoni.sudupe/datasets`.

## 1. Overview

```
speech (16 kHz) ─► log-mel (128 bins, padded/trimmed to 30 s)
               ─► Whisper-large-v3 encoder, frozen         1500 frames × 1280
               ─► projector (5-frame concat + 2-layer MLP)   300 vectors × thinker hidden size
               ─► thinker (Llama-8B or Qwen3.5-4B)          text answer
                        │ last hidden state + token embedding of every answer token
                        ▼
                  talker (Llama-3.2-1B shape, 16 layers)    flat SNAC tokens, 7 per 85 ms frame
                        ▼
                  SNAC 24 kHz decoder                       speech
```

| Part | Code | Parameters | Trained in |
|---|---|---|---|
| Speech encoder | `speech_encoder/speech_encoder.py` | Whisper-large-v3 encoder (32 layers, width 1280) | Never (frozen) |
| Projector | `speech_projector/speech_projector.py` | 21.5M (Llama), 18.4M (Qwen) | Stage 1 |
| Thinker | `language_model/omni_speech_llama.py`, `omni_speech_qwen3_5.py` | 8.03B (Llama), 4.21B (Qwen) | Stage 1 (LoRA r=64), optionally joint stage |
| Talker | `speech_generator/talker.py` | 1,113,671,680 with a Qwen thinker, 1,119,963,136 with a Llama thinker | Stage 2 |
| Codec | `speech_generator/snac_codec.py` | `hubertsiuzdak/snac_24khz` | Never |

The talker parameter counts are the "trainable parameters" lines of the Stage 2 logs (`.slurm/latxa-omni-snac-stage2-57634.out.log`, `-57393.out.log`). The difference is the talker's input projections, which take the thinker's hidden size (2560 for Qwen, 4096 for Llama). The projector sizes follow from its shape (section 4) and match the projector-only files in `$CK`.

Every speech clip becomes **300 thinker positions**, whatever its length. `Stage1Dataset.load_speech` pads or trims each clip to 30 s (`whisper.pad_or_trim`), so the encoder always sees 3000 mel frames, returns 1500 frames, and the projector merges 5 into 1. Clips over 30 s are cut.

## 2. Loading a checkpoint (`builder.py`)

There are two loaders. Both detect the backbone and both handle talker-only checkpoints.

| Function | Used by | Dtype | Attention |
|---|---|---|---|
| `load_pretrained_model(model_path, model_base, is_lora=False, s2s=False, ...)` | `infer.py`, `gradio_demo.py`, `duplex_demo.py`, evaluation scripts | float16 for Llama, bfloat16 for Qwen | Llama: default (or `flash_attention_2` with `use_flash_attn=True`); Qwen: `sdpa` |
| `create_model(model_path, model_base, is_lora=False, s2s=False, ...)` | `stage1.py`, `stage2.py`, some evaluation scripts | bfloat16 | Qwen: `sdpa`; Llama: `flash_attention_2` unless the caller sets one |

**Backbone detection.** `is_qwen3_5(config)` is true when `config.model_type` is one of `qwen3_5_text`, `omni_speech_qwen3_5` or `omni_speech2s_qwen3_5` (`QWEN3_5_MODEL_TYPES`). Then the Qwen classes are imported inside the function, so the Llama environment (transformers 4.45) never touches them. `omni_speech/model/__init__.py` imports the Qwen classes in a `try`/`except ImportError` for the same reason. `s2s=True` picks the speech-to-speech class (with a talker); `s2s=False` the thinker-only class.

| `model_type` in `config.json` | Class | File |
|---|---|---|
| `omni_speech_llama` | `OmniSpeechLlamaForCausalLM` | `language_model/omni_speech_llama.py` |
| `omni_speech2s_llama` | `OmniSpeech2SLlamaForCausalLM` | `language_model/omni_speech2s_llama.py` |
| `omni_speech_qwen3_5` | `OmniSpeechQwen3_5ForCausalLM` | `language_model/omni_speech_qwen3_5.py` |
| `omni_speech2s_qwen3_5` | `OmniSpeech2SQwen3_5ForCausalLM` | `language_model/omni_speech2s_qwen3_5.py` |

**Talker-only checkpoints.** A Stage 2 run with a frozen thinker saves only the talker: `talker.safetensors` (about 2.1 GB) plus a `config.json` whose `talker_base_model` names the Stage 1 checkpoint. `talker_only_base(path)` returns that base when `talker.safetensors` exists. The loader then:

1. reads the Stage 2 `config.json` (it has the talker settings; the base config does not);
2. loads the thinker weights from `talker_base_model` with that config;
3. calls `load_talker_weights`, which loads `talker.safetensors` into `model.speech_generator`. It fails on any missing or unexpected key, except `speaker_embed.*`. That exception lets a single-speaker talker start a multi-speaker one (uncommitted change).

So a talker checkpoint is useless without its `talker_base_model` folder, and the path in the config must exist on the machine that loads it. See section 11.7 for the `/raid/scratch` paths.

**Speech encoder.** Both loaders build the encoder from `config.speech_encoder` after loading (`build_speech_encoder`) and cast it to the model dtype. `create_model` also sets `requires_grad=False` on it. The encoder path must exist; `setup_paths.py` (Hugging Face copy) and `omni_speech/serve/hyperion_fix_paths.py` (hyperion copies) rewrite it.

**Other branches.** `is_lora=True` loads a base model plus a LoRA adapter folder and merges it (legacy; Stage 1 now saves merged weights, so this is not needed). In `load_pretrained_model`, `model_base` with `is_lora=False` loads `speech_projector.bin` on top of a base model (legacy). `create_model` ignores `model_base` when `is_lora=False` and prints a warning.

`context_len` is `config.max_sequence_length` if present, else 2048. It is returned but not used to truncate anything in these loaders.

## 3. Speech encoder

`speech_encoder/builder.py` chooses by `config.speech_encoder_type`:

| Type | Class | Loads |
|---|---|---|
| `whisper_hf` | `HFWhisperWrappedEncoder` | `WhisperModel.from_pretrained(path).encoder`; forward returns `last_hidden_state` |
| contains `whisper` | `WhisperWrappedEncoder` | an openai-whisper `.pt`, with its LayerNorms replaced by `nn.LayerNorm` |
| contains `hubert` | `HubertWrappedEncoder` | `HubertModel` (predecessor; unused here) |

Every current checkpoint uses `whisper_hf` with `$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377`. That is Whisper-large-v3 fine-tuned on composite_eu, faktoria and Dialektoak (5,000 steps, LR 2e-5, batch 512 on 2 GPUs; eval WER 12.09 in its `eval_results.json`). `encode_speech` (`omni_speech_arch.py`) halves the lengths after the encoder (`(len + 1) // 2`) and divides them by the projector's `k`.

## 4. Projector

`EncoderProjectorConcat` (`speech_projector/speech_projector.py`), selected by `speech_projector_type: "linear"`:

- drops trailing frames so the length is a multiple of `k = speech_encoder_ds_rate` (5);
- concatenates every 5 frames: 1280 × 5 = 6400 inputs;
- `Linear(6400, 2048)` → ReLU → `Linear(2048, hidden_size)`.

The encoder runs at 50 Hz, so the projector output is 10 vectors per second: 300 for a 30 s clip. The projector is fully trained in Stage 1 at the same learning rate as the LoRA adapters. `speech_projector_lr: 0.001` in `configs/config-Llama-3.1-8B-Instruct.json` is copied into the model config but `stage1.py` does not use it.

## 5. Thinker wrappers

**Speech splicing.** `prepare_inputs_labels_for_speech_and_text` (`omni_speech_arch.py`) replaces each `SPEECH_TOKEN_INDEX` (the `<speech>` placeholder) in `input_ids` with that clip's 300 projector vectors, and fills the matching labels with `IGNORE_INDEX`. Clips are consumed in order across the batch. A row without `<speech>` consumes one clip as a zero-length slice: text-only rows carry a silent placeholder clip so the projector stays in the graph on every rank (ZeRO-2 hangs otherwise). If a row has more `<speech>` tokens than clips, the last clip is reused (a safety fallback for multi-turn serving). Sequences are cut to `config.tokenizer_model_max_length` (4096 in every current checkpoint) and padded on the side given by `tokenizer_padding_side` (right in training; `generate_dev_answers` switches to left). `speech_embeds` lets serving pass cached projector outputs instead of audio.

**Llama** (`omni_speech_llama.py`, `omni_speech2s_llama.py`): `OmniSpeechLlamaForCausalLM` subclasses `LlamaForCausalLM`; the encoder and projector live in `OmniSpeechLlamaModel` (built in `__init__` when the config has `speech_encoder`). Chat template `llama_3`.

**Qwen3.5** (`omni_speech_qwen3_5.py`, `omni_speech2s_qwen3_5.py`, transformers 5 only): the same with `Qwen3_5ForCausalLM`. Latxa-Qwen3.5-4B is a hybrid: 3 Gated DeltaNet linear-attention layers per full-attention layer, hidden size 2560, 32 layers, vocabulary 248,320, no BOS. Chat template `qwen3_5` (ChatML, thinking off: every assistant turn starts with an empty `<think>\n\n</think>\n\n`). Two transformers 5 details matter:

- Models are built on the meta device, so `OmniSpeechQwen3_5Model.__init__` builds only the projector; the loaders attach the Whisper encoder afterwards.
- transformers 5 saves Qwen3.5 text weights as `model.language_model.*` and renames them on load only for registered classes. Both files call `register_checkpoint_conversion_mapping` with their class name. Without it every weight stays random (smokes 57432/57433 had eval loss 12.9).

`OmniSpeech2SQwen3_5ForCausalLM.accepts_loss_kwargs = False`. Without it the transformers 5 Trainer does not divide the talker loss by the accumulation steps and multiplies it by the GPU count (run 57616 logged train loss ×30; fixed in commit 35f1344). It reuses `initialize_speech_generator` and `stream_generate` from the Llama class.

**S2S forward** (both backbones). With `tgt_units=None` it is the plain thinker forward. With `tgt_units`:

- `text_embeds = embed_tokens(labels.clamp(min=0))`: the answer tokens are the labels themselves (labels are not shifted in this code).
- `tune_speech_generator_only=True` (Stage 2): the thinker runs under `torch.no_grad()` and gives `last_hidden_state`; the loss is the talker loss only, and `logits` is `None`.
- `tune_speech_generator_only=False` (joint): the full causal-LM forward with `output_hidden_states=True`; loss = LM loss + `talker_loss_weight` × talker loss, with `hidden_states[-1]`.
- `speakers` (B,) passes speaker indices to a multi-speaker talker (uncommitted).

`TALKER_CONFIG_KEYS` (in `omni_speech2s_llama.py`) lists the config keys Stage 2 copies from the talker config: `speech_generator_type`, `talker_config`, `talker_layout`, `talker_read`, `talker_write`, `talker_loss_weight`, `talker_attn_implementation`, `tune_speech_generator_only`, `talker_speakers`. `initialize_speech_generator` fills defaults (layout `interleave`, read 3, write 28, loss weight 1.0, attention `sdpa`) for keys that are missing.

## 6. Talker (`talker.py`)

`SpeechGeneratorSNAC` is built when `config.speech_generator_type == "snac_ar"` (`speech_generator/builder.py`).

**Modules**

| Module | Shape | Role |
|---|---|---|
| `hidden_proj` | `Linear(H, 2048)` → SiLU → `Linear(2048, 2048)` | Projects the thinker's last hidden state |
| `text_proj` | `Linear(H, 2048)` | Projects the thinker's token embedding of the same answer token |
| `gate` | `Linear(4096, 2048)` | `g = sigmoid(gate([h, e]))`, condition = `g·h + (1 − g)·e` (LLaMA-Omni2 style gated fusion) |
| `decoder` | `LlamaModel`, 16 layers, width 2048, FFN 8192, 32 heads, 8 KV heads, head dim 64, llama3 RoPE | The autoregressive model |
| `decoder.embed_tokens` | 28,674 × 2048 | Embeddings of audio tokens, BOS and EOS |
| `lm_head` | `Linear(2048, 28674)`, no bias | Next-token logits |
| `speaker_embed` | `Embedding(n_speakers, 2048)` | Only when `talker_speakers` is set (uncommitted) |

`H` is the thinker's hidden size (4096 or 2560). The decoder starts from Llama-3.2-1B-Instruct (`load_pretrained_decoder`, called by Stage 2 with `--talker-init-from`); its token embeddings are not reused, because the vocabulary is different.

**Vocabulary.** `AUDIO_VOCAB = 7 × 4096 = 28,672` flat SNAC tokens, `BOS = 28,672`, `EOS = 28,673`, `TALKER_VOCAB = 28,674`. A flat token is `slot × 4096 + code` (section 8). `COND = -1` marks condition positions inside a layout.

**What the talker conditions on.** Only the last assistant turn. `last_answer_mask(labels)` takes the supervised positions (`labels != IGNORE_INDEX`) after speech expansion and keeps the last contiguous span. It includes the end-of-turn tokens of the template, because those are supervised too. Each position in that span gives one condition vector: the fusion of the hidden state at that position and the embedding of the token at that position.

**Layouts** (`build_layout`):

- `prefix`: all conditions, BOS, all audio, EOS. Not streamable. Not used by any checkpoint.
- `interleave` (every checkpoint): `talker_read` conditions, then `talker_write` audio tokens, repeated; then the remaining audio and EOS. With read 3 and write 28, every 3 text tokens buy 4 SNAC frames (about 340 ms). If the text runs out first, the rest of the audio follows; if the audio runs out first, the remaining condition groups have no audio after them.

Rules: `talker_write` must be a multiple of 7 (the constructor raises otherwise), and `write / read` must stay below the real ratio of audio tokens to text tokens (12–15 on the OmniVoice answers; 28/3 = 9.3), so text stays ahead of audio when streaming.

**Loss.** Labels are next-token targets on audio tokens and EOS only. A position whose next token is a condition or BOS has no label. The loss is the mean cross-entropy over the batch's supervised positions, in float32.

**Speakers (uncommitted).** With `talker_speakers` (a list of names; the first is the default), a learned speaker vector is prepended as position 0 of every sequence, in both layouts, with no label. In training the index comes from the row's last turn `speaker` field (`Stage2Dataset`); an empty name means index 0. At inference `speaker` is a name or index; `None` or `""` is the default. A single-speaker talker raises if a speaker is requested. Talker 59016 has `maider, antton, aintzane_es, mikel_es, cori_en, phil_en`.

**Sampling** (`_sample`): each token is drawn only from its slot's 4096 codes, plus EOS, and EOS is allowed only at frame boundaries (never inside the interleaved write blocks). Defaults of `stream_units`: `temperature=0.7`, `top_k=50`, `top_p=0.95`, `repetition_penalty=1.1` (applied to tokens already generated), `max_tokens=4096`. `temperature <= 0` is greedy.

**Fast path** (`fast=True`, `--fast-talker` in the demos and `e2e_generate.py`): `FastTalkerDecoder` keeps preallocated KV buffers and replays one CUDA graph per audio token. It is the same math as the decoder with a KV cache. The buffer holds `max_tokens + max_conds + 3` positions, and the last slot is reserved for graph capture. It gave no measurable speedup (HANDOVER), so it stays off.

## 7. Generation and streaming

| Method | What it does |
|---|---|
| `OmniSpeech2S*.generate(...)` | Batch size 1. Generates the full text answer, then runs one forward pass over prompt + answer, fuses the answer positions and calls `generate_units`. Returns `(answer_ids, units)`. Not streamed. Used by `infer.py`. |
| `stream_generate(...)` | Batch size 1. Decodes the thinker token by token with a `DynamicCache` (built with `config=` under transformers 5, which Qwen's linear-attention state needs). Feeding token t back in gives exactly the hidden state the talker saw for t in training, so each condition reaches the talker one step after the token is sampled. The talker pulls 3 conditions per 28 audio tokens. Yields `("text", ids)` and `("units", 7 tokens)`. Thinker defaults: greedy (`temperature=0.0`), `top_p=1.0`, `max_new_tokens=512`. Talker settings go in `talker_kwargs` (`temperature`, `max_tokens`, `fast`, `speaker`). |
| `SpeechGeneratorSNAC.stream_units(conds, ...)` | The talker loop. `conds` can be a generator fed by the thinker. |
| `SpeechGeneratorSNAC.generate_units(cond, ...)` | `stream_units` collected into a tensor. |

The serving code (`omni_speech/serve/gradio_demo.py`) passes `--max_units` as the talker's `max_tokens` and decodes frames with `SnacStreamDecoder`. On one H100 the first audio comes about 0.34 s after the question is encoded, and the whole system runs at a real-time factor of about 0.76 (`docs/results/EVAL_RESULTS.md`).

## 8. SNAC codec (`snac_codec.py`)

SNAC 24 kHz has three codebooks of 4096 codes at about 12, 23 and 47 Hz. One coarse frame (about 85 ms) holds 1 + 2 + 4 = 7 codes, flattened in Orpheus order:

```
c0[i], c1[2i], c2[4i], c2[4i+1], c1[2i+1], c2[4i+2], c2[4i+3]
```

`FRAME_LAYOUT` encodes this order. Slot k of a frame is offset by k × 4096, so a token's codebook is implied by its value; about 82 tokens per second of speech. `flatten_codes` and `unflatten_codes` convert between the two forms; `unflatten_codes` drops a trailing partial frame and raises if a token is outside its slot's range.

- `SnacCodec(model_name="hubertsiuzdak/snac_24khz", device=None)`: `encode(waveform, sample_rate)` resamples to 24 kHz and returns `int16` flat tokens (this is what `dump_snac_tokens.py` stores in the `.npy` files); `decode(flat)` returns a float32 24 kHz waveform.
- `SnacStreamDecoder(codec, chunk_frames=4, first_chunk_frames=2, context=2, lookahead=2)`: SNAC's decoder is not causal, so a frame's samples settle only once later frames exist. Each decode covers `context` frames already sent, the new frames and `lookahead` frames, and only the new frames' samples are returned. The first chunk needs 2 ready frames, later ones 4. `push(tokens)` returns new samples (possibly empty); `flush()` returns the rest. One frame is `hop_length × vq_strides[0]` samples of the SNAC model.
- Round trip a file to hear what the codec does: `python -m omni_speech.model.speech_generator.snac_codec in.wav out.wav`.

The codec is the voice-quality ceiling: a SNAC round trip alone drops UTMOS from 3.25 to 2.78 (HANDOVER).

## 9. Preparing the Qwen base model

`extract_qwen3_5_text.py` saves the text part of `HiTZ/Latxa-Qwen3.5-*` (a vision-language checkpoint) as a `Qwen3_5ForCausalLM` in bfloat16, dropping the vision tower and the multi-token-prediction head. The source has no EOS, so it sets `<|im_end|>` (248046) and `<|endoftext|>` (248044) as EOS in the config and the generation config. Run it in `omni-qwen`:

```bash
python omni_speech/model/extract_qwen3_5_text.py HiTZ/Latxa-Qwen3.5-4B /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text
```

The result is at `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` (7.9 GB, one `model.safetensors`, 4.21B parameters). It is the Stage 1 base and the WiSE-FT merge base for every Qwen checkpoint.

## 10. `configs/talker-snac.json`

Stage 2 copies these keys into a Stage 1 config when it adds a talker (`--talker-config`, default this file). A config that already has `speech_generator_type: "snac_ar"` is treated as a Stage 2 checkpoint, and this file is ignored.

| Key | Value | Meaning |
|---|---|---|
| `speech_generator_type` | `snac_ar` | Builds `SpeechGeneratorSNAC` |
| `talker_layout` | `interleave` | Streamable layout (section 6) |
| `talker_read` | 3 | Conditions per block |
| `talker_write` | 28 | Audio tokens per block (4 frames) |
| `talker_loss_weight` | 1.0 | Talker loss weight in joint training |
| `talker_attn_implementation` | `flash_attention_2` | Falls back to `sdpa` when flash-attn is missing (always in `omni-qwen`); Qwen talkers have `sdpa` in their configs |
| `talker_config` | hidden 2048, FFN 8192, 16 layers, 32 heads, 8 KV heads, head dim 64, RMS eps 1e-5, RoPE theta 500000, llama3 rope scaling (factor 32, low 1, high 4, original 8192), max positions 131072 | Llama-3.2-1B shape |

`talker.py` has its own `DEFAULT_TALKER_CONFIG` (the same shape, but no rope scaling and `max_position_embeddings` 8192). It is used only when a config has no `talker_config`.

## 11. Checkpoints

Run folders are named after the SLURM job that created them. Sizes are `du -sh` on 2026-12-10. "Weights" means safetensors and tokenizer only (inference and evaluation, no resume). "Full" adds the DeepSpeed state (`global_stepN/`, `latest`, `rng_state_*.pth`), which is needed to resume.

Status: **current** (in use now, keep), **baseline** (needed to reproduce a published comparison, keep), **deletable**.

### 11.1 Thinkers (`$CK/latxa_omni_instructs2s_stage1/`)

| Job | Checkpoint | Size | Backbone and update | Data | Steps | Dev loss | Status |
|---|---|---|---|---|---|---|---|
| 57592 | `57592/checkpoint-15542` | 13 GB (9.1 GB weights + 3.1 GB `global_step15542`) | Qwen3.5-4B, LoRA r=64 | `latxa_omni_multitask_v3_hf` (497,283 train rows) | 15,542 (2 epochs, final) | 0.5800 (best 0.5797 at step 14,750, now deleted) | **Current.** Published thinker (Hugging Face) and demo thinker. |
| 57497 | `57497/checkpoint-13000` | 9.1 GB, weights | Qwen3.5-4B, LoRA r=64 | `latxa_omni_multitask_v2_hf` (449,862) | 13,000 of 14,060 (best dev, epoch 1.85) | 0.5771 (final step 14,060: 0.5774, not kept) | **Current.** Base of talkers 57634 and 59016; best on EusListening. |
| 57411 | `57411/checkpoint-7000` | 17 GB, weights (4 shards) | Llama-3.1-8B, LoRA r=64 | `latxa_omni_multitask_v2_hf` | 7,000 of 14,058 (epoch 1.0); run cancelled at epoch 1.68 | 0.7229 (best) | **Baseline** (Llama LoRA row in the results) |
| 57389 | `57389/checkpoint-14058` | 17 GB (weights, `latest`, `rng_state_*`; no `global_step` folder, so it cannot resume) | Llama-3.1-8B, full fine-tuning, LR 2e-5 | `latxa_omni_multitask_v2_hf` | 14,058 (2 epochs; 57389 ran to 7,029, resume job 57392 finished it) | 0.948 at step 14,000 (last eval), best 0.9046 at step 7,000 | **Baseline.** `talker_base_model` of talker 57393. |
| 56117 | `56117/dev_generations/` | 464 KB | — | — | — | — | Logs only; deletable or keep as a record |
| 56132 | `56132/dev_generations/` | 548 KB | — | — | — | — | Same |

Each run folder also has `dev_generations/` (per-task dev answers and `metrics.jsonl`) and, for 57411, 57497 and 57592, `test_eval/`; 57389 also has `final_dev_eval/`.

All four thinkers use the Whisper encoder 54377 and `tokenizer_model_max_length` 4096. The Llama checkpoints were saved by transformers 4.45.0, the Qwen ones by 5.18.0. Dev losses are not comparable across backbones (different tokenizers) or with the old `cv` runs.

`$CK/latxa_omni_instructs2s_stage1/README.md` is out of date. It still describes only full fine-tuning, lists `56132_epoch1_best`, `57250` and `57347` (all gone) and calls 57389 "in progress". The table above replaces it.

### 11.2 Talkers (`$CK/latxa_omni_snac_stage2/`)

| Job | Checkpoint | Size | Thinker (`talker_base_model`) | Started from | Data | Steps | Dev loss | Status |
|---|---|---|---|---|---|---|---|---|
| 59016 | `59016/checkpoint-13821` | 18 GB (2.1 GB `talker.safetensors` + 16 GB `global_step13821`) | `57497/checkpoint-13000` | Talker 57634-11859, plus a new speaker embedding | `dataset_snac_multispk` (602,016 rows; 589,588 after `--max_units 2460`) | 13,821 (3 epochs) | 3.1766 final, 3.1535 best (step 9,000) | **Current**, multi-speaker (6 voices). Not evaluated end to end yet. Needs the uncommitted talker code. |
| 59016 | `checkpoint-4607`, `checkpoint-9214` | 18 GB each | same | | | epochs 1 and 2 | 3.213, 3.1535 | Deletable |
| 57634 | `57634/checkpoint-11859` | 2.1 GB (talker only; `latest`, `scheduler.pt` and `rng_state_0-2` remain, but the `global_step` folder is gone, so it cannot resume) | `57497/checkpoint-13000` | Llama-3.2-1B-Instruct | `dataset_snac_tts` (485,521 rows; 474,329 after the filter) | 11,859 (3 epochs) | 3.172 | **Current.** Single speaker (Maider). Used in every published result and on Hugging Face. |
| 57393 | `57393/checkpoint-3705` | 2.2 GB (talker only, no `global_step`) | `57389/checkpoint-14058` (full-FT Llama) | Llama-3.2-1B-Instruct | `dataset_snac_tts` | 3,705 of 11,115 (epoch 1; run cancelled at step ~5,000) | 3.3612 (step 3,500) | **Baseline** (Llama row in the results, paired with thinker 57411) |
| 58993 | `58993/checkpoint-2` | 18 GB | `57497/checkpoint-13000` | Talker 57634 (eval loss 3.12 at step 1) | 64-row smoke set | 2 (`SMOKE=1`, 1 GPU, speakers `maider,antton`) | — | **Deletable** |

Each talker folder also has `dev_audio/step-N/*.wav` (35–96 MB per run), written by `DevAudioCallback`.

The dev losses of 57634 and 59016 are comparable: both use the first 500 rows of `dev` (2,288 rows), and the two datasets share the same ids there (498 of 500 have the same SNAC file; all 500 are Maider). So the multi-speaker talker is level with 57634 on Maider's voice (3.177 vs 3.172), not better.

### 11.3 Speech encoder

| Path | Size | What | Status |
|---|---|---|---|
| `$CK/sweep_new/large-v3_5000/composite_eu+faktoria+Dialektoak_54377` | 3.1 GB | Whisper-large-v3 fine-tuned on Basque, job 54377, eval WER 12.09. Hugging Face format (`model.safetensors`). Only the encoder is used. | **Current.** Every config points at it. |

### 11.4 Demo folders

These folders hold a `config.json` with absolute paths plus **symlinks** into `$CK`. They contain no weights of their own.

| Path | Size | Thinker → talker | Status |
|---|---|---|---|
| `/shared/home/andoni.sudupe/demo_checkpoints/talker-57634-11859-on-57592-15542` | 200 KB | `talker_base_model` = `57592/checkpoint-15542`; `talker.safetensors` → `57634/checkpoint-11859` | **Current.** Gradio and duplex demos since 2026-11-16. |
| `/shared/home/andoni.sudupe/demo_ckpts/talker-57634-11859-on-57592-15542` | 200 KB | Same, created 3 minutes earlier | Duplicate; can go |
| `$CK/latxa_omni_snac_demo/talker-57393-3705-on-57411-7000` | symlinks | Thinker 57411-7000, talker 57393-3705 | **Baseline.** The Llama end-to-end row. |
| `$CK/latxa_omni_snac_demo/talker-57634-11859-on-57592-14750` | symlinks | Points at `57592/checkpoint-14750`, which no longer exists | **Broken**; deletable (or repoint to 15542) |
| `$CK/latxa_omni_snac_demo/compare_57261_audio/` | about 13 MB | Audio of the 2026-11-02 demo comparison | Deletable |

To pair a thinker with a talker it was not trained on, copy the talker's `config.json`, change `talker_base_model`, and symlink `talker.safetensors`, tokenizer files and `chat_template.jinja`. Because the folders depend on `/scratch`, they do not protect against a `/scratch` loss.

### 11.5 Hugging Face release

[Ansu/Latxa-Omni-SNAC-Qwen3.5-4B](https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B), public since 2026-11-16. Staging folder: `/shared/home/andoni.sudupe/demo_checkpoints/hf_Latxa-Omni-SNAC-Qwen3.5-4B` (920 KB; symlinks into `$CK` again).

| Folder in the repo | Content | Source |
|---|---|---|
| root | Thinker: `config.json` (`speech_encoder: "speech_encoder"`), `model.safetensors`, tokenizer, `chat_template.jinja`, `generation_config.json`, `README.md` (model card), `LICENSE`, `setup_paths.py` | `57592/checkpoint-15542` |
| `talker/` | `config.json` (`talker_base_model: "."`), `talker.safetensors`, tokenizer | `57634/checkpoint-11859` |
| `speech_encoder/` | The full Whisper folder | `sweep_new/.../54377` |

The configs hold relative paths. After downloading, `setup_paths.py` rewrites `speech_encoder` in both configs and `talker_base_model` in `talker/config.json` to absolute paths into the download folder:

```bash
huggingface-cli download Ansu/Latxa-Omni-SNAC-Qwen3.5-4B --local-dir ckpt/Latxa-Omni-SNAC-Qwen3.5-4B
python ckpt/Latxa-Omni-SNAC-Qwen3.5-4B/setup_paths.py
python omni_speech/serve/gradio_demo.py --model-path ckpt/Latxa-Omni-SNAC-Qwen3.5-4B/talker --transcribe-first
```

Load the root for text only and `talker/` for speech. The licence is Apache 2.0 plus the Llama 3.2 Community License for the talker ("Built with Llama"). The model card's thinker numbers are for checkpoint 14,750, which is no longer on disk; the uploaded weights are step 15,542.

### 11.6 Other files in `$CK` and in `/scratch/andoni.sudupe/models`

| Path | Size | What | Status |
|---|---|---|---|
| `$CK/projector_qwen_57497_7000.safetensors` | 36 MB | Projector of 57497 at step 7,000 | Used only by `claude_scratch/paralinguistic_probe.py`; keep or delete |
| `$CK/projector_llama_57411_7000.safetensors` | 42 MB | Projector of 57411 at step 7,000 | Same |
| `$CK/latxa_omni_merged` | — | **Does not exist any more.** It held merges of the old Llama run 57250, such as `57250_checkpoint-5500/alpha_0.7`. | — |
| `$CK/Latxa-3.1-8B-Omni/stage1/checkpoint-13984` | 17 GB | Predecessor (Latxa-Omni) Stage 1 checkpoint | Not used by this repo; ask before deleting |
| `$CK/mhubert_eues_asr_hasierakue/`, `$CK/hf_fairseq_checkpoint_eus/`, `$CK/mhubert_eues_berriye/` (empty) | 25 GB, 361 MB, 4 KB | Predecessor HuBERT models | Not used by this repo; ask before deleting |
| `models/Latxa-Qwen3.5-4B-text` | 7.9 GB | Qwen Stage 1 base and merge base (section 9) | **Current** |
| `models/Latxa-Llama-3.1-70B-Instruct` | 132 GB | Answer generator and end-to-end judge | **Current** |
| `models/Latxa-3.1-8B-Omni`, `models/HiFiGAN-Basque-Maider-Antton` | 17 GB, 71 MB | Old Latxa-Omni system, used by `../Latxa-Omni/omni_speech/evaluate/e2e_generate_old.py` | **Baseline** |
| `models/hifigan`, `models/hubert_pretrain`, `models/kmeans`, `models/vits` | 33 GB, 13 GB, 3.1 MB, 3.4 GB | Predecessor vocoders, HuBERT and k-means | Not used by this repo; ask before deleting |

The Llama thinker base (`HiTZ/Latxa-Llama-3.1-8B-Instruct`) and the talker init (`meta-llama/Llama-3.2-1B-Instruct`) come from the offline Hugging Face cache, not from `models/`. A unit-test run without `HF_HUB_OFFLINE=1` once moved the cache's `refs/main` for Latxa-8B to a revision without `config.json` (MULTITASK_LOG, 2026-11-05).

### 11.7 Path traps in checkpoint configs

- **`/raid/scratch`.** Stage 2 stores `talker_base_model` as `Path(model_path).resolve()`. On the training node this resolved to `/raid/scratch/andoni.sudupe/...`, so 57393, 57634, 58993 and 59016 point there. That path does not exist on the login node (`V80SRH-015980`); it does on `nej80nv-01113`, where 59016 loaded 57634 through it. To load these talkers elsewhere, use a demo folder (section 11.4) or edit `talker_base_model`.
- **`speech_encoder`** is an absolute `/scratch` path in every checkpoint except the Hugging Face copy. On hyperion use `omni_speech/serve/hyperion_fix_paths.py <ckpt> [--encoder ...] [--base ...]`.

### 11.8 What depends on what

```
sweep_new/.../54377 (Whisper) ◄── every checkpoint below
models/Latxa-Qwen3.5-4B-text  ◄── 57497, 57592 (Stage 1 base; WiSE-FT base)
57497/checkpoint-13000 ◄── talker 57634 ◄── talker 59016 (continued from 57634)
                      ◄── talker 58993 (smoke)
57592/checkpoint-15542 ◄── demo_checkpoints/talker-57634-11859-on-57592-15542, Hugging Face staging
57389/checkpoint-14058 ◄── talker 57393
57411/checkpoint-7000  ◄── latxa_omni_snac_demo/talker-57393-3705-on-57411-7000
```

Deleting `57497/checkpoint-13000` breaks talkers 57634 and 59016.

## 12. Pairing thinkers and talkers

A talker works well only with the thinker whose hidden states it was trained on. Talker 57393 (trained on full-FT 57389) doubles its WER with LoRA thinker 57411 (5.2 → 10.8; `IDEAL_SETUP.md` §0).

| Thinker | Talker | Trained together? | Results |
|---|---|---|---|
| 57497-13000 | 57634-11859 | Yes | Judge 4.37, answer WER 4.35, first audio 344 ms |
| 57497-13000 merged α 0.7 | 57634-11859 | Talker trained on the unmerged thinker | Judge 4.40, WER 4.83 (best judge) |
| 57592-15542 (published) | 57634-11859 | No (talker trained on 57497) | Judge 4.35, WER 4.30 (measured with 57592-14750) |
| 57497-13000 | 59016-13821 | Yes, six voices | Not evaluated end to end |
| 57411-7000 | 57393-3705 | No (talker trained on 57389) | Judge 3.68, WER 10.82 |
| 57389-14058 | 57393-3705 | Yes | WER 5.18 on 300 chats |

Results are from `docs/results/EVAL_RESULTS.md` and `docs/plans/IDEAL_SETUP.md` §0.

## 13. WiSE-FT merges

A merge sets every thinker weight that the base model also has to `α · fine-tuned + (1 − α) · base`. The encoder and projector exist only in the fine-tuned model and are kept. The talker is left as trained. Code: `omni_speech/evaluate/merge_stage1_with_base.py`.

**In memory** (no files written). The evaluation scripts accept `<checkpoint>@<alpha>`; `parse_spec` splits on the last `@`:

| Script | Merge argument | Base argument and default |
|---|---|---|
| `text_forgetting_eval.py`, `forgetting_sweep.slurm` | `<ckpt>@<alpha>` | `--base`, default `HiTZ/Latxa-Llama-3.1-8B-Instruct` |
| `stage1_dev_eval.py` | `<ckpt>@<alpha>` | `--base`, same default |
| `eus_listening_eval.py` | `<ckpt>@<alpha>` | `--base`, same default |
| `e2e_generate.py` | `--merge-alpha <alpha>` | `--merge-base`, default `/scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` |

For a Qwen thinker, pass `--base /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text` to the first three. `interpolate_model` maps the base's `model.language_model.*` names to the live `model.*` parameters, and raises if any base weight is missing from the model.

**On disk.** The CLI writes one folder per α (`alpha_<α>/`), in the same shard layout, loadable by `create_model`:

```bash
python omni_speech/evaluate/merge_stage1_with_base.py $CK/latxa_omni_instructs2s_stage1/57497/checkpoint-13000 \
    --base /scratch/andoni.sudupe/models/Latxa-Qwen3.5-4B-text --alphas 0.5 0.7 --output-dir <dir>
```

The input must be a weights-only Stage 1 checkpoint folder. `--base` defaults to the Llama 8B (a Hub id resolved from the local cache, or a folder). A Llama merge is about 17 GB per α.

**Which α.** On 57497: α 0.5 brings chat-template text accuracy to 0.620 (base 0.635) at a cost of about 2 BLEU; α 0.7 gives 0.590 with speech unchanged, EusListening 0.559 → 0.629 and the best end-to-end judge score. α 0.7 is the balanced choice (`EVAL_RESULTS.md` §1).

## 14. What can be deleted

Ordered by space saved. Ask Andoni before deleting anything outside this list.

| Path | Frees | Why it is safe |
|---|---|---|
| `$CK/latxa_omni_snac_stage2/59016/checkpoint-4607`, `checkpoint-9214` | 36 GB | Epoch 1 and 2 of a finished run |
| `$CK/latxa_omni_snac_stage2/58993` | 18 GB | 2-step smoke run |
| `$CK/latxa_omni_snac_stage2/59016/checkpoint-13821/global_step13821` | 16 GB | Optimizer state; only needed to resume 59016 itself. Keep `talker.safetensors` and the rest. |
| `$CK/latxa_omni_instructs2s_stage1/57592/checkpoint-15542/global_step15542` | 3.1 GB | Optimizer state of a finished run |
| `$CK/latxa_omni_snac_demo/talker-57634-11859-on-57592-14750`, `compare_57261_audio` | about 13 MB | Broken symlinks, old demo audio |
| `/shared/home/andoni.sudupe/demo_ckpts` | 200 KB | Duplicate of `demo_checkpoints/talker-57634-11859-on-57592-15542` |

Never delete `57497/checkpoint-13000`, `57592/checkpoint-15542`, `57634/checkpoint-11859`, `59016/checkpoint-13821/talker.safetensors`, the Whisper encoder or `models/Latxa-Qwen3.5-4B-text`.

## 15. Open questions

- The `/scratch` quota limit is unknown (it filled once and killed run 57091).
- Whether `/scratch` on `nej80nv-01113` resolves to `/raid/scratch` was inferred from the stored paths and from 59016 loading 57634; I did not check it on the node.
- `merge_stage1_with_base.py` (the CLI that writes merges to disk) has only been documented for Llama. I found no Qwen merge written to disk; the Qwen merges in the results were done in memory.
- The joint mode (`tune_speech_generator_only=False`) is unit-tested on a tiny model only; it has not been run on the real 4B (MULTITASK_LOG, 2026-11-05).
- The size of a full joint-training checkpoint is unknown (no run exists).
