# Qwen-Omni-eu: teaching Basque to an existing SpeechLM

## Context

`TRAINING_PLAN.md` builds a Basque SpeechLM bottom-up: Latxa-8B (already strong in Basque) plus a Whisper encoder, a projector and a SNAC talker. Each multimodal skill has to be learned from our own data:
- speech–text alignment
- spoken-dialogue behaviour
- natural streaming speech output

This plan tests the opposite direction: start from a model that is already a strong SpeechLM (Qwen-Omni) and add Basque to it.

The motivation is the Latxa-Qwen result: continued pretraining of a strong base model on Basque was more efficient than the alternative. In a SpeechLM the expensive parts are alignment and the talker, not the language, so the argument may hold even more strongly here.

This is meant to run **alongside** Latxa-Omni-SNAC, not replace it. Both share the same data and the same frozen eval suite, so the final comparison ("an LLM made multimodal" against "a multimodal model taught Basque") is a result in itself.

Constraint: at most 4 GPUs on hyperion. This plan targets the 7B model and treats the 30B MoE as a stretch goal.

---

## Phase 0 — Decisions and checks (2–3 days, no training)

Every item here can kill or reshape a later phase, so resolve them all first.

- [ ] **Pick the base model.**
  - **Qwen2.5-Omni-7B** (default):
    - Thinker = an LLM initialised from Qwen2.5-7B, with an audio encoder initialised from Whisper-large-v3.
    - Talker = an autoregressive model that predicts speech codec tokens from the thinker's hidden states and text embeddings.
    - Token2wav = DiT flow matching + BigVGAN.
    - Fits on 4×H100 with ZeRO-3.
  - **Qwen2.5-Omni-3B**: for fast iteration and ablations.
  - **Qwen3-Omni-30B-A3B**: a better model, but training the MoE thinker on 4 GPUs is hard. Use it only if the 7B results justify it.
- [ ] **Ask the Latxa-Qwen team:**
  - Which Qwen checkpoint is Latxa-Qwen built on (version, size, base or instruct)?
  - Data mix and token count of the continued pretraining.
  - Learning rate and schedule.
  - How much English/Spanish replay they used to avoid forgetting.
  - Whether they saw tokenizer problems with Basque.

  This decides whether the cheap merge in Phase 2 is possible at all.
- [ ] **Check whether the codec encoder is available.** Fine-tuning the native talker needs Basque target audio encoded into *its* codec tokens.
  - Check whether the speech tokenizer (encoder side) for the chosen model is released, not just the token2wav decoder. Check the HF repos and the Qwen3-TTS tokenizer release.
  - If it isn't released, the native talker can't be retrained, and we go to **Path B** in Phase 4 (our SNAC talker on the Qwen thinker).
- [ ] **Licences:** confirm Apache-2.0 (or equivalent) for the chosen checkpoints and their codec/token2wav parts.
- [ ] **Training tools:** check what supports fine-tuning the Omni thinker with audio input (transformers `Qwen2_5Omni*` classes, ms-swift, LLaMA-Factory). Talker fine-tuning is expected to need our own code.
- [ ] **Environment:** create a new `qwen-omni` conda env, because a recent transformers is required. **Do not touch `omni` or `omni-snac`.** Pin torch, transformers, flash-attn and qwen-omni-utils, and run `pip check`.

**Gate 0:** model chosen, codec path (A or B) known, Latxa-Qwen base known.

---

## Phase 1 — Zero-shot baseline (2–3 days)

Run the frozen eval suite from `TRAINING_PLAN.md` Phase 0 on the untouched model before training anything.

- [ ] **Text only** (thinker given text, no audio): EusProficiency, EusTrivia and XNLI-eu via `text_forgetting_eval.py`. Also run the same benchmarks in English/Spanish as the "don't forget" reference.
- [ ] **Speech understanding:** Basque audio in, text out.
  - ASR prompt ("transcribe"): WER/CER on CV-eu test and Basque Parliament test.
  - Spoken QA: accuracy + LLM judge on our dev set.
  - Run the same set with the questions given as *text*, to separate "doesn't understand Basque audio" from "doesn't know Basque".
- [ ] **Speech output:** ask for a Basque spoken answer. Measure ASR-CER of the generated speech with the Basque Whisper, UTMOS, and listen to 20 samples. Expect a Spanish accent or nonsense.
- [ ] **Latency** to first audio, for later comparison.
- [ ] Write a one-page table, *Qwen-Omni zero-shot vs Latxa-Omni*, and save the numbers next to the Latxa-Omni ones.

**Gate 1:** we know which of the three is the weakest — understanding, Basque text quality, or speech output — and the later phases are weighted towards it.

---

## Phase 2 — Cheap wins before training (2–4 days)

### 2a. Merging in Latxa-Qwen's Basque ability (only if the bases match)
Task arithmetic / "language vector":
`θ_thinker' = θ_omni_thinker + α · (θ_latxa_qwen − θ_qwen_base)`
- [ ] Only valid if Latxa-Qwen and the Omni thinker started from the same base checkpoint (e.g. both from Qwen2.5-7B). Check shapes and the vocabulary.
- [ ] Merge only the LLM layers. Leave the audio encoder, projector and talker unchanged.
- [ ] Sweep α ∈ {0.3, 0.5, 0.7, 1.0}. Also try per-layer α (lower in the top layers) or TIES/DARE if a plain sum hurts.
- [ ] Evaluate with the Phase 1 suite. We want Basque text to go up while English speech QA and ASR stay put.

### 2b. Prompting
- [ ] A system prompt asking for Basque replies, with a few-shot spoken style. Cheap, and gives a baseline for how much training adds.

**Gate 2:** if the merge already gives decent Basque text and understanding, Phase 3 becomes a short alignment fine-tune instead of continued pretraining.

---

## Phase 3 — Thinker adaptation (the main work)

### 3a. Data
Most of it is reused from `TRAINING_PLAN.md` Phase 1 and `../Latxa-Omni/dataset_generation/`.
- **Basque text CPT** (only if Phase 2a isn't possible or isn't enough): Latxa corpus / the Latxa-Qwen mix, plus 20–30% English/Spanish replay. Budget: about 1–2B tokens to start; scale only if the curves keep improving.
- **Basque speech → text:**
  - ASR: CV-eu, Basque Parliament, Dialektoak.
  - Spoken QA with **self-distilled** answers: from Latxa (or the merged thinker) given the transcript.
  - Speech translation eu↔es/en.
  - Spoken summarisation.
- **Multimodal replay** (prevents forgetting): Qwen-Omni's own training data isn't public, so:
  - Public English/Spanish audio tasks: LibriSpeech, CV en/es, VoiceAssistant-400K, InstructS2S.
  - **Self-distillation from the original Qwen-Omni:** run it on that audio and train on its outputs. This keeps its behaviour, not just its skills.
  - Aim for about 20–30% replay in every SFT batch.
- **Text replay:** Latxa SFT text-only examples, about 20%.

### 3b. Order of training
1. **(Optional) Text CPT of the thinker LLM.**
   - Audio encoder frozen and unused. Full fine-tune or LoRA r=128; LR about 1e-5 with a cosine schedule; English/Spanish replay.
   - Watch for drift: run speech QA in English on a fixed held-out set every N steps. If it collapses, the alignment is breaking.
2. **Speech SFT.**
   - Thinker LLM at LR 5e-6 to 1e-5, with Basque speech tasks + multimodal replay + text replay.
   - Freeze the audio encoder at first.
3. **(Optional) Encoder adaptation.**
   - Unfreeze the top N encoder layers at 1e-6 to 5e-6, only if Basque ASR-WER is still far above the Basque Whisper (eval WER 12.09).
   - The alternative is to train only the encoder on ASR, with the LLM frozen.
4. **Weight merge with the starting thinker** (α≈0.5–0.8) if English/Spanish skills drop more than about 2 points.

**Gate 3:**
- Basque spoken QA ≥ Latxa-Omni Stage 1.
- Basque text benchmarks within about 2 points of Latxa-Qwen.
- English speech QA/ASR within about 2 points of the original Qwen-Omni.

---

## Phase 4 — Talker: Basque speech output

### Path A — fine-tune the native talker (needs the codec encoder from Phase 0)
- [ ] Encode Basque target audio into the model's codec tokens: the OmniVoice answers in one consistent voice, plus Basque TTS corpora (Maider/Antton) filtered by ASR-WER ≤5% and UTMOS.
- [ ] Spell out numbers with `basque_numbers.spell_numbers()` before TTS. Answers in a spoken register.
- [ ] Training:
  1. Freeze the thinker and train the talker (LR about 5e-5 to 1e-4), conditioned on the hidden states of the adapted thinker.
  2. Then optionally run a short joint fine-tune.
- [ ] Token2wav (DiT + BigVGAN) stays frozen first. Fine-tune it only if the timbre or artefacts are bad on Basque.
- [ ] Keep the native streaming setup and the target-voice selection.

### Path B — the SNAC talker from this repo on the Qwen thinker
- [ ] Reuse `omni_speech/model/speech_generator/talker.py` unchanged. Only the input size of the gated fusion changes (thinker hidden size, e.g. 3584 for the 7B, instead of 4096).
- [ ] Reuse `dump_snac_tokens.py` outputs, `last_answer_mask`, the `interleave` layout (W a multiple of 7, W/R below the real audio:text ratio), and the Stage 2 recipe from `TRAINING_PLAN.md` Phase 3.
- [ ] Extra work: a small adapter that gets thinker hidden states and token embeddings out of the Qwen model in the format `stage2.py` expects.
- [ ] Bonus: this isolates the effect of the thinker. Latxa thinker + SNAC talker vs Qwen-Omni thinker + SNAC talker is a clean ablation.

**Gate 4:** generated speech CER < 8% (Basque ASR), UTMOS ≥ the Latxa-Omni-SNAC talker, first audio < 500 ms.

---

## Phase 5 — Preference tuning (after a solid SFT)
Same as `TRAINING_PLAN.md` Phase 5:
- **Talker GRPO/DPO** with a composite reward: −CER, + UTMOS, + SECS to the target voice, − a duration penalty. Don't use WER alone.
- **Thinker DPO** on judge-ranked spoken QA pairs. Check ASR and English skills before and after, and keep the SFT checkpoint if anything regresses.

---

## Phase 6 — Comparison and write-up
- [ ] One table, same eval suite, same data budget:

  | System | Basque text | Spoken QA (eu) | ASR (eu) | S2S CER | UTMOS | SECS | Eng. retention | Latency | GPU-hours |
  |---|---|---|---|---|---|---|---|---|---|
  | Latxa-Omni (CTC) | | | | | | | | | |
  | Latxa-Omni-SNAC | | | | | | | | | |
  | Qwen-Omni zero-shot | | | | | | | | | |
  | Qwen-Omni + merge | | | | | | | | | |
  | Qwen-Omni-eu (Path A/B) | | | | | | | | | |

- [ ] Report **GPU-hours to reach each gate**, not just final scores. The efficiency claim is what we are testing.
- [ ] Listening test (MOS/preference) with Basque speakers on about 50 prompts.

---

## Risks

| Risk | Symptom | Mitigation |
|---|---|---|
| Codec encoder not released | Can't tokenize Basque targets | Path B (SNAC talker) |
| Text CPT breaks audio alignment | English speech QA collapses | Multimodal replay, lower LR, LoRA, merge back |
| Latxa-Qwen base ≠ Omni thinker base | Merge impossible or produces garbage | Skip 2a, do CPT in 3b |
| Qwen tokenizer wasteful on Basque | Long sequences, slow training | Measure tokens per word vs Llama-3. Accept it, or limit length |
| Audio encoder weak on Basque | High ASR-WER even after SFT | Encoder-only ASR fine-tune; or replace with the Basque Whisper + projector |
| 4-GPU limit | OOM / slow on 7B | ZeRO-3 + gradient checkpointing; LoRA; iterate on 3B |
| Talker training code missing | No supported recipe | Write our own (we already have the Stage 2 loop), or Path B |

---

## First week, concretely
1. Email the Latxa-Qwen team (Phase 0 questions).
2. Create the `qwen-omni` env and run Qwen2.5-Omni-7B inference on 10 Basque clips.
3. Check whether the codec encoder is released, and decide between Path A and B.
4. Run the full Phase 1 zero-shot eval and fill in the first row of the comparison table.
5. If the bases match, run the α sweep from 2a on the 3B or 7B.
