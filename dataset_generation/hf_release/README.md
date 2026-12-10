---
language:
- eu
- en
- es
pretty_name: Latxa-Omni-SNAC data
tags:
- speech
- spoken-dialogue
- speech-to-speech
- basque
- snac
configs:
- config_name: stage1_multitask_v3
  data_files:
  - split: train
    path: stage1_multitask_v3/train.parquet
  - split: dev
    path: stage1_multitask_v3/dev.parquet
  - split: test
    path: stage1_multitask_v3/test.parquet
  - split: test_mt
    path: stage1_multitask_v3/test_mt.parquet
  - split: test_asr
    path: stage1_multitask_v3/test_asr.parquet
  - split: test_tts
    path: stage1_multitask_v3/test_tts.parquet
  - split: test_st_en
    path: stage1_multitask_v3/test_st_en.parquet
  - split: test_st_es
    path: stage1_multitask_v3/test_st_es.parquet
  - split: test_st_en_text
    path: stage1_multitask_v3/test_st_en_text.parquet
  - split: test_st_es_text
    path: stage1_multitask_v3/test_st_es_text.parquet
  - split: test_st_en_instructs2s
    path: stage1_multitask_v3/test_st_en_instructs2s.parquet
  - split: test_st_en_text_instructs2s
    path: stage1_multitask_v3/test_st_en_text_instructs2s.parquet
  - split: test_followup
    path: stage1_multitask_v3/test_followup.parquet
  - split: test_para
    path: stage1_multitask_v3/test_para.parquet
- config_name: stage2_snac_multispk
  data_files:
  - split: train
    path: stage2_snac_multispk/train.parquet
  - split: dev
    path: stage2_snac_multispk/dev.parquet
  - split: dev_cs
    path: stage2_snac_multispk/dev_cs.parquet
  - split: dev_spk
    path: stage2_snac_multispk/dev_spk.parquet
  - split: test
    path: stage2_snac_multispk/test.parquet
  - split: test_mt
    path: stage2_snac_multispk/test_mt.parquet
- config_name: answers_short
  data_files:
  - split: train
    path: answers_short/train.parquet
  - split: dev
    path: answers_short/dev.parquet
  - split: test
    path: answers_short/test.parquet
  - split: test_mt
    path: answers_short/test_mt.parquet
---

# Latxa-Omni-SNAC data

Training data for [Latxa-Omni-SNAC](https://github.com/ansuehu/Latxa-Omni-SNAC), a Basque speech-to-speech
assistant ([model](https://huggingface.co/Ansu/Latxa-Omni-SNAC-Qwen3.5-4B)). A Whisper encoder and a Basque LLM
(the *thinker*) understand spoken Basque; a SNAC *talker* speaks the answer.

This repo holds only the data made for this project. Data that is already on the Hub is not copied: the
[prepare script](https://github.com/ansuehu/Latxa-Omni-SNAC/blob/main/dataset_generation/hf_release/prepare.py)
rebuilds it from the original repos.

## What is here

| Path | Contents |
| --- | --- |
| `stage1_multitask_v3/` | Stage 1 (thinker) rows: 497,283 train. Spoken chat, ASR, speech translation eu→en/es (spoken and typed), read-aloud, Magpie text replay, spoken follow-ups and emotion tasks. |
| `stage2_snac_multispk/` | Stage 2 (talker) rows: 602,016 train. Each row is a conversation plus `answer_snac`, the SNAC tokens of the last assistant turn, in six voices. |
| `answers_short/` | The 224,178 InstructS2S conversations with Latxa-Llama-3.1-70B answers, rewritten to at most 60 words in a spoken register. |
| `audio/questions/` | Basque user questions, synthesised with OmniVoice in Common Voice voices (InstructS2S-200K and its multi-turn augmentation). |
| `audio/answers_wav/`, `audio/answers_snac/` | Spoken answers (OmniVoice, voice "Maider", 24 kHz) and their flat SNAC tokens (`.npy`). |
| `audio/roman/` | 2,985 answers re-synthesised after spelling out Roman numerals. |
| `audio/antton_answers/` | Answers synthesised in a second Basque voice (Antton) and their SNAC tokens. |
| `audio/codeswitch/` | 30k code-switching sentences (Basque, Spanish and English with foreign named entities), speech and SNAC tokens. |
| `audio/followups/` | Spoken context-dependent follow-up questions. |
| `raw/` | Generation outputs: Latxa-70B answers (full and short), eu→en/es translations, follow-ups, emotion replies, code-switching sentences. |

Rows store file paths relative to the datasets root (for example
`latxa70b_answers_short_tts/snac/train/00070000/00073567.npy`). The tar files keep the same paths.

A SNAC token is `slot * 4096 + code`, with 7 tokens per ~85 ms frame (Orpheus order). Decode with
`omni_speech/model/speech_generator/snac_codec.py` from the code repo.

### Left out, rebuilt by the prepare script

| Data | Source on the Hub | Used by |
| --- | --- | --- |
| Real Basque speech for ASR and speech translation (`latxa_omni_multitask/audio/asr/`) | [HiTZ/composite_corpus_eu_v2.1](https://huggingface.co/datasets/HiTZ/composite_corpus_eu_v2.1) | Stage 1 `asr`, `st_en`, `st_es` |
| English emotional speech (`paralinguistic_v3/wav/`) | [mteb/crema-d](https://huggingface.co/datasets/mteb/crema-d), [birgermoell/ravdess](https://huggingface.co/datasets/birgermoell/ravdess), [AbstractTTS/ESD_english](https://huggingface.co/datasets/AbstractTTS/ESD_english) | Stage 1 emotion tasks |

### Left out, not rebuilt

The talker's read-aloud rows in four extra voices (Aintzane and Mikel in Spanish, Cori and Phil in English, from
studio corpora and [Hi-Fi TTS](https://www.openslr.org/109/)) and Antton's studio recordings. The prepare script
drops these Stage 2 rows (about 49k) unless you have the recordings and encode them with
`dataset_generation/speakers/encode_list.py`.

## How to prepare it

Everything below runs from the root of the code repo, in either conda environment.

```bash
export PYTHONPATH=$(pwd)
HF=/path/to/hf_downloads     # downloads
DS=/path/to/datasets         # training folders are written here

# 1. This repo (about 1 TB with the answer audio)
hf download Ansu/Latxa-Omni-SNAC-data --repo-type dataset --local-dir $HF/Latxa-Omni-SNAC-data

# 2. The public sources that were not copied
hf download HiTZ/composite_corpus_eu_v2.1 --repo-type dataset --local-dir $HF/composite_corpus_eu_v2.1
hf download mteb/crema-d --repo-type dataset --local-dir $HF/emotion/crema_d_mteb
hf download birgermoell/ravdess --repo-type dataset --local-dir $HF/emotion/birgermoell_ravdess
hf download AbstractTTS/ESD_english --repo-type dataset --local-dir $HF/emotion/AbstractTTS_ESD_english

# 3. Unpack, rebuild the left-out audio and write load_from_disk datasets with absolute paths
python dataset_generation/hf_release/prepare.py --repo-dir $HF/Latxa-Omni-SNAC-data --ds-root $DS \
    --composite-dir $HF/composite_corpus_eu_v2.1 --emotion-dir $HF/emotion
```

The script can be re-run: it skips tars it has unpacked and clips that exist. At the end it prints, per split,
how many rows it kept and how many it dropped because a file was missing.

If you only need one stage, download part of the repo with `--include`:

- Stage 1: `stage1_multitask_v3/*`, `audio/questions/*`, `audio/followups/*`.
- Stage 2: `stage2_snac_multispk/*`, `audio/questions/*`, `audio/answers_snac/*`, `audio/roman/*`,
  `audio/antton_answers/*`, `audio/codeswitch/*`. The answer waveforms (`audio/answers_wav/`) are not needed
  for training, since the talker reads the SNAC tokens.

Then train as in the code repo's README:

```bash
DATASET=$DS/latxa_omni_multitask_v3_hf sbatch omni_speech/train/run_stage1_lora.slurm
DATASET=$DS/latxa70b_answers_short_tts/dataset_snac_multispk sbatch omni_speech/train/run_stage2.slurm
```

## How it was made

- **Questions:** InstructS2S-200K, translated to Basque and spoken by OmniVoice with Common Voice reference voices.
- **Answers:** Latxa-Llama-3.1-70B-Instruct, then shortened to at most 60 words. Numbers and Roman numerals are
  spelled out only for synthesis; the text keeps the digits.
- **Answer speech:** OmniVoice, filtered by Basque ASR, then encoded with SNAC 24 kHz.
- **Translations:** Latxa-70B translations of the composite corpus transcripts and of EusParallel sentences.
- **Follow-ups and emotion replies:** written by Latxa-70B; follow-up questions spoken by OmniVoice.

Almost all Basque speech here is synthetic. Details are in the code repo under `docs/`.
