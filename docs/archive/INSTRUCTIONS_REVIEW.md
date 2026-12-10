# Review: Latxa-70B instruction paraphrases

`multitask_instructions_expanded.json` comes from `expand_instructions.py` (hyperion job 7874925). It keeps the
original seeds first, then Latxa-70B's paraphrases: 40 per task, 150 for `asr`, 390 in total. Edit the JSON
directly: delete or fix lines. Once it is reviewed, the build uses it with `--instructions`.

## Flagged by Claude, and removed (user: "remove the flagged ones", 2026-11-03)

| Task | Instruction | Concern |
|---|---|---|
| asr | Bihurtu ahots hau testu idatzi. | Grammar: probably "testu idatzi bihurtu" or "testu idatzian" |
| asr | Mesedez, bihurtu ahots hau testu idatzi. | Same |
| asr | Mesedez, transkribatu audio hau euskarara. | "into Basque" is odd for transcription |
| asr | Idatzi audioan entzuten dena, xehetasun guztiekin. | "with all the details" could invite a description instead of a transcript |
| tts | Nola irakurri behar dut ozenki testu hau? | Asks *how the user* should read it; the answer would be advice, not reading it |
| st_en | Audio honen edukia ingelesez entzun nahi dut. | "hear" in English, but the output is text (OK if the talker later speaks it?) |
| st_en_text | Itzuli testu hau, mesedez. | No target language |
| st_en_text | Idatzi ingelesez testu honen esanahia. | "the meaning", which could invite a paraphrase |
| st_es | Zer esaten du audioak? Erantzun gaztelaniaz. | (my seed) could be read as "answer the question in Spanish", i.e. chat |
| st_es | Audio hau gaztelaniaz entzun nahi dut, itzuli dezakezu? | "hear", as above |
| st_es | Gaztelaniaz nola entzuten da audio hau? | Odd phrasing |
| st_es_text | Zein da gaztelaniazko esamoldea? | "expression" rather than translation |
