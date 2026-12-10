import os
import tempfile
import types
import unittest

import torch
from safetensors.torch import save_file

from omni_speech.constants import IGNORE_INDEX
from omni_speech.model.builder import TALKER_WEIGHTS_NAME, load_talker_weights
from omni_speech.model.speech_generator.snac_codec import CODEBOOK_SIZE, FRAME_TOKENS, flatten_codes
from omni_speech.model.speech_generator.talker import SpeechGeneratorSNAC, last_answer_mask

TINY = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8}
SPEAKERS = ["maider", "antton"]
GREEDY = {"temperature": 0, "repetition_penalty": 1.0}


def tiny_talker(layout="interleave", speakers=SPEAKERS):
    config = types.SimpleNamespace(
        hidden_size=48, talker_config=TINY, talker_layout=layout, talker_read=2,
        talker_write=7, talker_attn_implementation="eager", talker_speakers=speakers,
    )
    torch.manual_seed(0)
    return SpeechGeneratorSNAC(config)


def random_units(frames):
    return flatten_codes([torch.randint(0, CODEBOOK_SIZE, (frames * n,)) for n in (1, 2, 4)])


def same_text_two_voices():
    """One answer (same hidden states) with different audio for each speaker."""
    torch.manual_seed(1)
    hidden = torch.randn(1, 10, 48).expand(2, -1, -1)
    text_embeds = torch.randn(1, 10, 48).expand(2, -1, -1)
    labels = torch.full((2, 10), IGNORE_INDEX)
    labels[:, 3:9] = 1
    units = torch.stack([random_units(3), random_units(3)])
    return hidden, labels, text_embeds, units


class SpeakerTalkerTest(unittest.TestCase):
    def test_loss_reaches_speaker_embedding(self):
        for layout in ("prefix", "interleave"):
            talker = tiny_talker(layout)
            loss = talker(*same_text_two_voices(), speakers=torch.tensor([0, 1]))
            loss.backward()
            self.assertTrue(talker.speaker_embed.weight.grad.abs().sum() > 0, layout)

    def test_speaker_picks_the_voice(self):
        # Trained on the same text with different audio per speaker, greedy decoding must
        # give each speaker its own audio: the speaker is laid out the same in training and generation.
        for layout in ("prefix", "interleave"):
            talker = tiny_talker(layout)
            hidden, labels, text_embeds, units = same_text_two_voices()
            speakers = torch.tensor([0, 1])
            optimizer = torch.optim.Adam(talker.parameters(), lr=3e-3)
            for _ in range(200):
                optimizer.zero_grad()
                loss = talker(hidden, labels, text_embeds, units, speakers=speakers)
                loss.backward()
                optimizer.step()
            self.assertLess(loss.item(), 0.1, layout)
            talker.eval()
            mask = last_answer_mask(labels[0])
            cond = talker.fuse(hidden[0][mask], text_embeds[0][mask])
            for index, name in enumerate(SPEAKERS):
                generated = talker.generate_units(cond, speaker=name, **GREEDY)
                self.assertEqual(generated.tolist(), units[index].tolist(), (layout, name))
            default = talker.generate_units(cond, **GREEDY)
            self.assertEqual(default.tolist(), units[0].tolist(), layout)

    def test_fast_decoder_with_speaker(self):
        for layout in ("prefix", "interleave"):
            talker = tiny_talker(layout).eval()
            torch.nn.init.normal_(talker.lm_head.weight, std=0.5)
            cond = talker.fuse(torch.randn(9, 48), torch.randn(9, 48))
            for name in SPEAKERS:
                slow = talker.generate_units(cond, speaker=name, max_tokens=42, **GREEDY)
                fast = talker.generate_units(cond, speaker=name, max_tokens=42, fast=True, max_conds=16, **GREEDY)
                self.assertEqual(fast.tolist(), slow.tolist(), (layout, name))

    def test_frame_slots_with_speaker(self):
        talker = tiny_talker().eval()
        cond = talker.fuse(torch.randn(5, 48), torch.randn(5, 48))
        units = talker.generate_units(cond, speaker="antton", max_tokens=35)
        self.assertTrue(torch.equal(units // CODEBOOK_SIZE, torch.arange(len(units)) % FRAME_TOKENS))

    def test_speaker_names(self):
        talker = tiny_talker()
        self.assertEqual(talker.speaker_id(None), 0)
        self.assertEqual(talker.speaker_id(""), 0)
        self.assertEqual(talker.speaker_id("antton"), 1)
        with self.assertRaises(ValueError):
            talker.speaker_id("nobody")
        single = tiny_talker(speakers=None)
        self.assertFalse(hasattr(single, "speaker_embed"))
        with self.assertRaises(ValueError):
            single.generate_units(torch.randn(3, 32), speaker="maider")

    def test_single_speaker_checkpoint_loads(self):
        single = tiny_talker(speakers=None)
        multi = tiny_talker()
        with tempfile.TemporaryDirectory() as path:
            state = {f"speech_generator.{k}": v for k, v in single.state_dict().items()}
            save_file(state, os.path.join(path, TALKER_WEIGHTS_NAME))
            load_talker_weights(types.SimpleNamespace(speech_generator=multi), path)
            self.assertTrue(torch.equal(multi.gate.weight, single.gate.weight))
            # The other way round would drop a trained speaker embedding: refuse it.
            save_file({f"speech_generator.{k}": v for k, v in multi.state_dict().items()},
                      os.path.join(path, TALKER_WEIGHTS_NAME))
            with self.assertRaises(RuntimeError):
                load_talker_weights(types.SimpleNamespace(speech_generator=single), path)


if __name__ == "__main__":
    unittest.main()
