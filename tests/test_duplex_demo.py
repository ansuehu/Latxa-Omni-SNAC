"""The duplex demo's WebSocket protocol with a fake model: speak, get an answer, barge in, see it cut."""

import argparse
import json
import time
import unittest

import numpy as np

try:
    import torch
    from fastapi.testclient import TestClient

    from omni_speech.serve import duplex_demo
except ImportError:  # fastapi comes with gradio, which the Qwen env may lack
    duplex_demo = None

FRAME_SAMPLES = 2048


class FakeCodec:
    class model:
        hop_length = 512
        vq_strides = [4]

    def decode(self, tokens):
        return np.zeros(len(tokens) // 7 * FRAME_SAMPLES, dtype=np.float32)


class FakeModel:
    def stream_generate(self, prompt, **kwargs):
        # Like interleave R=3, W=28: 3 text tokens, then 4 frames, again and again.
        for step in range(100):
            yield "text", [3 * step + 1, 3 * step + 2, 3 * step + 3]
            for _ in range(4):
                time.sleep(0.005)
                yield "units", [0] * 7


class FakeAssistant:
    device = "cpu"
    speakers = ["maider", "antton"]

    def __init__(self):
        self.codec = FakeCodec()
        self.model = FakeModel()
        self.prompts = []
        self.voices = []

    def encode(self, path):
        return torch.zeros(1)

    def prompt_ids(self, answers, user_turns):
        self.prompts.append(list(answers))

    def decode_text(self, ids):
        return " ".join(map(str, ids))

    def talker_kwargs(self, temperature, speaker=None):
        self.voices.append(speaker)
        return {"temperature": temperature}


def args():
    return argparse.Namespace(
        energy_threshold=-45.0, vad_threshold=0.5, min_speech_ms=96, min_silence_ms=320, report_timeout=3.0,
        instruction="", chunk_frames=4, first_chunk_frames=2, max_new_tokens=512, temperature=0.0, top_p=0.9,
        talker_temperature=0.7, max_units=4096, fast_talker=False, speaker=None,
    )


def pcm(seconds, loud):
    samples = np.arange(int(seconds * 16000)) / 16000
    audio = 0.3 * np.sin(2 * np.pi * 220 * samples) if loud else np.zeros_like(samples)
    return (audio * 32767).astype("<i2").tobytes()


def until(websocket, kind):
    while True:
        message = websocket.receive()
        if message.get("text"):
            message = json.loads(message["text"])
            if message["type"] == kind:
                return message


@unittest.skipIf(duplex_demo is None, "needs fastapi")
class DuplexDemoTest(unittest.TestCase):
    def setUp(self):
        load_vad = duplex_demo.load_vad
        self.addCleanup(setattr, duplex_demo, "load_vad", load_vad)
        duplex_demo.load_vad = lambda a: (lambda chunk: float(np.abs(chunk).max() > 0.01))
        self.assistant = FakeAssistant()
        self.client = TestClient(duplex_demo.build_app(self.assistant, args()))

    def test_barge_in_cuts_the_answer_to_what_was_heard(self):
        with self.client.websocket_connect("/ws") as websocket:
            websocket.send_bytes(pcm(0.5, True) + pcm(0.5, False))
            begin = until(websocket, "begin")
            received = 0
            while received < 4 * FRAME_SAMPLES * 2:
                received += len(websocket.receive().get("bytes") or b"")
            # The user heard 4 frames (made after text tokens 1-3), then talks over the answer.
            websocket.send_bytes(pcm(0.3, True))
            interrupt = until(websocket, "interrupt")
            self.assertEqual(interrupt["id"], begin["id"])
            websocket.send_text(json.dumps({"type": "played", "id": begin["id"], "samples": 4 * FRAME_SAMPLES}))
            self.assertEqual(until(websocket, "truncated")["text"], "1 2 3…")
            # The next turn's prompt holds the cut answer.
            websocket.send_bytes(pcm(0.5, False))
            until(websocket, "begin")
            self.assertEqual(self.assistant.prompts[-1], ["1 2 3…"])

    def test_answer_played_in_full_is_kept(self):
        with self.client.websocket_connect("/ws") as websocket:
            websocket.send_bytes(pcm(0.5, True) + pcm(0.5, False))
            begin = until(websocket, "begin")
            done = until(websocket, "done")
            websocket.send_text(json.dumps({"type": "played", "id": begin["id"], "samples": done["samples"]}))
            websocket.send_bytes(pcm(0.5, True) + pcm(0.5, False))
            until(websocket, "begin")
            self.assertEqual(self.assistant.prompts[-1], [" ".join(map(str, range(1, 301)))])

    def test_voice_menu_picks_the_next_answers_voice(self):
        self.assertEqual(self.client.get("/speakers").json(), {"speakers": ["maider", "antton"], "current": "maider"})
        with self.client.websocket_connect("/ws") as websocket:
            websocket.send_text(json.dumps({"type": "speaker", "name": "antton"}))
            websocket.send_text(json.dumps({"type": "speaker", "name": "nobody"}))  # unknown: ignored
            websocket.send_bytes(pcm(0.5, True) + pcm(0.5, False))
            until(websocket, "done")
        self.assertEqual(self.assistant.voices, ["antton"])


if __name__ == "__main__":
    unittest.main()
