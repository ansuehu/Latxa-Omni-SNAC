import unittest

from omni_speech.serve.barge_in import TurnDetector, heard_text_tokens


class TurnDetectorTest(unittest.TestCase):
    def events(self, detector, probabilities):
        return [(i, e) for i, p in enumerate(probabilities) if (e := detector.push(p))]

    def test_start_needs_min_speech(self):
        detector = TurnDetector(chunk_ms=32, min_speech_ms=96, min_silence_ms=96)
        # Two voiced chunks (64 ms, a click or a breath) are not speech.
        self.assertEqual(self.events(detector, [0.9, 0.9, 0.1, 0.9, 0.9, 0.9]), [(5, "start")])

    def test_end_after_min_silence(self):
        detector = TurnDetector(chunk_ms=32, min_speech_ms=32, min_silence_ms=96)
        events = self.events(detector, [0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1])
        # A short pause inside the turn does not end it.
        self.assertEqual(events, [(0, "start"), (6, "end")])

    def test_reset(self):
        detector = TurnDetector(chunk_ms=32, min_speech_ms=64)
        detector.push(0.9)
        detector.reset()
        self.assertIsNone(detector.push(0.9))
        self.assertEqual(detector.push(0.9), "start")


class HeardTextTokensTest(unittest.TestCase):
    def test_maps_played_frames_to_text(self):
        # Frames 0-3 were made after 3 text tokens, frames 4-7 after 6 (interleave R=3, W=28).
        lengths = [3, 3, 3, 3, 6, 6, 6, 6]
        self.assertEqual(heard_text_tokens(lengths, 0, 2048), 0)
        self.assertEqual(heard_text_tokens(lengths, 2047, 2048), 0)
        self.assertEqual(heard_text_tokens(lengths, 4 * 2048, 2048), 3)
        self.assertEqual(heard_text_tokens(lengths, 5 * 2048 + 10, 2048), 6)

    def test_clamps_to_generated_frames(self):
        self.assertEqual(heard_text_tokens([2, 4], 10 * 2048, 2048), 4)
        self.assertEqual(heard_text_tokens([], 10 * 2048, 2048), 0)


if __name__ == "__main__":
    unittest.main()
