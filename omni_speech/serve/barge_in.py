"""Turn taking for the duplex demo: when the user starts and stops talking, and what the assistant got to say.

Kept free of model and web code so it can be tested on its own.
"""


class TurnDetector:
    """Speech start and end of turn from per-chunk voice probabilities (e.g. Silero VAD, 32 ms chunks).

    Speech starts after ``min_speech_ms`` of voiced chunks in a row, so breaths, clicks and most
    of the assistant's own echo do not count; the turn ends after ``min_silence_ms`` of silence.
    ``push`` returns "start", "end" or None.
    """

    def __init__(self, chunk_ms=32, threshold=0.5, min_speech_ms=250, min_silence_ms=700):
        self.chunk_ms = chunk_ms
        self.threshold = threshold
        self.min_speech = max(1, round(min_speech_ms / chunk_ms))
        self.min_silence = max(1, round(min_silence_ms / chunk_ms))
        self.reset()

    def reset(self):
        self.speaking = False
        self.voiced = 0
        self.silent = 0

    def push(self, probability):
        if probability >= self.threshold:
            self.voiced += 1
            self.silent = 0
            if not self.speaking and self.voiced >= self.min_speech:
                self.speaking = True
                return "start"
        else:
            self.voiced = 0
            self.silent += 1
            if self.speaking and self.silent >= self.min_silence:
                self.speaking = False
                return "end"
        return None


def heard_text_tokens(text_lengths, played_samples, frame_samples):
    """How many answer text tokens the user heard before cutting in.

    text_lengths[i] is the number of text tokens the LLM had produced when SNAC frame i was made.
    The talker only speaks a frame after reading the text it conditions on, so this is an upper
    bound: it may keep the last few (at most ``talker_read``) tokens that were not yet spoken.
    """
    frames = played_samples // frame_samples
    if frames <= 0 or not text_lengths:
        return 0
    return text_lengths[min(frames, len(text_lengths)) - 1]
