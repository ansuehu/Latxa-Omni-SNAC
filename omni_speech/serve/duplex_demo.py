"""Hands-free voice demo for Latxa-Omni-SNAC: talk over the assistant to interrupt it (barge-in).

    python omni_speech/serve/duplex_demo.py --model-path <stage2 checkpoint> [--port 7861]

Then open http://localhost:7861 (through ``ssh -N -L 7861:<node>:7861 <login node>``; the
microphone needs localhost or https) in Chrome and press "Hasi". Use headphones: the
browser's echo cancellation does not always remove the assistant's own voice.

The page streams 16 kHz microphone audio over a WebSocket. On the server a VAD (Silero when
the ``silero-vad`` package is installed, otherwise an energy threshold) finds the user's turns
(TurnDetector). When a turn ends, the answer streams back as text and 24 kHz PCM, as in
gradio_demo.py. When the user starts talking while the answer is still being generated or
played:

1. generation stops and the page drops the audio it has not played yet;
2. the page reports how many samples it played;
3. the stored answer is cut to the text heard up to there (heard_text_tokens) plus "…",
   so the next turn only sees what the user actually heard.

With a multi-speaker talker the page shows a voice menu; the chosen voice applies from the
next answer on (``--speaker`` sets the starting one).

A WebSocket, not WebRTC, so it goes through an SSH tunnel to a compute node.
"""

import argparse
import asyncio
import json
import os
import tempfile
import threading
from collections import deque

import numpy as np
import soundfile as sf
import torch

from omni_speech.model.speech_generator.snac_codec import SNAC_SAMPLE_RATE, SnacStreamDecoder
from omni_speech.serve.barge_in import TurnDetector, heard_text_tokens
from omni_speech.serve.gradio_demo import Assistant

MIC_RATE = 16000
VAD_CHUNK = 512  # 32 ms at 16 kHz, the chunk Silero VAD takes


def load_vad(args):
    """chunk (512 float32 samples at 16 kHz) -> probability of speech."""
    try:
        from silero_vad import load_silero_vad
    except ImportError:
        print("silero-vad not installed: falling back to an energy VAD (pip install silero-vad)")

        def energy(chunk):
            rms = float(np.sqrt(np.mean(chunk ** 2)) + 1e-9)
            return float(20 * np.log10(rms) > args.energy_threshold)

        return energy
    model = load_silero_vad()  # one per connection: it keeps a recurrent state

    def silero(chunk):
        with torch.no_grad():
            return model(torch.from_numpy(chunk), MIC_RATE).item()

    return silero


class Response:
    def __init__(self, id, entry):
        self.id = id
        self.entry = entry  # its history turn; the text is filled in (and maybe cut) later
        self.cancel = threading.Event()
        self.text_ids = []
        self.text_lengths = []  # text tokens made when each SNAC frame was made
        self.samples = 0  # sent to the page
        self.played = None  # reported by the page
        self.reported = asyncio.Event()
        self.thread = None
        self.finished = None


class Session:
    """One browser connection: its VAD, its conversation and the answer in flight."""

    def __init__(self, websocket, assistant, args, gpu_lock):
        self.websocket = websocket
        self.assistant = assistant
        self.args = args
        self.gpu_lock = gpu_lock
        self.loop = asyncio.get_running_loop()
        self.outbox = asyncio.Queue()
        self.vad = load_vad(args)
        self.turn = TurnDetector(chunk_ms=VAD_CHUNK * 1000 // MIC_RATE, threshold=args.vad_threshold,
                                 min_speech_ms=args.min_speech_ms, min_silence_ms=args.min_silence_ms)
        # Speech starts min_speech_ms after its first chunk: keep those, plus a little before.
        self.preroll = deque(maxlen=(args.min_speech_ms + 300) * MIC_RATE // 1000 // VAD_CHUNK)
        self.pending = np.zeros(0, dtype=np.float32)
        self.speech = None
        self.history = []  # {"features", "text", "user"}, as in gradio_demo.py
        self.response = None
        self.answering = None
        self.next_id = 0
        self.speaker = args.speaker

    def send(self, message):
        """Queue a JSON message (dict) or PCM (bytes); safe from the generation thread."""
        self.loop.call_soon_threadsafe(self.outbox.put_nowait, message)

    async def writer(self):
        while True:
            message = await self.outbox.get()
            if isinstance(message, bytes):
                await self.websocket.send_bytes(message)
            else:
                await self.websocket.send_text(json.dumps(message, ensure_ascii=False))

    async def run(self):
        writer = asyncio.create_task(self.writer())
        try:
            while True:
                message = await self.websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes"):
                    self.on_audio(np.frombuffer(message["bytes"], dtype="<i2").astype(np.float32) / 32768)
                elif message.get("text"):
                    self.on_message(json.loads(message["text"]))
        finally:
            if self.response:
                self.response.cancel.set()
                if self.response.finished:
                    self.response.finished.cancel()
            writer.cancel()

    def on_message(self, message):
        response = self.response
        if message["type"] == "played" and response and message["id"] == response.id:
            response.played = int(message["samples"])
            response.reported.set()
        elif message["type"] == "reset":
            if response:  # forgotten anyway: do not make the next turn wait for a report
                response.cancel.set()
                response.played = response.played or 0
                response.reported.set()
            self.history, self.speech = [], None
            self.turn.reset()
        elif message["type"] == "speaker" and message.get("name") in getattr(self.assistant, "speakers", []):
            self.speaker = message["name"]

    def on_audio(self, samples):
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= VAD_CHUNK:
            chunk, self.pending = self.pending[:VAD_CHUNK], self.pending[VAD_CHUNK:]
            self.preroll.append(chunk)
            if self.speech is not None:
                self.speech.append(chunk)
            event = self.turn.push(self.vad(chunk))
            if event == "start":
                self.speech = list(self.preroll)
                self.send({"type": "vad", "speaking": True})
                self.barge_in()
            elif event == "end":
                audio, self.speech = np.concatenate(self.speech), None
                self.send({"type": "vad", "speaking": False})
                previous = self.answering
                self.answering = asyncio.create_task(self.answer(audio, previous))

    def barge_in(self):
        """The user talks over an answer that is still being made or played: stop it."""
        response = self.response
        if response is None or response.reported.is_set():
            return
        response.cancel.set()
        self.send({"type": "interrupt", "id": response.id})

    async def finish(self, response):
        """Once the page has reported what it played, keep only the heard part of the answer."""
        await asyncio.to_thread(response.thread.join)
        await response.reported.wait()
        frame_samples = self.assistant.codec.model.hop_length * self.assistant.codec.model.vq_strides[0]
        heard = heard_text_tokens(response.text_lengths, response.played, frame_samples)
        cut = response.cancel.is_set() or response.played < response.samples
        if cut and heard < len(response.text_ids):
            response.entry["text"] = self.assistant.decode_text(response.text_ids[:heard]) + "…"
            self.send({"type": "truncated", "id": response.id, "text": response.entry["text"]})

    async def answer(self, audio, previous):
        if previous:
            await previous
        response = self.response
        if response:
            try:  # the page reports right after an interruption, or when it has played everything
                await asyncio.wait_for(asyncio.shield(response.finished), self.args.report_timeout)
            except asyncio.TimeoutError:
                pass
        feature = await asyncio.to_thread(self.encode, audio)
        features = [t["features"] for t in self.history] + [feature]
        answers = [t["text"] for t in self.history]
        user_turns = [t["user"] for t in self.history] + [{"instruction": self.args.instruction, "text": ""}]
        entry = {"features": feature, "text": "", "user": user_turns[-1]}
        self.history.append(entry)
        response = self.response = Response(self.next_id, entry)
        self.next_id += 1
        self.send({"type": "begin", "id": response.id, "user_seconds": round(len(audio) / MIC_RATE, 1)})
        response.thread = threading.Thread(target=self.generate,
                                           args=(response, features, answers, user_turns, self.speaker), daemon=True)
        response.thread.start()
        response.finished = asyncio.create_task(self.finish(response))

    def encode(self, audio):
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav, self.gpu_lock:
            sf.write(wav.name, audio, MIC_RATE)
            return self.assistant.encode(wav.name)

    def generate(self, response, features, answers, user_turns, speaker=None):
        """Runs in a thread: stream the answer to the page until done or cancelled."""
        assistant, args = self.assistant, self.args
        decoder = SnacStreamDecoder(assistant.codec, chunk_frames=args.chunk_frames,
                                    first_chunk_frames=args.first_chunk_frames)

        def send_audio(audio):
            if len(audio) and not response.cancel.is_set():
                response.samples += len(audio)
                self.send((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())

        with self.gpu_lock:
            events = assistant.model.stream_generate(
                assistant.prompt_ids(answers, user_turns),
                speech_embeds=[f.to(assistant.device) for f in features],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                talker_kwargs=assistant.talker_kwargs(args.talker_temperature, speaker),
            )
            try:
                for kind, ids in events:
                    if response.cancel.is_set():
                        break
                    if kind == "text":
                        response.text_ids += ids
                        self.send({"type": "text", "id": response.id,
                                   "text": assistant.decode_text(response.text_ids)})
                    else:
                        response.text_lengths.append(len(response.text_ids))
                        send_audio(decoder.push(ids))
                else:
                    send_audio(decoder.flush())
            finally:
                events.close()
        response.entry["text"] = assistant.decode_text(response.text_ids)
        self.send({"type": "done", "id": response.id, "samples": response.samples})


PAGE = r"""<!doctype html>
<html lang="eu"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Latxa-Omni-SNAC duplex</title>
<style>
  :root { --bg: #fff; --fg: #1d1d1f; --muted: #6e6e73; --user: #eef3ff; --bot: #f4f4f5; --accent: #2563eb; }
  @media (prefers-color-scheme: dark) { :root { --bg: #121214; --fg: #ececf1; --muted: #9a9aa2;
    --user: #1e2a44; --bot: #1f1f23; --accent: #6b9bff; } }
  body { background: var(--bg); color: var(--fg); font: 16px/1.5 system-ui, sans-serif; margin: 0 auto;
         max-width: 760px; padding: 16px; }
  button { font: inherit; padding: 8px 18px; border-radius: 8px; border: 1px solid var(--muted);
           background: var(--bg); color: var(--fg); cursor: pointer; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  select { font: inherit; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--muted);
           background: var(--bg); color: var(--fg); }
  #status { color: var(--muted); margin-left: 12px; }
  #status.speaking { color: var(--accent); font-weight: 600; }
  .turn { padding: 8px 12px; border-radius: 10px; margin: 8px 0; white-space: pre-wrap; }
  .user { background: var(--user); color: var(--muted); }
  .bot { background: var(--bot); }
  .cut { color: var(--muted); text-decoration: line-through; }
</style></head><body>
<h1>Latxa-Omni-SNAC</h1>
<p>Hitz egin; eten dezakezu erantzunaren erdian. / Just talk; interrupt the answer whenever you like.
Erabili entzungailuak. / Use headphones.</p>
<p><button id="start" class="primary">Hasi</button> <button id="reset">Garbitu</button>
<label id="voice-box" hidden> Ahotsa / Voice <select id="voice"></select></label><span id="status"></span></p>
<div id="log"></div>
<script>
const $ = id => document.getElementById(id);
let ws, mic, out, current = null, chunks = [], received = 0, done = false, nodes = new Set(), turns = {};

const LANGS = {es: "gaztelania", en: "ingelesa"};
function sendVoice() { if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: "speaker", name: $("voice").value})); }
fetch("speakers").then(r => r.json()).then(({speakers, current}) => {
  if (!speakers.length) return;
  for (const name of speakers) {
    const [who, lang] = name.split("_"), option = new Option(who[0].toUpperCase() + who.slice(1) +
      (lang ? " (" + (LANGS[lang] || lang) + ")" : ""), name);
    option.selected = name === current; $("voice").add(option);
  }
  $("voice-box").hidden = false;
});
$("voice").onchange = sendVoice;

function status(text, speaking) { $("status").textContent = text; $("status").className = speaking ? "speaking" : ""; }
function add(cls, text) { const div = document.createElement("div"); div.className = "turn " + cls;
  div.textContent = text; $("log").appendChild(div); div.scrollIntoView(); return div; }

function played() {  // samples of the current answer the listener has heard
  const now = out.currentTime - (out.outputLatency || 0);
  return Math.round(chunks.reduce((sum, c) => sum + Math.min(Math.max((now - c.start) * out.sampleRate, 0), c.n), 0));
}
function report() { ws.send(JSON.stringify({type: "played", id: current, samples: played()})); }
function stopPlayback() { nodes.forEach(n => { try { n.stop(); } catch (e) {} }); nodes.clear(); }

function play(bytes) {
  const pcm = new Int16Array(bytes), buffer = out.createBuffer(1, pcm.length, out.sampleRate), data = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768;
  const node = out.createBufferSource(), last = chunks[chunks.length - 1];
  node.buffer = buffer; node.connect(out.destination);
  const start = Math.max(out.currentTime + 0.05, last ? last.start + last.n / out.sampleRate : 0);
  node.start(start); chunks.push({start, n: pcm.length}); received += pcm.length; nodes.add(node);
  node.onended = () => { nodes.delete(node); if (done && nodes.size === 0 && current !== null) { report(); current = null; } };
}

function onMessage(event) {
  if (event.data instanceof ArrayBuffer) { if (current !== null) play(event.data); return; }
  const m = JSON.parse(event.data);
  if (m.type === "vad") status(m.speaking ? "entzuten…" : "pentsatzen…", m.speaking);
  else if (m.type === "begin") { current = m.id; chunks = []; received = 0; done = false;
    add("user", "🎤 " + m.user_seconds + " s"); turns[m.id] = add("bot", ""); status("hizketan…"); }
  else if (m.type === "text" && turns[m.id]) turns[m.id].textContent = m.text;
  else if (m.type === "done" && m.id === current) { done = true; status("");
    if (nodes.size === 0) { report(); current = null; } }
  else if (m.type === "interrupt" && m.id === current) { report(); stopPlayback(); current = null; }
  else if (m.type === "truncated" && turns[m.id]) {
    const div = turns[m.id], full = div.textContent, kept = m.text.replace(/…$/, "");
    div.textContent = kept + "… ";
    const cut = document.createElement("span"); cut.className = "cut";
    cut.textContent = full.startsWith(kept) ? full.slice(kept.length) : full; div.appendChild(cut);
  }
}

$("start").onclick = async () => {
  $("start").disabled = true;
  const stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true,
                                                                    autoGainControl: true, channelCount: 1}});
  mic = new AudioContext({sampleRate: 16000}); out = new AudioContext({sampleRate: 24000});
  const worklet = "class Mic extends AudioWorkletProcessor { process(inputs) { const c = inputs[0][0]; " +
                  "if (c) this.port.postMessage(c.slice(0)); return true; } } registerProcessor('mic', Mic);";
  await mic.audioWorklet.addModule(URL.createObjectURL(new Blob([worklet], {type: "application/javascript"})));
  const node = new AudioWorkletNode(mic, "mic");
  mic.createMediaStreamSource(stream).connect(node);
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.binaryType = "arraybuffer"; ws.onmessage = onMessage; ws.onopen = sendVoice;
  ws.onclose = () => { status("deskonektatuta"); $("start").disabled = false; };
  let pending = [];
  node.port.onmessage = e => {
    pending.push(...e.data);
    if (pending.length < 512 || ws.readyState !== 1) return;
    const pcm = new Int16Array(pending.length);
    for (let i = 0; i < pending.length; i++) pcm[i] = Math.max(-1, Math.min(1, pending[i])) * 32767;
    ws.send(pcm.buffer); pending = [];
  };
  status("prest / ready");
};
$("reset").onclick = () => { if (ws) ws.send(JSON.stringify({type: "reset"})); stopPlayback(); current = null;
  $("log").innerHTML = ""; turns = {}; };
</script></body></html>
"""


def build_app(assistant, args):
    from fastapi import FastAPI, WebSocket
    from fastapi.responses import HTMLResponse

    app = FastAPI()
    gpu_lock = threading.Lock()

    @app.get("/")
    def index():
        return HTMLResponse(PAGE)

    @app.get("/speakers")
    def speakers():
        names = list(getattr(assistant, "speakers", []))
        return {"speakers": names, "current": args.speaker or (names[0] if names else None)}

    @app.websocket("/ws")
    async def websocket(websocket: WebSocket):
        await websocket.accept()
        await Session(websocket, assistant, args, gpu_lock).run()

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True, help="Stage 2 checkpoint (with the talker)")
    parser.add_argument("--legacy-prompt", action="store_true",
                        help="empty instructions use the old fixed prompt (pre-multi-task models)")
    parser.add_argument("--conv-mode", help="chat template; default llama_3, or qwen3_5 for a Qwen3.5 model")
    parser.add_argument("--instruction", default="", help="instruction for every turn (empty: just talk)")
    parser.add_argument("--mel_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_units", type=int, default=4096, help="talker tokens per answer (~50 s)")
    parser.add_argument("--chunk-frames", type=int, default=4, help="SNAC frames (~85 ms each) per audio chunk")
    parser.add_argument("--first-chunk-frames", type=int, default=2)
    parser.add_argument("--fast-talker", action="store_true", help="talker decoding with a CUDA graph per token")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature (0 = greedy)")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--talker-temperature", type=float, default=0.7)
    parser.add_argument("--speaker", help="talker voice (multi-speaker talkers; default: the first in talker_speakers)")
    parser.add_argument("--speakers", help="comma-separated voices to offer in the menu (default: all)")
    parser.add_argument("--vad-threshold", type=float, default=0.5, help="Silero speech probability")
    parser.add_argument("--energy-threshold", type=float, default=-45.0,
                        help="dBFS of speech for the energy VAD (without silero-vad)")
    parser.add_argument("--min-speech-ms", type=int, default=250,
                        help="speech needed to start a turn (or interrupt); higher ignores 'mhm' and echo")
    parser.add_argument("--min-silence-ms", type=int, default=700, help="silence that ends a turn")
    parser.add_argument("--report-timeout", type=float, default=3.0,
                        help="seconds to wait for the page to say how much of the last answer it played")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()

    assistant = Assistant(args)
    if not assistant.has_talker:
        parser.error("needs a Stage 2 checkpoint (with the talker)")
    import uvicorn

    uvicorn.run(build_app(assistant, args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
