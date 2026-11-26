"""Live speaker-lane server (local only).

Browser streams 16 kHz mono Float32 PCM over a WebSocket. The server runs
Nemotron-3-Diarization in streaming mode (who speaks when) and re-decodes a
sliding window with Parakeet TDT v3 (what is said, with word times), commits
stable words, attaches speakers, finds self-introduced names, and pushes JSON
events back to the page.

Run:  uv run python server.py  [--port 8770] [--preset low|ultra_low] [--turns off|pause|kuroko] [--save-audio DIR]
                               [--prime NAME=clip.wav ...] [--prime-dir DIR]   (voice priming: your OWN voice only, see README)
                               [--only-me [NAME]] [--only-me-no-fills]   (dictation view: only the primed voice; needs priming)
Open: http://127.0.0.1:8770
"""
import argparse
import asyncio
import json
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from aiohttp import WSMsgType, web
from mlx_audio.stt import load as load_stt
from mlx_audio.vad import load as load_vad

import live_core as lc
import only_me as om
import turn_core as tc
import voices as vc

pc = vc.pc  # priming_core (experiments/priming-20261118)

SR = 16000
BACKGROUND = -1  # words the diarizer attributes to nobody (e.g. distant speech, noise)
HERE = pathlib.Path(__file__).resolve().parent
def _init_worker():
    mx.set_default_stream(mx.new_stream(mx.gpu))  # MLX streams are per thread


WORKER = ThreadPoolExecutor(max_workers=1, initializer=_init_worker)  # MLX work is serialized on one thread
TURN_WORKER = ThreadPoolExecutor(max_workers=1)  # ONNX (Silero/Kuroko) on CPU, off the event loop and off the MLX thread


ASR_MODELS = {  # same Parakeet TDT architecture and loader; Ultra = Moondream's post-trained v3 (docs/local-speech-models.md §1.3)
    "ultra": "selcukkubur/parakeet-ultra-mlx",
    "v3": "mlx-community/parakeet-tdt-0.6b-v3",
}


class Models:
    def __init__(self, preset, asr="ultra"):
        self.asr_id = ASR_MODELS.get(asr, asr)
        self.asr = load_stt(self.asr_id)
        self.diar = load_vad("mlx-community/Nemotron-3-Diarization")
        self.diar.set_streaming_config(preset)
        proc = self.diar._processor_config
        self.frame_s = proc.hop_length / self.diar.sample_rate * self.diar.config.output_subsampling_factor
        self.n_spk = self.diar.config.num_speakers


class PrimeError(RuntimeError):
    """Voice priming did not give every clip its own slot: the session is refused (never a wrong name)."""


class Session:
    ASR_EVERY = 0.5      # s of new audio between ASR decodes
    WINDOW = 10.0        # s decoded per ASR pass (max)
    INTRO_WORDS = 40     # words per speaker searched for a self-introduction

    def __init__(self, models, send, save_dir=None, turns="off", flush=None, primes=None, me_name=None, me_fills=True):
        self.m, self.send, self.save_dir, self.turns, self.flush = models, send, save_dir, turns, flush
        self.me_fills = me_fills          # only-me: do neighbour-rule fills inside my turn count as mine? (docs: Only-me switch)
        self.audio = np.zeros(0, dtype=np.float32)
        self.fed = 0                      # samples given to diarization
        self.last_asr = 0                 # samples at last ASR decode
        self.named = {}
        self.primed = {}                  # slot -> name of voices primed into the diarizer (--prime / --prime-dir)
        if primes:
            # Voice priming: the clips go through the diarizer first (state + track continue with the live audio, whose times
            # start after the priming; track.skip). The ASR never sees them. Never final=True.
            pr = prime_diarizer(models, primes)
            self.state, self.track = pr.state, pr.track
            self.primed = dict(pr.slot_to_name)
            self.named.update(self.primed)
        else:
            self.state = models.diar.init_streaming_state()
            self.track = lc.SpeakerTrack(models.frame_s, models.n_spk)
        self.me = om.resolve_me(self.primed, me_name)   # (slot, name) of the primed voice that counts as "me", or None
        self.commit = lc.AgreementCommitter(force_after=4.0)
        self.words, self.pending = [], []
        self.intro = {}                   # speaker -> list of first words
        self.finder = lc.NameFinder()
        self.gate = lc.LevelGate(gap_db=35.0)
        self.stats = {"asr_ms": 0, "diar_ms": 0, "turn_ms": 0}
        # turn-taking signal (--turns pause|kuroko): see docs/live-lanes.md
        self.room = self.eng = None
        self.flush_upto, self.flush_due = 0.0, False
        self.tev = []              # masked-engine events (turn_end, interrupt, backchannel, turn_start)
        self.room_starts = []      # onsets of turn starts seen on the mono signal (VAD only, no diarizer lag)
        self.last_by_spk, self.last_word = {}, None  # last labelled word per speaker / overall
        self.bc_queue, self.sus_queue, self.trace_t = [], [], 0.0
        self.bc_done = []          # emitted backchannel marks: words committed/labelled later still join them
        if turns != "off":
            import turn_models as tm
            self.room = tm.TurnEngine(1, mode="room", use_model=False, policy=tc.Policy(known_s=flush or 0.26))
            self.eng = tm.TurnEngine(models.n_spk, mode="masked", use_model=(turns == "kuroko"))

    # --- MLX work (runs on WORKER thread) ---
    def _diar(self, chunk, final):
        t = time.time()
        r, self.state = self.m.diar.feed(chunk, self.state, SR, final=final)
        self.track.add(np.array(r.speaker_probs))
        self.stats["diar_ms"] = round((time.time() - t) * 1000)

    def _asr(self, final, flush_upto=0.0):
        t = time.time()
        end = len(self.audio) / SR
        start = max(0.0, end - self.WINDOW)  # always full context; committer drops already-committed words
        chunk = mx.array(self.audio[int(start * SR):])
        res = self.m.asr.decode(self.m.asr._log_mel_spectrogram(chunk))[0]
        toks = [{"t": tk.text, "s": tk.start + start, "e": tk.start + tk.duration + start}
                for s in res.sentences for tk in s.tokens]
        words = lc.words_from_tokens(toks)
        new, partial = self.commit.update(words, float("inf") if final else end)
        if flush_upto and not final:  # pause detected: words that ended before it are complete
            extra, partial = self.commit.flush(partial, flush_upto)
            new = new + extra
        self.stats["asr_ms"] = round((time.time() - t) * 1000)
        return new, partial

    # --- turn-taking signal (ONNX on TURN_WORKER) ---
    def _turn_step(self):
        t = time.time()
        for e in self.room.advance(self.audio, None, 0.0, float("inf")):  # mono VAD: no diarizer lag
            if e["type"] == "unit_end" and self.flush:
                self.flush_upto, self.flush_due = max(self.flush_upto, e["end"] + 0.15), True
            elif e["type"] == "turn_start":
                self.room_starts.append(e["onset"])
        ev = self.eng.advance(self.audio, self.track.live_p, self.m.frame_s, self.track.covered_until)
        self.tev += ev
        self.stats["turn_ms"] = round((time.time() - t) * 1000)
        return ev

    def _turn_events(self, ev):
        """UI events for new masked-engine events and the claim/hold trace (0.2 s resolution)."""
        out = []
        for e in ev:
            if e["type"] == "backchannel" and self.turns == "kuroko":
                self.bc_queue.append(e)
            if e["type"] in ("turn_end", "interrupt", "turn_start") or (e["type"] == "backchannel" and self.turns == "kuroko"):
                out.append({**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items() if k != "type"}, "type": "tev", "kind": e["type"]})
        tr = self.eng.trace
        i0 = int(round(self.trace_t / 0.04))
        rows = []
        slots = sorted(self.eng.vads)
        for i in range(i0, len(tr) - 4, 5):
            chunk = tr[i:i + 5]
            sound = [any(c[1][s] for c in chunk) for s in slots]
            claim = [round(max(c[2][s] for c in chunk), 2) for s in slots] if chunk[0][2] is not None else None
            hold = [round(max(c[3][s] for c in chunk), 2) for s in slots] if chunk[0][3] is not None else None
            rows.append([chunk[-1][0], sound, claim, hold])
            self.trace_t = chunk[-1][0]
        if rows:
            out.append({"type": "trace", "slots": slots, "rows": rows})
        return out

    def _resolve_marks(self, final=False):
        """Backchannel marks and suspicious-change flags need labelled words around the event (kuroko mode only)."""
        out, keep = [], []
        now = len(self.audio) / SR
        for e in self.bc_queue:
            span_words = [w for w in self.words if w["spk"] == e["spk"] and w["e"] > e["start"] - 0.1 and w["s"] < e["end"] + 0.1]
            unlabelled = [w for w in self.words if w["spk"] is None and w["s"] < e["end"] + 0.1]
            if (unlabelled or self.commit.committed_until < e["end"] + 0.1) and not final and now < e["end"] + 3.0:
                keep.append(e)
                continue
            ids = [w["id"] for w in span_words] if len(span_words) <= 3 else []
            mark = {"type": "bc", "spk": e["spk"], "over": e["over"], "start": round(e["start"], 2), "end": round(e["end"], 2),
                    "ids": ids, "text": " ".join(w["w"] for w in span_words) if ids else ""}
            self.bc_done.append(mark)
            out.append(dict(mark))
        self.bc_queue = keep
        keep = []
        for prev, w in self.sus_queue:
            if self.eng.t_done < w["s"] + 1.5 and not final:
                keep.append((prev, w))
                continue
            if tc.suspicious_changes([dict(prev), dict(w)], self.tev):
                out.append({"type": "sus", "id": w["id"]})
        self.sus_queue = keep
        return out

    def config_event(self, turns, only_me=False):
        """First event: turn mode + the \"me\" voice (any primed voice enables the page toggle) + whether the page opens in only-me mode."""
        return {"type": "config", "turns": turns, "me": {"slot": self.me[0], "name": self.me[1]} if self.me else None, "only_me": bool(only_me and self.me)}

    def name_events(self):
        """Names known at session start (primed voices): the lanes are titled before anybody speaks."""
        return [{"type": "name", "spk": slot, "name": name, "primed": True} for slot, name in sorted(self.primed.items())]

    # --- event loop side ---
    async def feed(self, pcm):
        self.audio = np.concatenate([self.audio, pcm])
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(WORKER, self._diar, self.audio[self.fed:], False)
        self.fed = len(self.audio)
        out = []
        if self.eng:
            out += self._turn_events(await loop.run_in_executor(TURN_WORKER, self._turn_step))
        if len(self.audio) - self.last_asr >= self.ASR_EVERY * SR or (self.flush_due and len(self.audio) - self.last_asr >= 0.1 * SR):
            self.last_asr = len(self.audio)
            upto, self.flush_due = (self.flush_upto, False) if self.eng else (0.0, False)
            new, partial = await loop.run_in_executor(WORKER, self._asr, False, upto)
            out += self._commit_words(new)
            out.append({"type": "partial", "text": " ".join(w for w, _, _ in partial)})
        out += self._resolve_pending()
        if self.eng and self.turns == "kuroko":
            out += self._resolve_marks()
        out.append({"type": "stats", "audio_s": round(len(self.audio) / SR, 2),
                    "spk_until": self.track.covered_until, "text_until": round(self.commit.committed_until, 2),
                    "gate_th": round(self.gate.threshold, 1), "gate_gap": self.gate.gap, **self.stats})
        await self.send(out)

    async def finish(self):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(WORKER, self._diar, np.zeros(0, dtype=np.float32), True)
        new, _ = await loop.run_in_executor(WORKER, self._asr, True)
        out = self._commit_words(new) + [{"type": "partial", "text": ""}]
        if self.eng:
            out += self._turn_events(await loop.run_in_executor(TURN_WORKER, self._turn_step))
        out += self._resolve_pending(final=True)
        if self.eng and self.turns == "kuroko":
            out += self._resolve_marks(final=True)
        await self.send(out + [{"type": "done"}])
        self.save()

    def save(self):
        """Opt-in (--save-audio DIR): keep the session audio + words for diagnosis (private, local)."""
        if not self.save_dir or not len(self.audio):
            return
        import wave
        stem = pathlib.Path(self.save_dir) / time.strftime("live-%Y%m%d-%H%M%S")
        with wave.open(str(stem) + ".wav", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(self.audio, -1, 1) * 32767).astype(np.int16).tobytes())
        (stem.with_suffix(".json")).write_text(json.dumps({"words": self.words}, ensure_ascii=False))
        print("saved", stem, flush=True)

    def _commit_words(self, new):
        out = []
        for w, s, e in new:
            wid = len(self.words)
            self.words.append({"id": wid, "w": w, "s": round(s, 2), "e": round(e, 2), "spk": None})
            self.pending.append(wid)
            out.append({"type": "word", **self.words[-1]})
        return out

    QUIET_DB = 12.0       # s/dB: a quiet turn-start word may be this far below the gate ...
    QUIET_GAP = 0.5       # ... and the speaker must start within this after the word
    NEIGHBOUR_GAP = 1.0   # s; loud speakerless word joins a speaker word this close
    NEIGHBOUR_WAIT = 2.0  # s of audio a loud speakerless word may wait for its next neighbour

    def _resolve_pending(self, final=False):
        """Label pending words strictly in order (a waiting word holds back later ones)."""
        out, i = [], 0
        now = len(self.audio) / SR
        while i < len(self.pending):
            wid = self.pending[i]
            w = self.words[wid]
            spk = self.track.speaker_for(w["s"], w["e"])
            if spk is lc.PENDING and not final:
                break
            db = lc.word_db(self.audio, SR, w["s"], w["e"])
            w["db"] = round(db, 1)
            filled = False
            if spk is lc.PENDING or self.gate.is_background(db):
                quiet_start = spk is not lc.PENDING and self.eng is not None and db >= self.gate.threshold - self.QUIET_DB
                spk = BACKGROUND  # far quieter than the room's speakers
                started = quiet_start and any(w["s"] - 0.2 <= o <= w["e"] + self.QUIET_GAP for o in self.room_starts)
                if quiet_start and not started and not final and now < w["e"] + 1.0:
                    break  # the turn-start confirmation (0.5 s of sound) may not have arrived yet
                if started:
                    # quiet first word of a turn: it joins the speaker the diarizer finds right after it (see docs)
                    nb = self.track.speaker_for(w["e"], w["e"] + self.QUIET_GAP)
                    if nb is lc.PENDING:
                        if not final and now < w["e"] + self.NEIGHBOUR_WAIT:
                            break
                        nb = None
                    if nb is not None:
                        spk, filled = nb, True
            elif spk is None:     # loud, but the diarizer saw nobody: try the neighbouring words
                nb, wait = self._neighbour(wid, final, now)
                if wait:
                    break
                spk, filled = (nb, True) if nb is not None else (BACKGROUND, False)
            if spk != BACKGROUND and not filled:
                self.gate.add(db)
            w["spk"], w["filled"] = spk, filled
            ev = {"type": "label", "id": wid, "spk": spk, "db": w["db"], "filled": filled}
            if self.me:       # only-me view: the page / sim_client show just these words (the pipeline is the same)
                ev["me"] = om.mine(spk, filled, self.me[0], self.me_fills)
            if self.eng and spk != BACKGROUND:
                ev["para"] = self._starts_paragraph(w)
            out.append(ev)
            if spk != BACKGROUND:
                for m in self.bc_done:  # a word committed after its backchannel mark was sent
                    if m["spk"] == spk and w["e"] > m["start"] - 0.1 and w["s"] < m["end"] + 0.1 and wid not in m["ids"] and len(m["ids"]) < 3:
                        m["ids"].append(wid)
                        out.append({"type": "bc", "late": True, "spk": spk, "over": m["over"], "start": m["start"], "end": m["end"], "ids": [wid], "text": ""})
                out += self._intro(spk, w["w"])
            i += 1
        self.pending = self.pending[i:]
        return out

    def _starts_paragraph(self, w):
        """New paragraph in the speaker's lane when one of their turns ended between their previous word and this one.
        Also queues speaker changes for the suspicious-change check (kuroko mode)."""
        prev, last = self.last_by_spk.get(w["spk"]), self.last_word
        self.last_by_spk[w["spk"]], self.last_word = w, w
        if last is not None and last["spk"] != w["spk"] and self.turns == "kuroko":
            self.sus_queue.append((dict(last), dict(w)))
        return prev is None or any(e["type"] == "turn_end" and e["spk"] == w["spk"] and prev["e"] - 0.3 <= e["stop"] <= w["s"]
                                   for e in self.tev)

    def _neighbour(self, wid, final, now):
        """(speaker or None, wait?) from the previous labelled word and the next committed word."""
        w = self.words[wid]
        prev = self.words[wid - 1] if wid > 0 else None
        nxt = None
        if wid + 1 < len(self.words):
            n = self.words[wid + 1]
            nspk = self.track.speaker_for(n["s"], n["e"])
            if nspk is lc.PENDING:
                if not final and now < w["e"] + self.NEIGHBOUR_WAIT:
                    return None, True
            elif nspk is not None and not self.gate.is_background(lc.word_db(self.audio, SR, n["s"], n["e"])):
                nxt = {"s": n["s"], "spk": nspk}
        elif not final and now < w["e"] + self.NEIGHBOUR_WAIT:
            return None, True  # next word not transcribed yet
        return lc.neighbour_speaker(w, prev, nxt, self.NEIGHBOUR_GAP), False

    def _intro(self, spk, word):
        if spk in self.named:
            return []
        buf = self.intro.setdefault(spk, [])
        if len(buf) >= self.INTRO_WORDS:
            return []
        buf.append(word)
        name = self.finder.find(" ".join(buf))
        if name:
            self.named[spk] = name
            return [{"type": "name", "spk": spk, "name": name}]
        return []


def prime_diarizer(models, primes):
    """Prime a fresh diarizer state with the voice clips [(name, wav)]; PrimeError if a clip does not get its own slot."""
    pr = pc.prime(models.diar, primes, gap_s=1.0, trail_s=2.0, frame_s=models.frame_s, n_spk=models.n_spk, align_frames=True)
    if pr.issues:
        raise PrimeError("voice priming failed: " + ", ".join(pr.issues))
    return pr


def describe_primes(pr, primes):
    """Startup report lines per clip (slot, speech seconds, verdict). PrimeError if the enrollment check REFUSES a clip
    (too little speech, level outside the sane band, clipping): a bad clip must not start the server."""
    lines = []
    for k, (name, wav) in enumerate(primes):
        verdict, why = vc.assess(vc.level_stats(wav), pr.report[k], [], 0.0)
        if verdict == "REFUSED":
            raise PrimeError(f"voice clip {name!r} refused by the enrollment check: {'; '.join(why)}")
        lines.append(f"primed: {name} -> slot {pr.report[k]['slot']} ({pr.report[k]['active_s']:.1f} s of speech; {verdict}{': ' + '; '.join(why) if why else ''})")
    return lines


async def ws_handler(request):
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)

    async def send(events):
        await ws.send_str(json.dumps(events))

    try:
        session = await asyncio.get_running_loop().run_in_executor(
            WORKER, Session, request.app["models"], send, request.app["save_dir"], request.app["turns"], request.app["flush"],
            request.app["primes"], request.app["me_name"], request.app["me_fills"])
    except PrimeError as e:
        await send([{"type": "error", "message": str(e)}])
        await ws.close()
        return ws
    await send([session.config_event(request.app["turns"], request.app["only_me"])] + session.name_events())
    async for msg in ws:
        if msg.type == WSMsgType.BINARY:
            await session.feed(np.frombuffer(msg.data, dtype=np.float32).copy())
        elif msg.type == WSMsgType.TEXT and msg.data.startswith("{"):
            cmd = json.loads(msg.data)
            if cmd.get("type") == "gate":  # live-adjustable gate gap (dB below foreground), applies to new words
                session.gate.gap = max(0.0, min(80.0, float(cmd["gap"])))
        elif msg.type == WSMsgType.TEXT and msg.data == "stop":
            await session.finish()
            session.save_dir = None  # saved once
    if session.save_dir:  # connection closed without "stop"
        session.save()
    return ws


async def info(request):
    """Page load: is a voice primed (-> the 'Only me' toggle exists) and does the page open in only-me mode?"""
    return web.json_response({"me": request.app["me_info"], "only_me": bool(request.app["only_me"] and request.app["me_info"])})


async def index(_):
    return web.FileResponse(HERE / "static" / "index.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--preset", default="low", choices=["low", "very_low", "ultra_low"])
    ap.add_argument("--turns", default=None, choices=["off", "pause", "kuroko"],
                    help="turn-taking signal (default: pause if models/silero_vad.onnx exists, else off): off = none; pause = VAD + timing rules (flush at pauses, turn paragraphs, "
                         "quiet turn-start words); kuroko = pause + Kuroko model (claim), backchannel marks, suspicious-change flags "
                         "(needs models/*.onnx, see README)")
    ap.add_argument("--flush", nargs="?", type=float, const=0.5, default=None, metavar="PAUSE_S",
                    help="commit pending words when the room has been silent for PAUSE_S (default 0.5 s if given); text appears "
                         "~0.2 s sooner (median); see docs/live-lanes.md for the text-quality check. Needs --turns != off")
    ap.add_argument("--asr", default="ultra", help="speech-to-text model: ultra (default) | v3 | any mlx-audio Parakeet repo id")
    ap.add_argument("--prime", action="append", default=[], metavar="NAME=clip.wav",
                    help="voice priming (opt-in, repeatable): a 16 kHz mono WAV of ONE person plus the name it stands for. Each session feeds the "
                         "clips through the diarizer first, so that person's lane is named from the start. OWN voice only (biometric data)")
    ap.add_argument("--prime-dir", metavar="DIR", help="like --prime for every *.wav in DIR (name from the matching .json {\"name\": ...}, "
                    "else the file stem; build the pair with enroll.py). Default: none")
    ap.add_argument("--only-me", nargs="?", const="", default=None, metavar="NAME",
                    help="dictation view: the page opens showing ONLY the primed own voice's words (one text column; other voices, TV and background are hidden, "
                         "the full pipeline still runs and the page toggle 'Only me' switches back). Needs --prime/--prime-dir. NAME picks one primed voice (default: the first)")
    ap.add_argument("--only-me-no-fills", action="store_true",
                    help="only-me: strict, words the neighbour rule attached to my slot (no speaker under them) do not count as mine")
    ap.add_argument("--save-audio", metavar="DIR", help="opt-in: save each session's audio + words (private) to DIR")
    args = ap.parse_args()
    # Track A2: live mode takes the shared lock before any model/executor work and
    # holds it for the process lifetime (replay mode takes an exclusive lock; a busy
    # lock means stop the other mode). See replay_lock.py and TRACK-A2-A3.md.
    import replay_lock
    lock_fd = replay_lock.acquire_shared()
    import atexit
    atexit.register(lambda: os.close(lock_fd))
    if args.only_me is not None and not (args.prime or args.prime_dir):  # before loading any model
        raise SystemExit("--only-me needs a primed voice (--prime NAME=clip.wav or --prime-dir DIR, see README)")
    app = web.Application()
    app["save_dir"] = args.save_audio
    import turn_core  # noqa: F401  (pure logic, always importable)
    need = {"off": [], "pause": ["silero_vad.onnx"], "kuroko": ["silero_vad.onnx", "kuroko-stream.onnx"]}
    models_dir = HERE / "models"
    if args.turns is None:  # default: pause when its small model is there, otherwise the previous behaviour
        args.turns = "pause" if all((models_dir / f).exists() for f in need["pause"]) else "off"
        if args.turns == "off":
            print("note: models/silero_vad.onnx missing -> running with --turns off (see README to enable)", flush=True)
    for f in need[args.turns]:
        if not (models_dir / f).exists():
            raise SystemExit(f"missing models/{f} (see README); or run with --turns off")
    app["turns"] = args.turns
    app["flush"] = args.flush if args.turns != "off" else None
    app["models"] = WORKER.submit(Models, args.preset, args.asr).result()  # load on the MLX worker thread
    try:
        app["primes"] = vc.load_voices(args.prime, args.prime_dir)
    except (ValueError, OSError, AssertionError) as e:
        raise SystemExit(f"voice priming: {e}")
    app["only_me"], app["me_fills"] = args.only_me is not None, not args.only_me_no_fills
    app["me_name"] = args.only_me or None
    app["me_info"] = None
    if args.only_me is not None and not app["primes"]:
        raise SystemExit("--only-me needs a primed voice (--prime NAME=clip.wav or --prime-dir DIR, see README)")
    if app["me_name"] and app["me_name"] not in [n for n, _ in app["primes"]]:
        raise SystemExit(f"--only-me {app['me_name']}: not one of the primed voices ({', '.join(n for n, _ in app['primes'])})")
    if app["primes"]:  # refuse to start if the clips do not each get their own slot (a wrong name is worse than none)
        try:
            pr = WORKER.submit(prime_diarizer, app["models"], app["primes"]).result()
        except PrimeError as e:
            raise SystemExit(str(e))
        try:
            for line in describe_primes(pr, app["primes"]):
                print(line, flush=True)
        except PrimeError as e:
            raise SystemExit(str(e))
        me = om.resolve_me(dict(pr.slot_to_name), app["me_name"])   # the same choice every session makes (Session.me); the page only needs the name
        app["me_info"] = {"name": me[1]}
        print(f"only-me voice: {me[1]} (slot {me[0]}); page opens in {'only-me' if app['only_me'] else 'all-lanes'} view", flush=True)
    app.router.add_get("/", index)
    app.router.add_get("/info", info)
    app.router.add_get("/ws", ws_handler)
    print(f"ready: http://127.0.0.1:{args.port}  (asr {app['models'].asr_id}, preset {args.preset}, turns {args.turns}, flush {args.flush})", flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
