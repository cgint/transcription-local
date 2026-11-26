"""Rumble-2-Flash runners: mlx-audio (remapped weights) and Transformers (MPS). Private audio stays in transcripts/.

Prompt = Reson8 chat template: <|im_start|>system\n<digits|nodigits><filler|nofiller><verbatim|noverbatim><|im_end|>\n
<|im_start|>user\n<|audio_start|><|audio_pad|>*N<|audio_end|><|im_end|>\n<|im_start|>assistant\n[language X<asr_text>]
"""
import resource
import time

import numpy as np

SR = 16000


def ctl(digits=True, filler=False, verbatim=True):
    return ("<digits>" if digits else "<nodigits>") + ("<filler>" if filler else "<nofiller>") + \
        ("<verbatim>" if verbatim else "<noverbatim>")


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # bytes on macOS


def parse(text):
    """'language German<asr_text>foo' -> ('German', 'foo'); forced-language output has no prefix."""
    if "<asr_text>" in text and text.startswith("language "):
        i = text.find("<asr_text>")
        return text[len("language "):i].strip(), text[i + len("<asr_text>"):].strip()
    return None, text.strip()


def split_chunks(wav, chunk_s=30.0, search_s=2.0):
    """Cut every ~chunk_s at the quietest 100 ms window within +-search_s (no word cut mid-air). Returns [(t0, t1)]."""
    n = len(wav)
    win = SR // 10
    cuts = [0]
    while n - cuts[-1] > (chunk_s + search_s) * SR:
        c = cuts[-1] + int(chunk_s * SR)
        lo, hi = c - int(search_s * SR), c + int(search_s * SR)
        seg = wav[lo:hi]
        k = (len(seg) // win) * win
        rms = np.sqrt((seg[:k].reshape(-1, win) ** 2).mean(1))
        cuts.append(lo + int(np.argmin(rms)) * win + win // 2)
    cuts.append(n)
    return [(a / SR, b / SR) for a, b in zip(cuts[:-1], cuts[1:])]


class MlxRumble:
    name = "mlx-audio"

    def __init__(self, path):
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model
        t = time.time()
        self.m = load_model(path)
        self.mx = mx
        self.load_s = time.time() - t
        self.opts = dict(digits=True, filler=False, verbatim=True)
        inner = self.m._model
        tok = inner._tokenizer

        def build_prompt(num_audio_tokens, language=None, system_prompt=None):
            lang = f"language {language}<asr_text>" if language else ""
            p = (f"<|im_start|>system\n{ctl(**self.opts)}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
                 f"{'<|audio_pad|>' * num_audio_tokens}<|audio_end|><|im_end|>\n<|im_start|>assistant\n{lang}")
            return mx.array(tok.encode(p, return_tensors="np"))
        inner._build_prompt = build_prompt

    def prompt_ids(self, n_audio, language=None):
        return self.m._model._build_prompt(n_audio, language)[0].tolist()

    def transcribe(self, wav, language=None, max_tokens=1024, **opts):
        self.opts = dict(digits=True, filler=False, verbatim=True) | opts
        r = self.m.generate(self.mx.array(wav), language=language, max_tokens=max_tokens)
        lang, text = parse(r.text)
        if lang is None and language is None:   # mlx-audio strips the 'language X<asr_text>' prefix itself and reports it in r.language
            rl = getattr(r, "language", None)
            lang = rl[0] if isinstance(rl, list) and rl else rl
        return lang, text, getattr(r, "generation_tokens", None)


class TorchRumble:
    name = "transformers-mps"

    def __init__(self, path, device="mps", dtype="bfloat16"):
        import torch
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        t = time.time()
        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForMultimodalLM.from_pretrained(path, dtype=getattr(torch, dtype)).to(device).eval()
        self.load_s = time.time() - t

    def transcribe(self, wav, language=None, max_tokens=1024, **opts):
        torch = self.torch
        inp = self.proc.apply_transcription_request(audio=wav, language=language, **opts).to(self.device, dtype=self.model.dtype)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
        gen = out[:, inp["input_ids"].shape[-1]:]
        raw = self.proc.decode(gen, skip_special_tokens=True)[0] if language is None else self.proc.decode(gen, return_format="transcription_only")[0]
        lang, text = parse(raw)
        return lang, text, gen.shape[-1]
