"""Check our mlx prompt == the HF processor prompt (token ids) for the option combos used."""
import sys, numpy as np
from rumble import MlxRumble
from transformers import AutoProcessor
r = MlxRumble(sys.argv[2]); proc = AutoProcessor.from_pretrained(sys.argv[1])
wav = np.zeros(16000 * 5, dtype=np.float32) + 0.01
for lang in (None, "German"):
    for opts in ({}, {"filler": True}, {"digits": False, "verbatim": False}):
        ids = proc.apply_transcription_request(audio=wav, language=lang, **opts)["input_ids"][0].tolist()
        n = ids.count(99595)
        r.opts = dict(digits=True, filler=False, verbatim=True) | opts
        mine = r.prompt_ids(n, lang)
        print(lang, opts, "n_audio", n, "identical:", mine == ids)
