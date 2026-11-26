"""Independent stats-only audit of actual selected MLX outputs."""
import json
import re
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
T = ROOT / 'transcripts'
manifest = json.loads((HERE / 'coverage-manifest.json').read_text())
leaves = [s for e in manifest for s in (e.get('subs') or [e])]
leaves.sort(key=lambda x: x['start_s'])
combined = (T / 'test-ot-mlx4-meeting-combined-validated-91m.md').read_text()
assert len(leaves) == 25
assert not re.search(r'<spk:\d+>', combined)
assert len(re.findall(r'^## \[', combined, re.M)) == len(leaves)
cursor = 0
spoken = tags = penalties = 0
for leaf in leaves:
    label = leaf['label']
    meta = json.loads((T / f'{label}-meta.json').read_text())
    assert meta['status'] == 'completed' and meta['finish'] == 'eos'
    assert not meta.get('rep_stop_requested')
    assert not meta['loop_stats']['loop_detected']
    obs = meta['observed_eos']
    assert obs['eos_terminated'] is True
    assert obs['n_non_eos'] == meta['n_generated_tokens']
    assert obs['eos_token_id'] == 11
    assert meta['device'] == 'Device(gpu, 0)'
    assert meta['start_s'] == leaf['start_s']
    assert meta['end_s'] == leaf['end_s']
    a = round(leaf['start_s'] * 16000)
    b = round(leaf.get('actual_end_s', leaf['end_s']) * 16000)
    assert a == cursor and b > a, (label, a, b, cursor)
    cursor = b
    text = (T / f'{label}.md').read_text()
    assert '\n---\n' in text
    body = text.split('\n---\n', 1)[1].strip()
    found = re.findall(r'<spk:(\d+)>', body)
    assert found and body
    expected = re.sub(r'<spk:(\d+)>', lambda m: f'<spk:{label}:{m[1]}>', body)
    assert expected in combined, label
    spoken += len(re.sub(r'<spk:\d+>', ' ', body).split())
    tags += len(found)
    if leaf.get('rp'):
        assert leaf['rp'] == meta['repetition_penalty'] == 1.1
        penalties += 1
assert cursor == 87956139
assert penalties == 1
last_wav = T / 'mlx4-slices/mlx4--a86400000-b87956800.wav'
with wave.open(str(last_wav)) as wav:
    assert wav.getnframes() == 1556139
print(json.dumps({'selected_leaves': len(leaves), 'timeline_samples': cursor,
                  'timeline_seconds': cursor / 16000, 'gap_samples': 0,
                  'words_excluding_tags': spoken, 'speaker_tags': tags,
                  'penalty_adjusted_leaves': penalties,
                  'all_eos_gpu_no_detected_loops': True,
                  'all_bodies_preserved_namespaced': True,
                  'decode_paths': 'mixed; not a canonical PCM equivalence proof'}))
