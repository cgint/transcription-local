"""Independent delivery check, metadata only; never print private text."""
import json
import re
import wave
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
transcripts = root / 'transcripts'
base = 'test-ot-meeting-nemotron30b-bf16-speakers'
latest = {}
for line in (here / 'ledger.jsonl').read_text().splitlines():
    item = json.loads(line)
    latest[item['label']] = item
entries = sorted(latest.values(), key=lambda e: e['start_s'])
assert len(entries) == 19
with wave.open(str(here / 'audio/full_16k.wav')) as wav:
    rate, frames = wav.getframerate(), wav.getnframes()
combined = (transcripts / f'{base}-adaptive-combined.md').read_text()
assert len(re.findall(r'^## \[SUCCESS\]', combined, re.M)) == len(entries)
assert not re.search(r'<spk:\d+>', combined)
assert '**GAP**' not in combined
cursor = 0
words = 0
body_words = 0
speaker_markers = 0
for item in entries:
    assert item['status'] == 'success'
    a, b = round(item['start_s'] * rate), round(item['end_s'] * rate)
    assert a == cursor and b > a, (a, b, cursor)
    cursor = b
    meta_path = item.get('meta') or str(transcripts / f"{base}-{item['label']}-meta.json")
    meta = json.loads(Path(meta_path).read_text())
    assert meta['finish'] == 'eos'
    assert not meta.get('truncated')
    assert not meta.get('loop_stats', {}).get('loop_detected', False)
    assert not meta.get('rep_monitor', {}).get('loop_detected', False)
    assert round(meta['start_s'] * rate) == a
    assert round(meta['end_s'] * rate) == b
    path = item.get('transcript') or str(transcripts / f"{base}-{item['label']}.md")
    original = Path(path).read_text()
    body = original.split('\n---\n', 1)[-1].strip()
    assert body
    expected = re.sub(r'<spk:(\d+)>', lambda m: f"<spk:{item['label']}:{m[1]}>", body)
    assert expected in combined, item['label']
    words += meta['word_count']
    body_words += len(re.sub(r'<spk:\d+>', '', body).split())
    speaker_markers += len(re.findall(r'<spk:\d+>', body))
assert cursor == frames, (cursor, frames)
print(json.dumps({'intervals': len(entries), 'samples': frames,
                  'seconds': frames / rate, 'gap_samples': 0,
                  'all_eos_no_detected_loops': True,
                  'all_bodies_preserved_namespaced': True,
                  'sum_meta_word_count': words, 'body_words_excluding_speaker_tags': body_words,
                  'speaker_tag_count': speaker_markers}))
