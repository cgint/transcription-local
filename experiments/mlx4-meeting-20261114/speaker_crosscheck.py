"""Compare existing speaker-tagged output; print counts, never transcript text."""
import difflib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
T = ROOT / 'transcripts'
S = Path(__file__).resolve().parent
TAG_OR_WORD = re.compile(r'<spk:(\d+)>|[^\W_]+', re.UNICODE)


def tokens(path):
    text = path.read_text()
    if '\n---\n' not in text:
        raise ValueError(f'no body separator: {path.name}')
    words, speakers = [], []
    speaker = None
    for match in TAG_OR_WORD.finditer(text.split('\n---\n', 1)[1]):
        if match.group(1) is not None:
            speaker = int(match.group(1))
        else:
            words.append(match.group().casefold())
            speakers.append(speaker)
    return words, speakers


def concordance(reference, candidate):
    rw, rs = reference
    cw, cs = candidate
    blocks = difflib.SequenceMatcher(None, rw, cw, autojunk=False).get_matching_blocks()
    counts = Counter()
    matched = untagged = 0
    for block in blocks:
        for k in range(block.size):
            matched += 1
            a, b = rs[block.a + k], cs[block.b + k]
            if a is None or b is None:
                untagged += 1
            else:
                counts[(a, b)] += 1
    left = sorted({a for a, b in counts})
    right = sorted({b for a, b in counts})
    n = max(len(left), len(right))
    pad_l = left + [None] * (n - len(left))
    pad_r = right + [None] * (n - len(right))
    best = max((sum(counts.get((a, b), 0) for a, b in zip(pad_l, perm) if a is not None and b is not None),
                tuple(-1 if x is None else x for x in perm))
               for perm in set(itertools.permutations(pad_r))) if n else (0, ())
    return {'ref_words': len(rw), 'candidate_words': len(cw), 'matched_words': matched,
            'tagged_matched_words': matched - untagged, 'untagged_matched_words': untagged,
            'best_agree': best[0], 'mapping_ref_to_candidate': list(zip(pad_l, best[1])),
            'confusion': [[a, b, count] for (a, b), count in sorted(counts.items())]}


def main():
    manifest = json.loads((S / 'coverage-manifest.json').read_text())
    leaves = [s for e in manifest for s in (e.get('subs') or [e])]
    part2 = tokens(T / 'test-ot-mlx4-meeting-pcm-part2-30m.md')
    rows = []
    for leaf in leaves:
        start, end = leaf['start_s'], leaf['end_s']
        candidate = tokens(T / (leaf['label'] + '.md'))
        base_start = int(start // 300) * 300
        a, b = base_start * 16000, min((base_start + 300) * 16000, 87956139)
        bf = T / f'test-ot-meeting-nemotron30b-bf16-speakers-adaptive-a{a}-b{b}.md'
        row = {'start_s': start, 'end_s': leaf.get('actual_end_s', end), 'label': leaf['label']}
        if bf.exists():
            row['bf16'] = concordance(tokens(bf), candidate)
        if start >= 1832.4195625 and end <= 3664.839125:
            row['contiguous_mlx'] = concordance(part2, candidate)
        rows.append(row)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
