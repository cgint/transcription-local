import os
"""Independent B1 evaluation. Never print or persist meeting transcript content."""
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[3]
A_PATH = ROOT / 'transcripts/test-ot-mlx4-meeting-combined-validated-91m.md'
B_PATH = ROOT / 'transcripts/sample-meeting_transcript.md'
R_PATH = Path(os.environ.get('GEMINI_REF', 'transcripts/gemini-reference.md'))
FILLERS = frozenset({'äh', 'ähm', 'ähh', 'öh', 'öhm', 'hm', 'hmm', 'mhm', 'mh'})
TAG = re.compile(r'<spk:([^>]+)>')
PART = re.compile(r'---\s*part\s*\d+\s*---', re.I)
WORD = re.compile(r'\w+', re.UNICODE)


def body_lines(text):
    for line in text.splitlines():
        if re.match(r'^\s*#{1,6}(?:\s|$)', line):
            continue
        if re.match(r'^\s*-\s+[^:]{1,60}:', line):
            continue
        yield PART.sub(' ', line)


def words_of(text):
    return [word for word in WORD.findall(text.casefold()) if word not in FILLERS]


def normalize(text):
    return words_of(TAG.sub(' ', '\n'.join(body_lines(text))))


def parse_mlx(text):
    words, labels, leaves = [], [], []
    current = None
    for line in body_lines(text):
        last = 0
        for match in TAG.finditer(line):
            prior = words_of(line[last:match.start()])
            if prior and current is None:
                raise ValueError('MLX contains words before first speaker tag')
            words.extend(prior)
            labels.extend([current] * len(prior))
            current = match.group(1)
            if ':' not in current:
                raise ValueError('MLX speaker tags must be leaf namespaced')
            leaf = current.rsplit(':', 1)[0]
            if not leaves or leaves[-1] != leaf:
                leaves.append(leaf)
            last = match.end()
        tail = words_of(line[last:])
        if tail and current is None:
            raise ValueError('MLX contains words before first speaker tag')
        words.extend(tail)
        labels.extend([current] * len(tail))
    if len(set(leaves)) != len(leaves):
        raise ValueError('A leaf reappears after a later leaf')
    return words, labels, leaves


def mapping(source, target):
    """Optimal edit alignment; equal and replacement positions pair 1:1."""
    ops = Levenshtein.opcodes(source, target)
    pairs = []
    for op in ops:
        if op.tag in ('equal', 'replace'):
            if op.src_end - op.src_start != op.dest_end - op.dest_start:
                raise AssertionError('unexpected unequal replace block')
            pairs.extend((op.src_start + k, op.dest_start + k, op.tag)
                         for k in range(op.src_end - op.src_start))
    return pairs, ops


def fill_nearest(values):
    out = list(values)
    present = [i for i, label in enumerate(values) if label is not None]
    if not present and values:
        raise ValueError('cannot fill labels without any aligned words')
    for i, label in enumerate(values):
        if label is not None:
            continue
        j = bisect_left(present, i)
        left = present[j - 1] if j else None
        right = present[j] if j < len(present) else None
        pick = right if left is None else left if right is None or i - left <= right - i else right
        out[i] = values[pick]
    return out


@dataclass
class Transfer:
    labels: list
    direct: list
    exact: list
    roundtrip_agree: int
    roundtrip_total: int
    reverse_exact_agree: int
    reverse_exact_total: int


def transfer(source, source_labels, target):
    if len(source) != len(source_labels) or any(x is None for x in source_labels):
        raise ValueError('source labels must cover source words')
    pairs, _ = mapping(source, target)
    projected = [None] * len(target)
    direct = [False] * len(target)
    exact = [False] * len(target)
    for i, j, kind in pairs:
        projected[j] = source_labels[i]
        direct[j] = True
        exact[j] = kind == 'equal'
    assigned = fill_nearest(projected)
    # Recompute in the reverse orientation. Directly mapped words remain
    # correlated with the forward projection; deletion/gap losses are visible.
    reverse_pairs, _ = mapping(target, source)
    recovered = [None] * len(source)
    reverse_exact_agree = reverse_exact_total = 0
    for i, j, kind in reverse_pairs:
        recovered[j] = assigned[i]
        if kind == 'equal':
            reverse_exact_total += 1
            reverse_exact_agree += assigned[i] == source_labels[j]
    recovered = fill_nearest(recovered)
    return Transfer(assigned, direct, exact,
                    sum(a == b for a, b in zip(recovered, source_labels)), len(source),
                    reverse_exact_agree, reverse_exact_total)


def wer_alignment(ref, hyp):
    if not ref:
        raise ValueError('empty reference')
    ops = Levenshtein.opcodes(ref, hyp)
    counts = Counter()
    for op in ops:
        if op.tag == 'replace':
            assert op.src_end - op.src_start == op.dest_end - op.dest_start
            counts['S'] += op.src_end - op.src_start
        elif op.tag == 'delete':
            counts['D'] += op.src_end - op.src_start
        elif op.tag == 'insert':
            counts['I'] += op.dest_end - op.dest_start
    errors = sum(counts.values())
    return {'reference_words': len(ref), 'hypothesis_words': len(hyp),
            'S': counts['S'], 'D': counts['D'], 'I': counts['I'],
            'errors': errors, 'wer': errors / len(ref)}, ops


def blocks_for_alignment(ref, hyp, ops, nblocks):
    if len(ref) < nblocks:
        raise ValueError('not enough reference words for nonempty blocks')
    q, rem = divmod(len(ref), nblocks)
    sizes = [q + (i < rem) for i in range(nblocks)]
    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + size)
    blocks = [{'reference_words': n, 'S': 0, 'D': 0, 'I': 0, 'errors': 0} for n in sizes]
    def block_of(i):
        return min(nblocks - 1, bisect_right(starts, i) - 1)
    for op in ops:
        if op.tag in ('replace', 'delete'):
            field = 'S' if op.tag == 'replace' else 'D'
            for i in range(op.src_start, op.src_end):
                blocks[block_of(i)][field] += 1
        elif op.tag == 'insert':
            # Assign insertion to preceding reference word; prefix -> first.
            i = max(op.src_start - 1, 0)
            blocks[block_of(i)]['I'] += op.dest_end - op.dest_start
    for block in blocks:
        block['errors'] = block['S'] + block['D'] + block['I']
    return blocks


def bootstrap_ci(a, b, n=10000, seed=20261116):
    if len(a) != len(b) or any(x['reference_words'] != y['reference_words'] for x, y in zip(a, b)):
        raise ValueError('paired blocks must share reference sizes')
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        idxs = [rng.randrange(len(a)) for _ in a]
        denom = sum(a[i]['reference_words'] for i in idxs)
        values.append(sum(a[i]['errors'] - b[i]['errors'] for i in idxs) / denom)
    values.sort()
    def percentile(p):
        index = (len(values) - 1) * p
        lo = int(index)
        frac = index - lo
        return values[lo] * (1 - frac) + values[min(lo + 1, len(values) - 1)] * frac
    return percentile(0.025), percentile(0.975)


def leaf_monotonic(labels):
    seen = set()
    last = None
    for label in labels:
        leaf = label.rsplit(':', 1)[0]
        if leaf != last:
            if leaf in seen:
                return False
            seen.add(leaf)
            last = leaf
    return True


def turn_count(labels):
    return sum(a != b for a, b in zip(labels, labels[1:]))


def main():
    a, a_labels, leaves = parse_mlx(A_PATH.read_text(encoding='utf-8'))
    b = normalize(B_PATH.read_text(encoding='utf-8'))
    ref = normalize(R_PATH.read_text(encoding='utf-8'))
    a_wer, a_ops = wer_alignment(ref, a)
    b_wer, b_ops = wer_alignment(ref, b)
    a_blocks = blocks_for_alignment(ref, a, a_ops, 50)
    b_blocks = blocks_for_alignment(ref, b, b_ops, 50)
    for metric, blocks in ((a_wer, a_blocks), (b_wer, b_blocks)):
        for key in ('reference_words', 'S', 'D', 'I', 'errors'):
            assert sum(block[key] for block in blocks) == metric[key]
    ci = bootstrap_ci(a_blocks, b_blocks)
    x = transfer(a, a_labels, b)
    result = {
        'normalization': 'casefold, Unicode regex \\w+, specified filler removal, structural lines and tags removed',
        'alignment': 'rapidfuzz 3.14.6 global Levenshtein; exact and substitution aligned pairs direct; nearest gap-fill, tie left',
        'bootstrap': '50 contiguous equal-as-possible reference blocks; insertions assigned preceding ref word (prefix first); 10000 paired random.Random draws seed 20261116, interpolated 2.5/97.5 percentiles',
        'word_outcome_A_vs_Gemini': a_wer, 'word_outcome_B_vs_Gemini': b_wer,
        'wer_delta_A_minus_B': a_wer['wer'] - b_wer['wer'], 'wer_delta_ci95': ci,
        'speaker_transfer': {'A_words': len(a), 'B_words': len(b), 'A_leaves': len(leaves),
            'direct_words': sum(x.direct), 'direct_coverage': sum(x.direct) / len(b),
            'exact_match_direct_words': sum(x.exact), 'exact_match_coverage': sum(x.exact) / len(b),
            'substitution_direct_words': sum(x.direct) - sum(x.exact),
            'gap_filled_words': len(b) - sum(x.direct),
            'roundtrip_agree': x.roundtrip_agree, 'roundtrip_total': x.roundtrip_total,
            'roundtrip_agreement': x.roundtrip_agree / x.roundtrip_total,
            'reverse_exact_agree': x.reverse_exact_agree, 'reverse_exact_total': x.reverse_exact_total,
            'leaf_order_monotonic': leaf_monotonic(x.labels),
            'A_speaker_changes': turn_count(a_labels), 'B_speaker_changes': turn_count(x.labels),
            'A_speaker_runs': turn_count(a_labels) + bool(a_labels),
            'B_speaker_runs': turn_count(x.labels) + bool(x.labels)},
        'undetermined': ['Gemini is not human ground truth; WER is disagreement with reference',
            'Speaker correctness and cross-leaf identity are not evaluated',
            'Direct substitution and gap-fill policies, alignment tie-breaks, bootstrap insertion attribution and percentile convention are underspecified in the spec',
            'Round-trip is correlated with forward projection and not independent speaker validation'],
    }
    output = Path(__file__).with_name('results.json')
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
