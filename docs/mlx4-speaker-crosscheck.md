# MLX 4-bit meeting transcript: first speaker cross-check

**Conclusion:** The selected MLX transcript and the BF16 output agree on many aligned words' speaker labels, but text and speaker partitions differ in some intervals. There is no human-labelled ground truth. This is a model-to-model consistency check, **not speaker accuracy**; it does not establish which model is right.

- Recording: `sample-meeting.m4a` (91 min 37 sec).
- MLX transcript: [`transcripts/test-ot-mlx4-meeting-combined-validated-91m.md`](../transcripts/test-ot-mlx4-meeting-combined-validated-91m.md).
- BF16 comparison: [`transcripts/test-ot-meeting-nemotron30b-bf16-speakers-adaptive-combined.md`](../transcripts/test-ot-meeting-nemotron30b-bf16-speakers-adaptive-combined.md).

## Results

An independent subagent first checked selected intervals and found disagreement. A separate reproducible scan then checked **all 25 selected MLX leaves**, comparing each with the BF16 five-minute window containing it:

- **12,785 of 15,217 normalized MLX word tokens** aligned exactly with words in BF16 (84.0%). The remaining MLX words were not scored for speaker agreement; this is not a transcription accuracy score.
- Of the aligned words, **11,700 / 12,785 (91.5%)** had the same speaker partition after choosing the best one-to-one label mapping independently for each MLX leaf. This is an optimistic, in-sample agreement figure, not accuracy or a cross-chunk identity measure. Those 11,700 agreements represent **76.9% of all 15,217 MLX tokens**; the other tokens include both disagreements and unaligned words whose speaker agreement is unknown. Related models can make shared errors.
- Individual leaves vary: at **00:00–05:00**, agreement was **672 / 798 (84.2%)**; at **85:00–90:00**, **531 / 728 (72.9%)**. Both are useful audio-listening targets. Exact speaker-change times are not available in these transcripts.
- The repetition-penalty recovery segment **76:15–76:52.5** had **48 / 52 (92.3%)** matched-word agreement, but only **52 / 117 (44.4%)** MLX tokens aligned to BF16; the rest were not scored. Treat that figure as weak evidence.
- As a second consistency check, six fully contained leaves from **32:30–60:00** were matched against the same MLX checkpoint's separate 30.5-minute contiguous output. **3,585 / 3,674 (97.6%)** aligned words agreed after per-leaf remapping; **3,674 / 4,331 (84.8%)** candidate words aligned. This is the same model and not independent truth.

These figures are optimistic: mappings are chosen on the same words being scored; short leaves can overfit, and exact textual alignment can mispair repeated words. BF16 parent windows are reused for recovery sub-leaves, so their reference words must not be added as independent coverage. Some discrepancies may reflect omitted, inserted, or reordered words as well as speaker decisions. No claims about a particular person's identity or about diarization error rate can be made from this test.

## How to check yourself

Listen to the recording at **00:00–05:00**, **76:15–76:52.5**, and **85:00–90:00**, comparing with the correspondingly headed sections of the MLX transcript. Speaker tags are scoped to a leaf and cannot be assumed to identify the same person across leaf boundaries. For a proper accuracy measurement, create independent human speaker-turn labels from audio, then match transcript words/timing to those labels; no such reference is available here.

## Reproduce

Run locally from the repository root (no transcript text is printed):

```sh
uv run --project project/scratch/mlx4-meeting-20261114 python project/scratch/mlx4-meeting-20261114/speaker_crosscheck.py
uv run --project project/scratch/mlx4-meeting-20261114 python -m pytest project/scratch/mlx4-meeting-20261114/test_speaker_crosscheck.py -q -p no:cacheprovider
```

The script uses casefolded Unicode alphanumeric tokens and `difflib.SequenceMatcher(autojunk=False)` on each selected MLX leaf against its BF16 parent. It counts matched words carrying tags on both sides, and exhaustively selects a one-to-one mapping of speaker labels per leaf. Within-model comparison aligns the whole contiguous output against each contained leaf separately. The stats include per-leaf mappings, confusion counts and denominators; they contain no transcript text.
