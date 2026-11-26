import random
import combine as c


def test_norm_drops_fillers_punct_case():
    assert c.norm_tokens("Ähm, das IST gut. Äh ja!") == ["das", "ist", "gut", "ja"]


def test_parse_tagged_assigns_labels_and_strips_tags():
    text = "## [0–300 s] (1/2)\n\n<spk:L1:0> Hallo du. <spk:L1:1> Ja hallo\n\n## [300–600 s] (2/2)\n\n<spk:L2:0> weiter so"
    toks, labs = c.parse_tagged(text)
    assert toks == ["hallo", "du", "ja", "hallo", "weiter", "so"]
    assert labs == ["L1:0", "L1:0", "L1:1", "L1:1", "L2:0", "L2:0"]


def test_transfer_identity():
    src = "a b c d e f".split()
    labs = ["x", "x", "y", "y", "z", "z"]
    out, direct = c.transfer(src, labs, src)
    assert out == labs and all(direct)


def test_transfer_with_insert_delete_substitute():
    src = ["a", "b", "c", "d", "e"]
    labs = ["x", "x", "y", "y", "y"]
    tgt = ["a", "B", "q", "c", "e"]  # b->B sub, q insert, d deleted
    out, direct = c.transfer(src, labs, tgt)
    assert out == ["x", "x", "x", "y", "y"]
    assert sum(direct) == 4 and direct[0] and direct[3] and direct[4]


def test_transfer_synthetic_recovery_rate():
    rnd = random.Random(1)
    vocab = [f"w{i}" for i in range(300)]
    src, labs, spk = [], [], 0
    for turn in range(200):
        spk = (spk + rnd.randint(1, 2)) % 3
        for _ in range(rnd.randint(3, 25)):
            src.append(rnd.choice(vocab)); labs.append(f"L:{spk}")
    tgt, truth = [], []
    for w, l in zip(src, labs):
        r = rnd.random()
        if r < 0.08:
            continue  # deletion
        if r < 0.20:
            w = w + "_x"  # substitution
        tgt.append(w); truth.append(l)
        if rnd.random() < 0.05:
            tgt.append("ins"); truth.append(l)
    out, _ = c.transfer(src, labs, tgt)
    acc = sum(a == b for a, b in zip(out, truth)) / len(truth)
    assert acc >= 0.97, acc


def test_wer_counts():
    s, d, i, n = c.wer_counts(["a", "x", "c", "e"], ["a", "b", "c", "d"])  # hyp, ref
    assert (s + d + i, n) == (2, 4)


def test_block_errors_sum_equals_total():
    hyp = "a b x d e f g".split(); ref = "a b c d e g h i".split()
    s, d, i, n = c.wer_counts(hyp, ref)
    blocks = c.block_errors(hyp, ref, nblocks=3)
    assert sum(e for e, _ in blocks) == s + d + i
    assert sum(r for _, r in blocks) == n


def test_bootstrap_ci_deterministic():
    ba = [(5, 100)] * 10; bb = [(3, 100)] * 10
    lo, hi = c.bootstrap_diff_ci(ba, bb, n=500, seed=1)
    assert abs(lo - 0.02) < 1e-9 and abs(hi - 0.02) < 1e-9


def test_leaf_monotonic():
    assert c.leaf_monotonic(["L1:0", "L1:1", "L2:0"], ["L1", "L2"])
    assert not c.leaf_monotonic(["L1:0", "L2:0", "L1:1"], ["L1", "L2"])


def test_keep_fillers_option():
    assert c.norm_tokens("äh ja", drop=set()) == ["äh", "ja"]
