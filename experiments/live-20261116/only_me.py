"""Only-me view for dictation (pure logic): which words are the primed own voice's, and their text.

One pipeline, two outputs: the server labels every word as usual and flags `me`; the page / `sim_client.py --only-me`
only show the flagged words. Rules and results: docs/live-lanes.md ("Only-me switch (dictation)").
"""

BACKGROUND = -1   # same as server.BACKGROUND (words the diarizer attributes to nobody)
PARA_GAP_S = 2.0  # --turns off: no turn signal, so a pause of this length between two of my words starts a paragraph


def resolve_me(primed, name=None):
    """(slot, name) of the primed voice that counts as "me": NAME if given, else the lowest slot. None if nothing is primed.
    ValueError if NAME is not one of the primed voices."""
    if not primed:
        return None
    if name is None:
        slot = min(primed)
        return slot, primed[slot]
    for slot, n in sorted(primed.items()):
        if n == name:
            return slot, n
    raise ValueError(f"only-me voice {name!r} is not primed (primed: {', '.join(sorted(primed.values()))})")


def mine(spk, filled, slot, fills=True):
    """A word is mine iff its final label is my primed slot (background, unlabelled and other slots are not).
    `filled` = the neighbour rule attached it to the closest speaker word; with fills=False those are dropped (strict)."""
    return slot is not None and spk == slot and (fills or not filled)


def me_paragraphs(words, para_gap=PARA_GAP_S):
    """Paragraphs (lists of words) of the words flagged `me`. A paragraph starts at the first word, where `para` is true
    (a turn of mine ended in between: needs the turn signal) and, when `para` is absent (--turns off), after a pause >= para_gap."""
    paras, prev = [], None
    for w in words:
        if not w.get("me"):
            continue
        para = w.get("para")
        new = prev is None or (para if para is not None else w["s"] - prev["e"] >= para_gap)
        if new:
            paras.append([])
        paras[-1].append(w["w"])
        prev = w
    return paras


def me_text(words, para_gap=PARA_GAP_S):
    return "\n\n".join(" ".join(p) for p in me_paragraphs(words, para_gap))
