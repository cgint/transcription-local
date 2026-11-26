# Draft: comment for Hex issue #1137 (speakers on one microphone)

Status: **posted 2026-11-18** (user-approved): https://github.com/anomalyco/hex/issues/1137#issuecomment-6987890544
Screenshot hosted in a public gist: https://gist.github.com/cgint/abe63f95964b9d3140773ffdc28f1f2d
The posted text added a short greeting and the image line; otherwise it equals the text below.
Target: https://github.com/anomalyco/hex/issues/1137 (also relevant: #1045, #1261).
Attachment: an anonymised screenshot. Generic speaker names, transcript text blurred. Private file:
`transcripts/demo/anon-630-720/hex-issue-screenshot.png`.
Audience: Hex maintainers. They know the models and Hex's architecture (You/Them tracks, transcribe.cpp),
but not our project. So it leads with what it means for Hex, gives the cost and the open points, and leaves
out our tooling details.

---

**TL;DR:** splitting the `You` track into individual speakers works well locally with NVIDIA's
Nemotron-3-Diarization. We tested it on a real 91-minute, 3-person meeting and in a live two-person test.
Numbers below, in case they help with #1137 / #1045.

**How it could fit Hex:**
1. **Diarize each track separately.**
   - The microphone covers #1137: several people at one Mac.
   - The system track covers #1045: several remote people, or a whole meeting room on the other end.
   - The tracks already separate local from remote, so the two runs never need to be matched.
2. **Give each word or entry the speaker with the most time overlap in its own track.** This needs word or
   entry timestamps from the transcriber.
3. **Labels:** `You 1`, `You 2`, … and `Them 1`, `Them 2`, … No call-app or contact data is needed.

**Not tested:** the system track (call audio). We only tested microphone recordings.

This can run after the meeting. A streaming mode also exists for live labels.

**Model:** `nvidia/Nemotron-3-Diarization`.
- Sortformer-based, about 100M parameters, licence OpenMDW-1.1.
- Offline and streaming modes. The streaming labels lag about 1 s at the "low" latency setting.
- We ran it through MLX (mlx-audio) on an M4 Max. **We have not checked whether it can run in transcribe.cpp.**
  That is probably the main question for Hex.

**Results (91-min meeting recorded with one microphone, a smartphone; 3 speakers; German/English):**

| | Result |
|---|---|
| Offline, whole meeting | about 40 s, about 1.4 GB peak memory |
| Listening check, 12 clips at speaker changes | 12/12 correct, including overlapping speech |
| Live (streaming), compared with the offline labels | the same speaker for 97–98 % of words |
| Live test, two people at one Mac (built-in microphone) | correct apart from one quiet word at the start of a turn |

**Pitfalls we hit (each fixed with a small rule):**
- **Short clips:** with little audio the model may not have learned a voice yet and labels it as a new
  speaker. Diarizing with a few minutes of surrounding audio fixed it.
- **Parakeet word timestamps:** word *end* times run into the following pause. Attributing by the word
  *start* was more accurate.
- **Overlap:** if two speakers cover a word equally, keeping the previous speaker avoids one-word turns.
- **Background speech:** speech from the next room gets transcribed. Comparing each word's loudness with
  the room's own speakers filtered most of it out.

The screenshot shows an offline playback page: one bar row per speaker, overlap as parallel bars, words in
the speaker's colour. Transcript text is blurred for privacy.

**Also not tested:** Hex's echo suppression together with diarization, more than 3 speakers, and
recordings other than ours.

Happy to share a more detailed design sketch if useful.
