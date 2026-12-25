# Darts_Testvideo_9_1 regression fixture

High-resolution real footage used as the second accuracy anchor (alongside
`dart_test_clip/`). The clip itself stays at the repo root:
[`Darts_Testvideo_9_1.mp4`](../Darts_Testvideo_9_1.mp4).

[`Darts_Testvideo_9.mp4`](../Darts_Testvideo_9.mp4) is the longer source session
(1057 frames). It continues past this first turn: the player walks to the board
and pulls darts, and later throws are mixed with that motion. This `_9_1` cut is
the scored fixture because the empty board, the three landings, and the scores
`S15` `S1` `D16` are unambiguous. The long clip has no `expected.txt`.

| Property | Value |
|---|---|
| Native size | 1920×1080 |
| Frames | 246 |
| Process size | 1280×720 (`--resize 1280x720`) |
| Empty baseline | frame 5 |
| Dart landings | frames 28, 90, 153 |
| Throws | `S15` `S1` `D16` |
| Camera side | `right` (dart shafts enter from the right of the image) |

`calibration.json` is a 1280×720 homography fitted on the empty board at frame 5
and checked so the overlay rings sit on the wires. It must be used with frames
resized to 1280×720; the native 1080p size will not load this file.

The six-throw list for `dart_test_clip/test_clip.mp4` is
[`dart_test_clip/expected.txt`](../dart_test_clip/expected.txt). This clip has three throws,
listed in [`expected.txt`](expected.txt).

## Replay (expects 3/3)

```bash
python -m dart_scorer.replay Darts_Testvideo_9_1.mp4 \
    --resize 1280x720 \
    --calibration darts_testvideo_9_1/calibration.json \
    --expect darts_testvideo_9_1/expected.txt \
    --camera-side right
```

Default detector thresholds are enough once frames are resized. `--camera-side right`
is required: the default `bottom` scores the third dart as a miss because the tip
is the end of the shaft toward the right of the frame.

CI runs `tests/test_darts_testvideo.py`, which replays the same command path and
requires 3/3 on all 246 frames.

`--auto-calibrate` on this clip is only a proposal. Prefer the saved calibration
above, and check rings on a `--proof-sheet` if you refit.
