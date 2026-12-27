# Webcam Dart Scorer v2.4.0

Real-time steel-tip dart scoring with one webcam, OpenCV and numpy.

## Quick start

Follow these steps in order if you are not sure where to begin.

**1. Install** (editable install plus test tools; Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -e ".[test,dev]"
```

**2. Verify** the install. `pytest` should pass, and the bundled clip replay should report **6/6**:

```bash
python -m pytest
python -m dart_scorer.replay dart_test_clip/test_clip.mp4 \
  --expect dart_test_clip/expected.txt --calibration dart_test_clip/calibration.json
```

CI also checks the high-res clip: `python -m pytest tests/test_darts_testvideo.py`.
That replay expects **3/3** (`S15 S1 D16`) with the calibration in `darts_testvideo_9_1/`.

**3. Live camera** — calibrate once on first run, then play:

```bash
python -m dart_scorer --camera 0 --width 1280 --height 720 --players Alice Bob --game 501
```

**4. Record and tune offline** — capture frames, then sweep detector flags against known scores:

```bash
python -m dart_scorer --record session.mp4
echo "T20 D16 S5 50 25 0" > expected.txt
python -m dart_scorer.replay session.mp4 --expect expected.txt --calibration calibration.json
```

See [Record and replay](#record-and-replay) for `--min-accuracy`, `--proof-sheet`, and `--resize` on high-resolution footage.

**5. Two cameras** — optional fusion for better tip depth; setup and replay flags are in [Two cameras (added in v2.3)](#two-cameras-added-in-v23).

## Setup
For development, install the project and its test/lint tools in editable mode:
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -e ".[test,dev]"
```

For a runtime-only installation from the dependency list:
```bash
python -m pip install -r requirements.txt
```

Then launch the scorer:
```bash
python -m dart_scorer --camera 0 --width 1280 --height 720 --players Alice Bob --game 501
```
On first run (or with `--recalibrate`), calibration is saved to **`calibration.json` in the
current directory** and reused on the next launch. That file is local to your machine — it is not
shipped with the repo. For the bundled sample clip, use
`dart_test_clip/calibration.json` (see [Verification](#verification)).

To run tests and lint checks in the development environment, use `python -m pytest`,
`python -m ruff check .`, and `python -m ruff format --check .`. Python 3.10+ is required.
Useful flags: `--debug`, `--recalibrate`, `--no-double-out`, `--game 301`, `--game cricket`,
`--game-state-file`, `--resume`, `--lock-exposure`, `--exposure`, `--gain`,
plus every detector setting, e.g. `--diff-threshold 25 --settle-frames 20 --tip-method lowest --camera-side left`.
Cricket and saved games are described in [Games and resume](#games-and-resume).

## Calibration
Runs automatically on first start (or `--recalibrate`, or key `c`). Click in order:
1. Bull centre  2. D20 outer wire  3. D6 outer wire  4. D3 outer wire  5. D11 outer wire

Click the point where the **outer double wire crosses the middle of that number's segment**.
On a normally hung board the 20 is at the top, the 6 at the right, the 3 at the bottom, and the 11 at the left.
If the board is rotated, click those same physical segments wherever they sit.
After 4 points the ideal board is drawn over the live video; check that the rings sit on the wires
and that the sector numbers match the physical board, then press **Enter**. With 5 points RANSAC
ignores one bad click. `u` undo, `r` reset, `q` quit.

Auto-detect labels the sector nearest the top of the image as 20. If the overlay numbers are
rotated, press `r`, click the bull, click the physical D20 outer wire, then press `a`.
The result is saved to `calibration.json` in your working directory and reused next time (not the
repo's sample under `dart_test_clip/`).

## Verification
Confirm the install and the bundled regression clip in one pass:
```bash
python -m pytest
python -m dart_scorer.replay dart_test_clip/test_clip.mp4 \
    --expect dart_test_clip/expected.txt \
    --calibration dart_test_clip/calibration.json
```
The replay command should report **6/6** accuracy. See also [`HOW_TO_USE.txt`](HOW_TO_USE.txt) for
diagnostics and UI replay on the same clip.

High-res real footage (`Darts_Testvideo_9_1.mp4`, three throws) is the second check.
Resize to 720p and use the saved 1280×720 calibration:

```bash
python -m dart_scorer.replay Darts_Testvideo_9_1.mp4 \
    --resize 1280x720 \
    --calibration darts_testvideo_9_1/calibration.json \
    --expect darts_testvideo_9_1/expected.txt \
    --camera-side right
```

That command should report **3/3**. Details are in [`darts_testvideo_9_1/README.md`](darts_testvideo_9_1/README.md).

## Controls (main window)
Keys are case-insensitive. If a camera is lost mid-game, a prompt offers `r` to retry
it (game state is preserved) or `q` to quit.

| Key | Action |
|---|---|
| `b` | capture empty-board baseline |
| `n` | next turn / player (also resets the baseline) |
| `u` | undo last dart |
| `e` | type a score override (`T20`, `D16`, `S5`, `25`, `50`, `0`/`M` for miss), Enter to apply, Esc to cancel |
| click in "Board" window | re-score last dart at that point |
| `c` | recalibrate |
| `q` | quit |

After the 3rd dart the detector waits for the darts to be pulled; once the board looks like the
turn-start baseline again it resets automatically. Press `n` to advance players.
Each accepted throw is written to `throws.csv` (timestamp, player, raw px, flat coords, ring, sector, points, label, source). Darts the game refuses (turn already full, after a bust, after a win) are not logged. Undo appends a row with source `undo`, which voids the previous row for that player; an override
appends a `key_override`/`click_override` row superseding it. The log is append-only — replaying
it with those two rules (`dart_scorer.controller.effective_throws`) gives the throws that count,
matching the final score. Typed `e` scores accept `B` for bull and `M` for miss; a mistyped
entry stays in the edit box so it can be corrected with backspace instead of retyped.

## Games and resume
`--game` selects the rules. The default is `501`. `301` and `701` use the same X01 rules.
`--no-double-out` applies only to X01.

```bash
python -m dart_scorer --camera 0 --players Alice Bob --game cricket
```

Cricket is standard American cricket. The targets are 20, 19, 18, 17, 16, 15, and bull.
A single, double, or treble adds 1, 2, or 3 marks. The outer bull adds 1 mark and the inner bull
adds 2. Three marks close a target. Further hits score that target's value only while at least one
opponent has not closed it. A player wins by closing every target and having strictly more points
than every opponent. A tie does not win. With one player, closing every target wins.
Hits outside those targets score nothing.

X01 and cricket games can be saved and continued later. Saving is off until you pass a file:

```bash
python -m dart_scorer --camera 0 --players Alice Bob --game 501 --game-state-file game.json
python -m dart_scorer --camera 0 --game-state-file game.json --resume
```

The file is rewritten after each accepted dart, undo, score override, and next turn.
`--resume` loads that file on startup when it exists and is valid. The saved game replaces
`--players`, `--game`, and `--no-double-out`. An X01 save restores remaining scores, bust, and
winner. A cricket save restores marks, points, and winner. Older save files without a mode field
still load as X01.
If the file is missing, a new game starts. If the file exists but cannot be read, the app logs a
warning and starts a new game. `--resume` without `--game-state-file` does nothing.

## Record and replay
Record a session's raw frames (the detector's exact input) and tune offline instead of throwing darts all evening:
```bash
python -m dart_scorer --record session.mp4          # .avi also works (MJPG)
python -m dart_scorer --video session.mp4           # replay in the full UI; calibration loops the clip
```
Headless accuracy check against the scores you really threw (start the clip with an empty board).
Use a calibration JSON whose `frame` size matches the clip (or the size after `--resize`), e.g. one
you saved from a live run or from replay UI calibration:
```bash
echo "T20 D16 S5 50 25 0" > expected.txt             # throw order; # comments allowed
python -m dart_scorer.replay session.mp4 --expect expected.txt \
    --calibration calibration.json --diff-threshold 25 --settle-frames 20
```
For the bundled 720p sample, pass `--calibration dart_test_clip/calibration.json` instead.
For `Darts_Testvideo_9_1.mp4`, add `--resize 1280x720 --camera-side right` and use
`--calibration darts_testvideo_9_1/calibration.json` with
`--expect darts_testvideo_9_1/expected.txt`.
Prints a per-dart table (`ok / WRONG / MISS / EXTRA`) and the accuracy; exit code 1 below `--min-accuracy`
(default 1.0). The calibration must have been made at the clip's resolution. Detector flags are the same as the live app,
so you can sweep settings against the same clip. Add `--proof-sheet proof.png` to also write a visual
proof sheet of the same run — the frame at each detection, labelled with its score, with calibration
rings and tip markers. Without `--expect` the sheet is labelled detected-only/unverified.

For footage shot above 720p (where dart contours exceed the detector's tuned `max_area`), add
`--resize 1280x720` to process frames at 720p before detection; a calibration file must then have been
made at the resized size. With no calibration file for a clip, `--auto-calibrate` detects the board on
the baseline frame instead (mutually exclusive with `--calibration`; `--auto-calibrate2` does the same
for `--video2`). **Auto-calibration is only a proposal**, not ground truth: the detector must pass a
minimum edge-match confidence (default 0.65, overridable with `--auto-calibrate-min-confidence`) plus
post-fit sanity checks on bull position, the outer-double quadrilateral, and wire-anchor edge distance.
It can still misalign on difficult footage. Without `--expect` scores the run is unverified — always
check the calibration rings on a `--proof-sheet` before trusting replay accuracy, e.g.:

```bash
python -m dart_scorer.replay Darts_Testvideo_9_1.mp4 --resize 1280x720 --auto-calibrate \
    --auto-calibrate-min-confidence 0.75 --camera-side right --proof-sheet proof.png
```

Detector timing can be measured reproducibly with `python tools/benchmark_detector.py`
(synthetic 720p frames: identical idle, noisy idle, and changed/dart frames; see `--help`).

## Two cameras (added in v2.3)
A second camera removes the depth ambiguity of a single view: each camera's dart axis is mapped onto the
board plane, and the two lines intersect at the true tip.
```bash
python -m dart_scorer --camera 2 --camera2 3 --players Alice Bob --camera-side2 bottom
```
- Each camera is calibrated separately on first start and saved to `calibration.json` (camera 1)
  and `calibration2.json` (camera 2; created on that first two-camera start, not shipped with the
  repo — change the path with `--calibration-file2`). `--recalibrate` or key `c` redoes both.
- Windows: **Dart Scorer** and **Board** (camera 1), **Dart Scorer 2** (camera 2).
- **Remove all darts before pressing `b`** (it baselines both cameras); `n` and `u` act on both.
- Best with the cameras 60-90 degrees apart around the board (e.g. one low in front, one at the side).
  Lines closer than `--min-cross-angle` (20 deg) fall back to averaging both tips; if only one camera sees a dart, that one is used.
  The `source` column in `throws.csv` says which: `auto-intersection`, `auto-average`, `auto-cam1`, `auto-cam2`.
- `--fuse-window 45`: frames to wait for the other camera. Detector flags apply to both cameras; `--camera-side2` sets camera 2's tip direction (only used in fallbacks).
- Use separate USB ports/controllers; if frames drop, lower `--width/--height` (recalibrate after changing).
- Record both: `--record s.mp4` also writes `s_cam2.mp4`. Replay: `--video s.mp4 --video2 s_cam2.mp4` (UI) or
  `python -m dart_scorer.replay s.mp4 --video2 s_cam2.mp4 --calibration calibration.json --calibration2 calibration2.json --expect expected.txt`.
- Tests use a simulated 3-D rig (`tests/synth3d.py`): ~0.5 mm fused error vs 3-4 mm single camera. Real boards will be worse; check with your own clips.

## Camera placement
- **Default (`--camera-side bottom`)**: camera below the board, 30–60 cm in front, looking up at ~30–45°.
  Darts lean away from it, so the tip is the end of the dart nearest the bottom of the image.
- **Side-mounted**: use `--camera-side left` or `right`. Best accuracy for a single camera, since
  the tip is clearly separated from the flight.
- **Front-facing (on-axis)**: the dart is mostly the flight; use `--tip-method centroid`. Least accurate.
- Lighting: a ring light or two lamps either side of the board; avoid a single overhead light that throws
  long dart shadows. Fix the camera rigidly – a bumped camera means recalibrating.
- Auto-exposure can change the picture enough to look like a dart. Ask the camera to hold exposure with
  `--lock-exposure`, and optionally set `--exposure VALUE` and `--gain VALUE`. `--exposure` also requests
  the lock. Many cameras ignore these properties; if the picture still drifts, lock exposure in the camera
  software. Replay of a video file does not change exposure.

## Original bugs confirmed (approximate line refs into the original `dart_tracker.py`, not in this repo)
1. L109-133: every frame re-detects and prints the same dart; no state or deduping.
2. L144-147: baseline captured once; dart 2 and 3 frames also contain earlier darts, so they are re-scored.
3. L118-119: scores `minEnclosingCircle` centre (the barrel/flight), not the tip.
4. L76-81 vs L22-26: calibration puts the double wire at 350 px but scoring treats 340 px as the outer edge.
   Ring radii (12/30/190-210/320-340) don't match real proportions (treble ≈ 0.58–0.63 of double radius).
5. L28-33: `190 < r < 210` / `320 < r < 340` leave points exactly on 190, 210, 320, 340 falling into the wrong ring.
6. L14: `atan2(dy, dx) + 90` is correct only by chance with y-down coordinates; untested.
7. L81: `findHomography` with 4 points where 3 (bull, left, right) are collinear – a near-degenerate fit.
8. L39, L64: `cv2.resize` to 1280x720 always, never sets capture resolution; aspect distortion on 4:3 cameras.
9. L92, L101: `break` on one failed read ends the program; no reconnect.
10. No contour filtering beyond area; shadows and lighting drift trigger false scores. Magic numbers everywhere, `print` logging.

## Tuning guide (adjust in this order)
| Symptom | Parameter |
|---|---|
| Ghost darts, flicker, random scores | raise `--diff-threshold` (30→40), raise `--min-area` |
| Dart missed entirely / only partly seen | lower `--diff-threshold` (→20), lower `--min-aspect-ratio` |
| Scored before the dart stops wobbling, or a hand gets scored | raise `--settle-frames` (15→25) |
| Takes too long to score | lower `--settle-frames` |
| Arm in frame produces scores | lower `--hand-motion-area` |
| Dart never accepted with a close camera (big blob) | raise `--max-area`, raise `--hand-motion-area` |
| Shadow scored instead of dart | keep `--shadow-v-only true`, raise `--min-solidity`, add side lighting |
| Score is consistently a ring too far out/in | wrong `--camera-side` or try `--tip-method lowest` |
| Score off by a constant amount everywhere | recalibrate with 5 points; check the overlay |
| Slow light changes eventually trigger detections | raise `--background-alpha` (0.01→0.03) |
| Speckle noise in mask (`--debug`) | raise `--morph-kernel` to 5, raise `--blur-kernel` to 7 |

`Darts_Testvideo_9.mp4` is the longer session those three throws were cut from
(1057 frames, 1920×1080). It includes later turns, the player walking up to the
board, and darts being pulled. Those frames are useful for watching a live-style
session, and they are not a scored regression fixture: `Darts_Testvideo_9_1.mp4`
is the clean three-dart clip with a saved calibration and `expected.txt`.

## Known limitations
- Single camera: tip depth is ambiguous, so darts close to a wire can land on the wrong side. A second camera with triangulation fixes this; see [Two cameras](#two-cameras-added-in-v23).
- Darts that land apart in the same settle window are scored one after another. Darts that touch and merge into one blob, including a robin-hood, still need a manual score.
- Tip position is estimated from the dart contour. A trained tip model is not included.
- Auto-calibration searches the full rotation and uses red/green double rings to tell the two 18° wedge phases apart. With no extra click, sector 20 is the sector nearest the top of the image, so the board should hang within about 18° of upright. For a larger rotation, click the bull and the physical D20 outer wire and press `a`, or complete the five manual clicks.
- `--lock-exposure`, `--exposure`, and `--gain` are requests. A camera that ignores them can still change brightness, and a recording cannot be re-exposed after the fact.


## Live diagnostic dashboard (added in v2.4)
The application now opens a live diagnostics window by default alongside the scorer windows. It shows both camera feeds (when enabled), calibration overlays, detected tip markers, a board-plane position preview, last calculated score and fusion method, per-camera FPS and detector processing time, detector state, tip-shape quality heuristic, camera read skew, and projected-tip separation when both cameras have detections.

Dashboard controls (available when the score-entry override is not active):
- `d`: show/hide the live diagnostics dashboard.
- `x`: increment the manually tracked false-positive count.
- `m`: increment the manually tracked missed-dart count.

The confidence/quality value is a heuristic based on contour shape and area; it is **not** a calibrated probability. The camera skew value is the difference between sequential frame-read completion times, not hardware exposure synchronisation. The missed/false-positive counters require the operator to annotate events with `m`/`x`; they are not inferred automatically.

## Visual offline diagnostics (added in diagnostics update)
Create an annotated video and a per-frame CSV from any recorded clip:
```bash
python -m dart_scorer.diagnostics session.mp4 --calibration calibration.json \
    --output diagnostics_dashboard.mp4 --csv diagnostics_frames.csv --baseline-frame 5 \
    --tip-method lowest --camera-side bottom --settle-frames 8 --diff-threshold 25
```
The dashboard shows the source frame with the calibration overlay and estimated tip, the difference mask, detector state, changed-pixel count, score, camera/board coordinates, contour area/aspect/solidity, and a heuristic shape-quality indicator. Each detection stays on screen for ~1 s and earlier tips remain marked; non-16:9 clips are letterboxed. `--baseline-frame` must lie inside the clip. That indicator is a debugging aid, not a calibrated probability of correctness. Add `--show` to display the dashboard while processing; press `q` to stop.
