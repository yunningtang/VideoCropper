# Zoom Child Crop

Cuts one participant's video tile (the child's) out of a Zoom screen recording and writes
it as a fixed-size video. The tile is followed as it is resized, dragged around, or
pushed partly off-screen. Everything runs on your own machine: no video, frame or face
picture ever leaves it (unless you choose to host it on a server, see below).

## Deploy

Windows 10 or 11, Python 3.12, about 1 GB of disk for the environment. A graphics card
is optional.

1. Install Python 3.12 from <https://www.python.org/downloads/> and tick
   "Add python.exe to PATH" in the installer.
2. Get the code: `git clone https://github.com/yunningtang/VideoCropper.git`, or download
   the zip from GitHub and unzip it anywhere.
3. Double-click `start.bat`. The first run creates a private Python environment in
   `.venv` and installs the packages from `requirements.txt` (a few minutes, about
   600 MB of downloads). Nothing else is needed: the models are in `zoomcrop/models`.
4. The browser opens <http://127.0.0.1:8756>. Close the console window to quit.

Options:

- With an NVIDIA or any DirectX 12 card, run `tools\gpu.bat` once; the tile model then
  runs on the GPU and analysis is roughly twice as fast. Run it again after any
  `pip install -r requirements.txt`, which puts the CPU build back.
- Another port or no browser: `.venv\Scripts\python run.py --port 9000 --no-browser`.
- To update: `git pull` (or unzip the new version over the old folder) and start again.
  The `workspace` folder, which holds every result, is kept.
- `server.log` records when the server started, a heartbeat every minute, and why it
  stopped. A log that just stops means the process was killed from outside.

## Hosting it for a lab

The same app can run on one server (a rented cloud machine, a lab workstation) so that
Mac and Windows users only need a browser: shared password, upload instead of local
paths, export as a zip download. `docker compose up -d --build` after filling in
`.env`; the steps, including Google Cloud and switching an idle machine off, are in
[docs/hosting.md](docs/hosting.md). The recordings then live on that server, which
your ethics approval has to allow.

## The screen

The page is a desktop-editor layout with three columns. The two side columns can be
hidden with the Browser and Inspector buttons in the top bar.

**Project browser (left sidebar).** Everything about the batch lives here.

- *Add videos*: drop files or a whole folder on the box, click it to choose files, or
  paste a local path (`D:\Recordings`) and click Add. Dropped files are copied into the
  workspace; a pasted path is read in place, which is the right choice for big batches.
  The folder's name (B01, B02, ...) becomes the videos' batch. A dropped video whose
  file name is already in the list brings up a question: Skip leaves the existing one
  alone, Replace uploads it again and removes the existing one with its fixes.
- *Filters*: All, Action (videos that need you: choose the child, failed, or less than
  half of the video visible), Review (analysed, not yet confirmed), Confirmed, Exported.
  Below them a batch drop-down and a search box (file name, person, batch).
- *Video list*: one row per video with its status and a coloured dot. Statuses are
  Queued, Analyzing, Ready to review, Check who was cropped, Reviewed, Changed since
  export, Exported, Failed. The second line shows the cropped person, the visible share
  and the number of manual fixes.

**Editor (centre).** The original recording with a red box on the left, the cropped
result on the right, playing in sync. Under them the transport (play, one frame back or
forward, speed, previous and next span to check, undo, redo) and the timeline with four
tracks: Video (filmstrip), Tracking (where the child was found, red hatching where not),
Fixes (your manual corrections) and Review (spans worth a look). Ctrl + wheel zooms the
timeline.

**Inspector (right).** Facts about the open video: the cropped person, visible share,
number of moves, spans to check, export state. Below it the list of spans to check with
OK / Fix buttons, and the fix tools for the marked span: keep the previous box, black
output, draw a fresh box.

**Top bar.** Browser and Inspector toggles, Settings (the experimenter list and the
output size), Export…. The row above the editor has the per-video actions: export
label, Change person, Another person…, Confirm / Unconfirm, Export…, Re-analyze,
Remove.

**Status bar (bottom).** Save state, correction count, output size, frame rate and
timeline zoom on the left; confirmed and exported counts on the right.

## Use

1. Open Settings once and type the experimenters' Zoom display names, separated by
   commas. The rule for telling people apart is "take the experimenters out; whoever is
   left is the child". A video with exactly one person who is not on the list is cropped
   without asking.
2. Add videos. Four are analysed at a time, each in its own process; a failed one is
   retried once, then marked Failed with the reason in its `error.log`.
3. Work through the Action filter. A video stops and asks when more than one person
   remains after the experimenters are taken out: click the person to crop. The other
   named people in that video can be remembered as experimenters; a person without a
   name label can be remembered by face (only a face description, a vector of numbers,
   is stored, never a picture). From then on videos with the same experimenter run on
   their own. When only one person is found and nobody was recognised as an
   experimenter, the video is still cropped but marked "Check who was cropped".
   The experimenter list (names and remembered faces, never a child's) moves to another
   computer or to the shared site with Settings, "Export list" and "Import list"; videos
   waiting there to be told who the child is are settled as soon as it is imported.
4. Review. Open a video from the Review filter, play it or scrub the timeline, and go
   through the spans to check with N and P. The red box on the original and the crop
   on the right show the same frame.
5. Fix where needed. Pause where the crop is wrong and click the child's window on the
   original: the window's edges are measured in that frame and the fix follows the
   window forward until it moves away or disappears. The red box can also be dragged or
   a corner pulled. To limit a fix, drag a span on the Review track first (I and O mark
   its ends, O at an earlier point shortens a running fix, Esc clears it), then use
   Keep previous box, No child here, or draw a box. Fixes are saved at once; the
   preview is re-exported in the background. A newer fix replaces older ones on the
   same moments. Undo and redo cover every step.

   The Tracking row also works like the clips of a video editor. Each stretch with one
   crop box is a piece: click it to select it, Shift+click for a range, Ctrl+click to
   add one, Ctrl+A for all of them. With the playhead on a selected piece, whatever you
   do to the box (drag it, pull a corner, click a window, draw or type a box, Keep
   previous box, No child here) applies to every selected piece. S splits the piece at
   the playhead, M merges the selected neighbours, and dragging the line between two
   pieces moves that cut. While dragged, the box's edges catch on the windows found in
   the frame (hold Alt to switch that off). Alt + arrow keys nudge the box by 1 px
   (with Shift: 10 px), Ctrl+C and Ctrl+V copy the box and paste it onto the selected
   pieces, "Slide to next box" makes a piece glide to the box of the one after it, and
   "Back to automatic" drops the manual fixes of the selection. To crop a whole video
   by hand: Ctrl+A, set the box once, then split where the layout changes.

   Two things are pointed out on their own. A box set by hand that sits askew on a
   window of its own size comes up as a span to check ("does not line up with the
   window found here"): press "Use automatic" to drop the hand-set box and follow the
   window the analysis found, click the child's window yourself, or press OK if the box
   is meant that way. A video analysed by an older version of the finder is marked
   "older analysis"; Re-analyze brings it up to date, keeps your fixes and crops the
   same person as before without asking again, and Settings can do that for all such
   videos at once.

   A click on a window gives the same box at every moment the window stands still: the
   measurement in that one frame is settled against the analysis's readings of the same
   window. A video that cannot be processed says why in plain words, with the technical
   report one click away.
6. Click "Confirm, next video", which moves you on to the next unreviewed video.
7. Export… at the top right: choose the videos, the folder (Browse… opens the system
   dialog) and the files. One subfolder per batch is optional. Existing files are not
   replaced without asking. Videos whose preview is still re-rendering are listed, and
   can be exported once it is done.

Keyboard shortcuts in the editor: Space play/pause, ← → one frame (Shift: one second;
`,` `.` also step a frame), P / N previous / next span to check, I / O mark a span, Esc clear
it, Ctrl+Z / Ctrl+Y undo / redo, + / - timeline zoom.

Closing the console and starting again later loses nothing that was saved: queued
videos resume, interrupted analyses start over, and pending re-renders are picked up.
Results stay in the tool's workspace until exported; Remove takes a video off the list
without touching the original or anything exported.

## Exported files

| File | Contents |
| --- | --- |
| `name_child.mp4` | The crop. Frame timestamps match the source and the audio is copied as-is, so it lines up with the original. |
| `name_segments.csv` | Start, end, crop box, status and flags of every segment. |
| `name_report.json` | The same, plus the participant list, statistics and manual fixes (off by default). |
| `crop_summary.csv` | One row per exported video: visible share, spans to check, manual fixes, reviewed or not. |

Spans without the child are black in the output; so is the part of a tile that was
dragged off-screen (the picture keeps its position). While a window is being dragged
the crop follows it frame by frame.

## How it works

A fuller description, step by step with the models and thresholds, is in
[docs/pipeline.md](docs/pipeline.md).

- **Finding tiles**: two finders combined. The geometric one knows Zoom tiles are 16:9
  rectangles: it looks for long straight edges, assembles rectangles and requires each
  side to be backed by enough edge pixels; when the border is visible its boxes are
  pixel-exact. The learned one (`zoomcrop/models/tiles.onnx`, a small YOLO model)
  recognises "this region is a camera picture" without relying on the border, so a tile
  half-covered by a context menu, with the mouse over it, or with white clothing against
  a white slide is still found; its boxes are then snapped to the nearest real edge and
  the title bar is trimmed off. Where both agree the geometric box is used; a window the
  model cut in two along an edge inside the picture is put back together.
- **Following tiles**: every 0.5 s; a tile that stays in place continues the same
  track. When the layout changes between two samples, the frames in between are
  examined to find the exact moment. While a window is dragged or resized, those frames
  are decoded again and the window is followed in every one of them by matching its
  picture, so the crop slides instead of stepping.
- **People**: tracks on screen at the same time are never the same person; tracks with
  the same face, the same slot, or the same look are chained. A chain is a person when
  its picture keeps changing the way live video does, or when a face was seen in it;
  boxes on slides are filtered out this way. Two boxes measuring the same window are
  reduced to one: the one with same-size peers on screen, the outer one of a nested
  pair unless it is dead outside the inner box, else the longer-lived one.
- **Names**: the Zoom name label is read (OCR) when there is one; otherwise the face is
  compared with the remembered experimenters; otherwise Person A, Person B.
- **Elimination**: when the child's face is covered, turned away or too close, that tile
  cannot be recognised on its own. The other tiles in the frame decide: if the
  experimenter's tile is recognised, the remaining live tile is the child's (flagged
  `inferred`). If nobody is recognised but a tile sits where the child's was a moment
  ago, it is taken as the child's and flagged `held` for review.

## Checking the algorithm

- `python tests/regress.py` re-analyses the ten hand-checked recordings in
  `tests/truth.json` (1920×1080, 1440×900, 2200×1080 and 4K, shared slides with video
  tiles, floating strips, dragged and resized windows) and scores the child's box at
  149 marked moments. Run it after any change to `detect.py`, `tiledet.py` or
  `analyze.py`; results are cached per code version in `tests/.cache`, a full run takes
  about 90 minutes.
- `python tools/selfcheck.py` checks every finished video in the workspace without
  hand-made answers: one frame every two seconds is looked at afresh by both finders
  and compared with the box the timeline chose. It prints a batch score and writes the
  doubtful moments per video; the worst videos are the ones to open first.

## Known limits

- Two children in one video, or a parent and a child in separate tiles: the tool
  cannot tell which is the child and asks.
- Two display names that differ by one letter may be taken for the same person.
- When the child turns the camera off, the tile stays and is cropped as usual (flagged
  "camera may be off" in the report).
- A window dragged partly off-screen is cropped as far as it is visible; the rest is
  black.
- Gallery view with many equal tiles and non-16:9 tiles are little tested: try one or
  two videos before a batch.

## Retraining the tile detector

No boxes have to be drawn by hand. Labels come from the tool's own checked timelines,
the hand-checked boxes in `tests/truth.json` (the validation set), and synthetic frames
with tiles pasted under menus, cursors and title bars.

```
python -m venv .venv-train
.venv-train\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv-train\Scripts\pip install ultralytics onnx av opencv-python
.venv\Scripts\python tools\dataset.py          # exports data/tiles (analyses unseen videos first)
.venv-train\Scripts\python tools\train.py      # trains and exports zoomcrop/models/tiles.onnx
python tests\regress.py                         # checks against the hand-checked boxes
```

The app itself needs only onnxruntime, not torch.

## Files

```
run.py / start.bat      start the app
tools/gpu.bat           switch onnxruntime to the GPU build
tools/selfcheck.py      batch self-check of every finished video
tools/dataset.py        export detector training data from analysed videos
tools/train.py          train the detector and export onnx
tests/regress.py        regression test (tests/truth.json holds the hand-checked answers)
zoomcrop/detect.py      geometric 16:9 tile finder
zoomcrop/tiledet.py     learned tile finder (onnxruntime), merged with the geometric one
zoomcrop/analyze.py     whole-video analysis: sampling, tracking, names, faces, people
zoomcrop/motion.py      frame-by-frame following of dragged and resized windows
zoomcrop/timeline.py    crop segments, flags, manual fixes
zoomcrop/render.py      crop and encode
zoomcrop/proxy.py       small, seekable review copy of the recording
zoomcrop/work.py        runs analysis and rendering in child processes
zoomcrop/server.py      local web server
zoomcrop/static/        the page
Dockerfile, docker-compose.yml, deploy/   the hosted version (docs/hosting.md)
workspace/              results, uploaded copies, settings (kept across updates)
```
