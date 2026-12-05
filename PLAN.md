# sitetune: design plan

sitetune is a local command-line tool. It takes one customer project from raw
footage to a trained detector, a before/after evaluation and a customer HTML
report. Each stage is a separate command. A stage reads and writes files in
the project folder, so any stage can be re-run without repeating the earlier
ones. A new customer needs a new project folder and a new `project.yaml`, with
no code changes.

## 1. Detector choice

**torchvision Faster R-CNN** (BSD-3-Clause), fine-tuned from its COCO
weights. There are two presets in `project.yaml`:

| `model.arch` | Use | Notes |
|---|---|---|
| `fasterrcnn_mobilenet_v3_large_320_fpn` | CPU smoke tests, the demo | Internal input size 320 px. A few minutes per epoch on a laptop for a tiny dataset |
| `fasterrcnn_mobilenet_v3_large_fpn` | Fast GPU training, small objects at higher resolution | Internal input size 800 px |
| `fasterrcnn_resnet50_fpn_v2` | Best accuracy on a consumer GPU | Recommended for real customer projects |

Why this detector:

- **Licence.** torchvision is BSD-3-Clause. It is maintained by the PyTorch
  project and has no AGPL anywhere in its dependency tree. Ultralytics is
  not used.
- **Exports cleanly to ONNX.** This was checked on this machine before
  building: export with opset 17 and dynamic height and width, then compare
  with onnxruntime. Boxes matched to about 1e-4 px and labels matched exactly.
- **Runs on CPU and on GPU.** One code path covers both, and there is a
  small preset for laptops.
- **Its pretrained COCO weights double as the "generic model" baseline.** The
  customer's classes are mapped onto COCO classes in the config, for example
  vehicle = car, truck or bus.
- **Simple training loop.** It needs no extra training framework, so there
  are fewer dependencies to licence-check and fewer moving parts to debug.

Alternatives considered:

- **RT-DETR (Apache-2.0, through Hugging Face transformers).** More accurate
  per FLOP, but heavier on CPU and it pulls in a much larger dependency tree.
- **YOLOX / D-FINE (Apache-2.0).** Not packaged on pip, so setup would be
  harder to make repeatable.

Either could be added later as another `model.arch` value.

**Weights licence caveat.** The torchvision code is BSD-3. The COCO-pretrained
*weights* were trained on COCO images, whose annotations are CC BY 4.0 and
whose images carry mixed Flickr licences. Using these weights commercially is
common practice, but I am not a lawyer. Get advice before relying on it for a
large contract.

## 2. Dependencies (all pinned; see `requirements.lock` and `LICENSES.md`)

| Package | Licence | Why |
|---|---|---|
| torch, torchvision | BSD-3 | model, training, augmentation ops |
| numpy | BSD-3 | arrays, metrics |
| pillow | MIT-CMU (HPND, permissive) | image I/O, drawing for the report |
| opencv-python-headless | MIT (wrapper), Apache-2.0 (OpenCV) | video decode/encode |
| pyyaml | MIT | config |
| onnx | Apache-2.0 | export |
| onnxruntime | MIT | export verification |
| pytest | MIT | tests |

Some things I deliberately implemented myself instead of adding a dependency:

- the perceptual hash, instead of `imagehash`
- the augmentations, instead of albumentations, whose maintained successor
  is AGPL
- AP and the matching code, instead of pycocotools or torchmetrics
- the HTML report, using plain string templates

`scripts/check_licenses.py` reads the metadata of every installed package and
fails on GPL, AGPL or LGPL. A test runs it.

**One item needs your sign-off.** The `opencv-python-headless` wheel bundles
an FFmpeg build licensed **LGPL-2.1**, which it uses to read and write video.
The Python package itself is MIT and OpenCV is Apache-2.0. LGPL is not GPL or
AGPL, and dynamic linking inside the wheel is the normal way to comply with
it. It is still not on your Apache/MIT/BSD list, so you need to decide. Every
pip-installable video decoder bundles FFmpeg in the same way: PyAV, and
imageio-ffmpeg (which bundles a GPL build). The alternative is to require a
system FFmpeg.

## 3. Project folder layout

```
<project>/
  project.yaml            the only per-customer file you write
  raw/                    footage as received (read-only to sitetune)
    recording_times.csv   optional: source,recorded_at (ISO 8601)
  frames/
    <clip_id>/*.jpg|png   extracted frames (thermal frames are 1-channel PNG)
    manifest.csv          one row per kept frame: clip, source file, timestamp
    clips.csv             one row per clip: recording time, duration, split
  splits.json             clip ids per split, and how the split was made
  labelling/
    tasks.json            Label Studio tasks with pre-labels as predictions
    label_config.xml      Label Studio labelling interface for this class list
  labels/labels.json      validated labels imported from Label Studio
  runs/<YYYYmmdd-HHMMSS>/ best.pt, last.pt, train_log.jsonl, config_used.yaml, run.json
  runs/LATEST             name of the most recent run
  eval/                   evaluation.json, data_summary.json, examples.json, detections_*.json
  infer/<video>/          annotated.mp4, events.csv, events.json
  report/report.html      the customer report (self-contained)
  export/                 model.onnx, verification.json
```

## 4. Commands

```
sitetune init      <project> [--customer ..] [--site ..]
sitetune ingest    <project> [--source DIR]
sitetune prelabel  <project> [--run RUN]        # pretrained COCO model by default
sitetune import    <project> <labelstudio_export.json>
sitetune train     <project>
sitetune evaluate  <project> [--run RUN]
sitetune infer     <project> <video> [--run RUN]
sitetune report    <project>
sitetune export    <project> [--run RUN]
sitetune demo      [--dir DIR]
```

## 5. Design of each stage

### ingest
- **Clips.** A video file is one clip. Images that sit in the same folder
  form one clip, in filename order, because stills in one folder usually come
  from one camera and one period. Treating them as one clip is the
  conservative choice: it cannot leak frames between splits.
- **Sampling.** Frames are sampled at `ingest.sample_fps`. The timestamp is
  the frame index divided by the video's frame rate. Images get the timestamp
  index / `image_sequence_fps`.
- **Dedup.** A 64-bit DCT perceptual hash is compared with the *previous kept
  frame of the same clip*. If the Hamming distance is no more than
  `dedup_max_distance`, the frame is skipped. Kept frames therefore stay in
  time order, which the false-alarm event counting needs.
- **Thermal.** A source is thermal if it matches a glob in
  `ingest.thermal.sources`, or, when `auto_detect` is on, if its first frame
  has equal R, G and B channels. Thermal frames are reduced to one channel,
  stretched so the 1st percentile maps to 0 and the 99th to 255 (both
  configurable), and saved as 8-bit PNG. At load time the model copies the
  channel three times.
- **Split** (`splits.py`, unit-tested):
  - Clips are sorted by recording time. The source of that time is either an
    entry in `recording_times.csv` or, failing that, the file's modified time.
    `clips.csv` records which was used, and the tool warns when it falls back
    to modified time.
  - Each clip is placed by where the midpoint of its footage falls in the
    cumulative duration: below 70% goes to train, below 85% to validation,
    the rest to test. The split is by footage time, not clip count, so one
    long clip cannot make the test set unexpectedly large or small.
  - A clip is never divided.
  - If a split would end up empty and there are at least 3 clips, it takes
    one clip from the nearest split that has more than one. When two donors
    are equally near, the shorter boundary clip moves, because that disturbs
    the footage proportions least. Time order is always kept. With fewer than
    3 clips, ingest stops with an error.
- **Thermal auto-detect** decides once per clip, from its first frame. A colour
  camera in night IR mode also produces R = G = B frames and is treated as
  thermal. For a camera that switches between day and night, prefer the
  `sources` globs.

### prelabel / import
- **prelabel** runs the pretrained COCO detector, mapped to the project's
  classes through `baseline.coco_class_map`, or a trained run with `--run`.
  It writes Label Studio tasks. The proposals are stored as *predictions*, so
  the labeller sees them as suggestions, plus a matching labelling config.
  Classes with no COCO equivalent, such as a site-specific fault, get no
  proposals and must be drawn by hand.
- **import** reads a Label Studio JSON export:
  - **Status.** A task with a submitted annotation that has zero boxes is
    stored as "labelled, empty". This matters: empty frames are where false
    alarms are measured. A task with no annotation, or only cancelled ones, is
    left unlabelled.
  - **Validation.** Every class must be in the class list, and every box
    must have positive area and lie inside the image (with 1 px tolerance).
    The frame id must exist in the manifest, and the image size must match
    it.
  - **Errors.** Any error aborts the whole import with a list of problems,
    and nothing is written.

### train
- **Data.** Only labelled frames in the train split are used. Labelled empty
  frames are included as negatives.
- **Settings.** All settings come from `project.yaml`: seed, epochs, batch
  size, learning rate, optimiser, augmentation probabilities. Seeds are set
  for Python, NumPy and torch, and the DataLoader uses a seeded generator
  with `num_workers: 0` by default.
- **Augmentation**, all written in torch:
  - brightness and contrast jitter
  - haze, by blending the frame towards a bright airlight colour
  - Gaussian blur
  - Gaussian sensor noise
  - horizontal flip
- **Checkpoint.** After each epoch the model is scored on labelled validation
  frames, by mean AP@0.5 over classes that have ground truth. The best epoch
  is kept as `best.pt`. Also saved: `last.pt`, `train_log.jsonl` (loss and
  validation mAP per epoch), `config_used.yaml` (an exact copy) and
  `run.json` (versions, device, seed, and how many frames were used).

### evaluate (`metrics.py`, `baseline.py`, unit-tested)
- **Matching.** Detections are matched to ground truth of the same class
  greedily, in score order, at IoU ≥ 0.5.
- **Per class.** AP@0.5 is computed with all-point interpolation on the
  test split. Precision and recall are computed at the chosen threshold.
- **Alert classes.** Only `classes.targets` raise alerts. Distractor classes
  (animal, bird, ...) are trained and measured, but never count as alerts.
- **Threshold.** The threshold is chosen on **validation only**. It is the
  highest score threshold at which pooled target-class recall (the
  "detection rate") is at least `evaluate.target_detection_rate`. If no
  threshold reaches the target, the lowest one is used, the result is marked
  `target_reached: false`, and the report says so.
- **False alarm.** A target-class detection at or above the threshold that
  matches no ground-truth box of that class. A person detection on a
  kangaroo is a false alarm. So is a person detection where the truth is a
  vehicle.
- **False-alarm event.** A run of consecutive kept frames in one clip that
  each contain at least one false alarm. A detector that keeps flagging one
  dust cloud for ten frames is one alarm to the operator, not ten. Counting
  runs also makes the number largely independent of the sampling rate.
- **False alarms per hour** = false-alarm events on the test split ÷ hours
  of test footage. Only test clips whose kept frames are **all** labelled
  count, because partly labelled clips would undercount. The report lists
  any clips left out.
- **Baselines:**
  - **Generic pretrained model.** It is evaluated in exactly the same way,
    with its own validation-chosen threshold for the same target rate. A
    target class with no COCO mapping counts as missed: the generic model
    cannot detect a class it was never trained on.
  - **Customer alert log** (optional CSV with columns
    `source_file,timestamp_s[,end_s,label]`). Alerts are matched to test
    clips by relative path, or by file name when that is unique.
    - **Segments.** Dedup keeps a frame only when the scene changes, so each
      kept frame stands for the footage from its timestamp until the next
      kept frame. That span is called a segment.
    - **Classification.** An alert is *true* if a segment within
      ±`alert_match_seconds` contains a target object. It is *false* if
      segments overlap that window and none contains a target. It is
      *unverifiable* if no labelled segment overlaps, for example after the
      end of the clip. Unverifiable alerts are reported, and never counted as
      true or false.
  - **Event detection rate.** Our model is also scored on the alert log's
    terms, so the two are compared like for like. A target event is a run of
    consecutive labelled frames containing a target. It counts as detected
    if an alert overlaps it, or, for our model, if any frame in it has a
    matched detection.
- **Outputs.**
  - `eval/evaluation.json`: every figure the report uses
  - `eval/data_summary.json`: clips, frames, hours and boxes per split and
    class
  - `eval/examples.json`: frames for the report's example images
  - raw detections, so the metrics can be recomputed

### infer
- **Detection.** The model runs on every `frame_stride`-th frame. The
  threshold is the one chosen in evaluation; if no evaluation exists, it is
  `infer.threshold` from the config.
- **Persistence.** An alert opens for a target class after it is detected in
  `persistence_frames` consecutive processed frames. It closes after
  `clear_frames` consecutive processed frames without it.
- **Outputs.** `annotated.mp4` (boxes plus an alert banner), and
  `events.csv` and `events.json` (class, start, alert time, end, peak score).

### report
- **What it is.** A single self-contained HTML file with inline CSS and
  base64 images, and no external requests.
- **Where the numbers come from.** Every number is read from
  `eval/evaluation.json` and `eval/data_summary.json` through one formatter.
  A missing value prints "not available". The report embeds the SHA-256 of
  the evaluation file it was built from.
- **Sections:**
  - headline before/after: false alarms per hour and detection rate
  - per-class table
  - customer alert log comparison, if one was supplied
  - example frames of false alarms removed (the baseline fired, our model
    did not)
  - example frames of remaining failures (our false alarms and misses)
  - data description
  - plain-language limitations: some are generated from the actual
    numbers, such as a small test set, the target not reached, clips left
    out or unverifiable alerts; the rest are standing caveats
- **Demo label.** Demo projects carry a banner saying the data is public and
  synthetic and the numbers say nothing about any customer site.

### export
- **Export.** The trained model goes to ONNX with opset 17 and dynamic image
  size. The trace input is a real test frame, because tracing on a frame
  with no detections produces a graph that fails at runtime. This was found
  while checking the approach.
- **Verification.** onnxruntime and PyTorch are run on
  `export.verify_frames` test frames. Labels must match exactly, boxes within
  `box_tolerance_px` and scores within `score_tolerance`. A detection may be
  missing on one side only if its score is within `score_tolerance` of the
  score floor.
- **Result.** It is written to `export/verification.json`, and the command
  exits non-zero on mismatch.

### demo
- **Data.** Downloads 120 photos from the **Open Images V7 validation set**
  (Google, images listed as CC BY 2.0, annotations CC BY 4.0). That is 24
  each of people, vehicles, animals and birds, plus 24 empty scenes, so false
  alarms have somewhere to happen. An empty scene has a human-verified
  building, tree or similar label, and no verified person, animal or vehicle
  label. The selection skips group boxes, depictions and rotated images.
  Author and licence are written to `raw/ATTRIBUTION.csv`.
- **Synthetic clips.** The photos are turned into short MP4 "camera clips".
  Each photo is held for 3 seconds with a little sensor noise, so dedup has
  near-duplicates to remove. Each clip gets a fake recording time.
- **Thermal-style clips.** A quarter of the clips are converted to grayscale
  and named `thermal_*`, some of them inverted to look "black-hot". This
  exercises the thermal path, but they are **not real thermal footage**. The
  demo turns thermal auto-detect off, because some Open Images photos are
  black-and-white.
- **Simulated labelling.** The human correction step is simulated by writing
  a Label Studio export from the Open Images ground truth. That export goes
  through the real `import` command.
- **Synthetic alert log.** A customer alert log is generated that fires
  whenever any object is present, which mimics a generic system that alerts
  on animals. It exercises the alert log comparison. The report labels it
  synthetic.
- **Pipeline.** Then train → evaluate → infer → report → export all run on
  CPU.

## 6. Assumptions where the brief was unclear

1. **Which brief.** An earlier, truncated brief described a different design
   (a ConvNeXt alert classifier and a review web page). I built this later,
   complete brief, which describes an object detector with Label Studio
   labelling. Nothing from the earlier one is included.
2. **One model for colour and thermal.** One model is trained per project
   across colour and thermal frames, and thermal frames are copied to three
   channels. If a customer has a lot of thermal footage, a separate project
   per camera type is the safer choice.
3. **"Fixed detection rate"** means pooled box-level recall over target
   classes, at a configurable target (default 90%), chosen on validation.
4. **A false alarm is counted as an event**: a run of consecutive frames,
   not each frame. Both the event count and the number of frames with false
   alarms are reported.
5. **The split is by footage duration, not clip count**, at 70/15/15 by
   default. See ingest above.
6. **Customer alert log format** is assumed to be
   `source_file,timestamp_s[,end_s,label]`, with times in seconds from the
   start of the clip.
7. **Label Studio, not CVAT.** Label Studio is Apache-2.0, and its JSON
   format carries "labelled, empty" explicitly.
8. **Images in one folder form one clip.** See ingest above.
9. **Frames are resized** so the longest side is at most
   `ingest.max_side`, default 1280, to keep storage and training time
   reasonable.

## 7. Tests (where a silent bug would give wrong numbers)

- **Split:** no clip in two splits, time order respected, proportions,
  small-clip edge cases, and a check against the real ingest output.
- **Metrics:** IoU, greedy matching, AP on hand-computed cases, threshold
  selection (highest threshold meeting target, ties, unreachable target, no
  ground truth), false-alarm event counting, and false alarms per hour,
  including zero hours.
- **Baseline:** alert log classification (true, false, unverifiable),
  filtering to test clips, file name matching, and event detection rate.
- **Supporting pieces:** the inference persistence filter, perceptual-hash
  dedup, label import validation, the report printing "not available" for
  missing values, and the licence check.
