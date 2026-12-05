# sitetune

sitetune takes one customer's camera footage and produces:

- a detector trained for that site
- an honest before/after evaluation
- a self-contained HTML report for the customer

Everything runs locally. A new customer needs a new project folder and a new
`project.yaml`, with no code changes.

The design, the detector choice and every definition behind the numbers are in
[PLAN.md](PLAN.md). Dependency licences are in [LICENSES.md](LICENSES.md).

---

## 1. Setup (one command)

You need some Python on the machine, any version, to bootstrap
[uv](https://docs.astral.sh/uv/). uv then downloads Python 3.11 and installs the
exact versions in `requirements.lock`.

Windows (PowerShell):

```powershell
.\setup.ps1
```

Linux / macOS:

```bash
./setup.sh
```

For an NVIDIA GPU, add `-Cuda` (Windows) or `--cuda` (Linux). This swaps in the
CUDA 12.4 builds of torch and torchvision.

The environment goes in `.venv/` inside the repo. To put it somewhere else, set
`SITETUNE_VENV` before running setup.

Then activate it:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS, run `source .venv/bin/activate` instead. Check the install with
`sitetune --help` and `pytest`.

## 2. Run the demo

```powershell
sitetune demo
```

This needs no customer data. On first run it downloads about 40 MB of Open Images
annotation files and 120 photos, then runs every stage on CPU in `demo_project/`.
A clean run, downloads included, took 18 minutes on the development laptop
(Ryzen 7 5700U, CPU only). About 5 minutes of that is training; re-runs reuse
the download cache.

The stages, in order:

| Step | What happens |
|---|---|
| data | 120 CC BY 2.0 photos: 24 each of person, vehicle, animal and bird, plus 24 empty scenes. They become 24 thirty-second MP4 "camera clips" with fake recording times. A quarter are grayscale `thermal_*` clips, which are **not real thermal**. |
| ingest | Samples 1 frame/s, removes near-duplicates and splits by recording time. |
| prelabel | Generic COCO detector proposals, written as Label Studio tasks. |
| import | The human correction step is **simulated** from the Open Images ground truth, as a Label Studio export, and imported through the real validator. |
| train | 12 epochs of Faster R-CNN MobileNetV3-320 on CPU. |
| evaluate | Threshold chosen on validation; test against the generic model and a **synthetic** customer alert log. |
| infer | One test clip becomes an annotated video plus an events file. |
| report | `demo_project/report/report.html` |
| export | `demo_project/export/model.onnx`, checked against PyTorch. |

Open `demo_project/report/report.html` to see what a customer receives.

**On the demo numbers.** The demo trains for a few minutes on fewer than 100 frames
of photos that look a lot like the generic model's own training data. The generic
model usually wins, and the report says so. Its job is to show the pipeline
working and the report reporting honestly, not to show a gain.

## 3. Start a real customer project

### 3.1 Create the project

```powershell
sitetune init projects\acme-pit3 --customer "Acme Mining" --site "Pit 3"
```

This creates `projects\acme-pit3\project.yaml` (fully commented) and an empty `raw\`.

### 3.2 Add the footage

Copy the customer's videos and images into `raw\`, in any subfolders. sitetune
only ever reads `raw\`.

- **Each video is one clip.** Images in the same folder are treated as one clip.
- **Recording times decide the split, so supply them.** Create
  `raw\recording_times.csv`:

  ```
  source,recorded_at
  north_gate/2026-04-01_0600.mp4,2026-04-01T06:00:00+08:00
  thermal_east/clip_017.mp4,2026-04-03T22:15:00+08:00
  ```

  `source` is the path relative to `raw\`. For image folders, use the folder path.
  Without this file the file's modified time is used. Ingest warns when that
  happens, and the report says so.

### 3.3 Edit `project.yaml`

The settings that change per customer:

| Setting | What to set |
|---|---|
| `classes.targets` | What should alert: `[person, vehicle]`, or `["leaking pipe"]` for a fault job. |
| `classes.distractors` | Look-alikes that cause false alarms at this site: `[kangaroo, bird, dust]`. They are labelled and trained on, but never alert. |
| `baseline.coco_class_map` | How the generic detector's COCO classes map to yours. Leave out classes with no COCO equivalent, such as a fault. The report then says the generic model cannot detect them. |
| `ingest.thermal.sources` | Globs that identify thermal cameras. `auto_detect` also catches clips with R = G = B. A colour camera in night IR mode looks the same and will be treated as thermal. |
| `model.arch` | `fasterrcnn_resnet50_fpn_v2` on a GPU, which is the default. `fasterrcnn_mobilenet_v3_large_320_fpn` for CPU smoke tests. |
| `evaluate.target_detection_rate` | The detection rate the alert threshold is set for. The default is 0.90. Agree this with the customer. |
| `baseline.alert_log` | The customer's alert log, if they have one: a CSV with `source_file,timestamp_s[,end_s,label]`, times in seconds from the start of the clip. |

### 3.4 Ingest

```powershell
sitetune ingest projects\acme-pit3
```

Check `frames\clips.csv`. Every clip is listed with its recording time, duration,
modality, frames kept and split. Check that each split has a sensible amount of
footage, and in particular that the test split covers conditions you care about,
such as night or dust.

### 3.5 Pre-label, then label in Label Studio

```powershell
sitetune prelabel projects\acme-pit3
```

This writes `labelling\tasks.json` with the generic model's boxes as suggestions,
plus `labelling\label_config.xml`. Label Studio (Apache-2.0) is a separate tool.
Install it in its own environment, not in sitetune's:

```powershell
python -m venv C:\tools\labelstudio
C:\tools\labelstudio\Scripts\pip install label-studio
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = "C:\path\to\projects\acme-pit3"
C:\tools\labelstudio\Scripts\label-studio start
```

Then in Label Studio, which opens at http://localhost:8080 and runs on your machine:

1. Create a project. Under **Labeling Setup → Custom template**, paste
   `labelling\label_config.xml`.
2. Under **Settings → Cloud Storage → Add Source Storage → Local files**, set the
   absolute path to the project's `frames` folder. Leave "treat every bucket
   object as a source file" off, and do not sync. This connection only gives
   Label Studio permission to serve the images.
3. **Import** `labelling\tasks.json`.
4. Label every frame. **Submit frames with nothing in them too.** A submitted
   frame with no boxes is a "labelled empty" frame, and empty frames are where
   false alarms are measured. Skipped or cancelled frames count as unlabelled.
5. **Export → JSON**.

Customer footage must not leave the machine, so check Label Studio's documentation
for how to switch off its usage analytics in the version you install.

Re-running `prelabel --run <run>` after a first training round gives better
suggestions for the next batch of labelling.

### 3.6 Import the labels

```powershell
sitetune import projects\acme-pit3 C:\Downloads\project-1-at-2026-04-10.json
```

The import checks every box against the class list and the frame size. Any problem
rejects the whole import and lists the problems, and nothing is written. You can
import several times: each frame keeps its latest labels.

### 3.7 Train, evaluate and report

```powershell
sitetune train projects\acme-pit3
```

```powershell
sitetune evaluate projects\acme-pit3
```

```powershell
sitetune report projects\acme-pit3
```

- **train** writes `runs\<timestamp>\`: `best.pt`, `last.pt`, `train_log.jsonl`,
  `config_used.yaml` and `run.json`. `runs\LATEST` points at the newest run.
  `evaluate`, `infer` and `export` use that run unless you pass `--run`.
- **evaluate** writes `eval\evaluation.json`, which holds every figure the report
  shows. It also writes `eval\data_summary.json`, `eval\examples.json` and the raw
  detections.
- **report** writes `report\report.html`, a single file you can email.

Before sending a report:

- Read the **Limitations** section. It is generated from the numbers, so for
  example a test set that is too small is called out there.
- Check that the test footage really represents the site. Each figure comes
  from that footage alone.
- If the site-tuned model did not beat the baseline, the report says so. Do not
  edit the HTML by hand. Fix the data or the model and re-run.

### 3.8 Run on new video, and export

```powershell
sitetune infer projects\acme-pit3 D:\footage\new_clip.mp4
```

```powershell
sitetune export projects\acme-pit3
```

- **infer** writes `infer\new_clip\annotated.mp4`, `events.csv` and `events.json`.
  An alert fires only after `infer.persistence_frames` consecutive detections, and
  closes after `infer.clear_frames` frames without one.
- **export** writes `export\model.onnx` and `export\model.json` (class index and
  input format). It writes `export\verification.json` comparing ONNX with PyTorch
  on test frames, and exits with code 1 if they disagree.

## 4. Re-running stages

Each stage reads only files written by earlier stages:

| Command | Reads | Writes |
|---|---|---|
| init | | project.yaml, raw/ |
| ingest | raw/, project.yaml | frames/, splits.json (replaced) |
| prelabel | frames/ | labelling/tasks.json, labelling/label_config.xml |
| import | Label Studio export, frames/manifest.csv | labels/labels.json (merged) |
| train | frames/, labels/ | a new runs/<timestamp>/ |
| evaluate | frames/, labels/, a run, alert log | eval/ (replaced) |
| infer | a run, eval/evaluation.json (threshold) | infer/<video>/ |
| report | eval/ | report/report.html |
| export | a run, frames/ | export/ |

Frame ids depend on the clip path and the timestamp. Re-ingesting with the same
footage and settings keeps the labels valid. If you change `sample_fps` or
`max_side`, or rename files, labels can stop matching, and ingest warns how many
were lost. After retraining, re-run evaluate and report: the report always
describes whichever run `evaluate` last measured.

## 5. Confidentiality

sitetune makes no network calls with customer data, and has no telemetry. Its only
network access is:

- downloading the pretrained torchvision weights from download.pytorch.org the
  first time a model architecture is used (set `TORCH_HOME` to choose where they
  are cached)
- the demo's Open Images download

Do not commit `projects/`; `.gitignore` already excludes it.

## 6. Development

```powershell
pytest
```

```powershell
python scripts\check_licenses.py
```

The tests cover the parts where a silent bug would give wrong numbers:

- the split: no clip in two splits, and time order
- the matching, AP and threshold selection
- false-alarm events and false alarms per hour
- the alert-log baseline
- the persistence filter
- label validation
- the report printing "not available" for missing values
- ONNX comparison, config validation, and a licence scan

The whole suite runs in about 10 seconds and needs no network or GPU.

Source lives in `src/sitetune/`, one module per stage:

| Module | What it holds |
|---|---|
| `metrics.py`, `baseline.py`, `splits.py` | Pure, tested logic behind every figure. |
| `config.py` | The commented `project.yaml` template, which is also the source of all defaults. |
| `detector.py` | Model construction and prediction for both the fine-tuned model and the COCO baseline. |

## 7. Troubleshooting

- **"No such file or directory" on Windows with long paths.** Paths over 260
  characters fail unless long paths are enabled. Keep projects near the drive
  root, set `SITETUNE_VENV` to a short path, or enable `LongPathsEnabled` in the
  registry.
- **TLS or certificate errors during setup** behind a corporate proxy or
  antivirus. The setup scripts already tell uv to use the operating system's
  certificate store (`UV_NATIVE_TLS=1`).
- **The ONNX export fails with "detects nothing"**. The model found nothing on
  any test frame. Train longer or check the labels first.
