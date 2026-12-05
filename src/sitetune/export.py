"""export: ONNX export of the trained detector, verified against PyTorch on real test frames.

The ONNX graph takes one float32 image [3, H, W] in [0, 1] (any H, W; thermal
frames repeated to 3 channels) and returns boxes [N, 4] xyxy pixels, labels [N]
(1-based index into the class list in export/model.json) and scores [N].

Tracing note: the graph must be traced on a real frame that produces
detections. Tracing on a frame with none bakes in shapes that fail at runtime.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from .config import load_config
from .detector import load_frame, load_run_model
from .ingest import load_manifest
from .project import Project, SitetuneError, write_json


def compare_outputs(pt: dict, ox: dict, box_tol: float, score_tol: float, floor: float) -> dict:
    """Compare PyTorch and ONNX detections for one frame. Pure function, unit-tested.

    Detections are paired by label and IoU-free nearest box after sorting by score. A detection present on
    one side only is acceptable only if its score is within score_tol of the score floor (it sits on the
    cut-off and either runtime may drop it).
    """
    def rows(d):
        return sorted(zip(d["scores"].tolist(), d["labels"].tolist(), d["boxes"].tolist()), key=lambda r: -r[0])

    a, b = rows(pt), rows(ox)
    unpaired_b = list(range(len(b)))
    max_box, max_score, problems = 0.0, 0.0, []
    for s, lab, box in a:
        best, best_d = None, None
        for j in unpaired_b:
            if b[j][1] != lab:
                continue
            d = max(abs(x - y) for x, y in zip(box, b[j][2]))
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is None or best_d > box_tol:
            if s - floor > score_tol:
                problems.append(f"PyTorch detection label {lab} score {s:.4f} has no ONNX counterpart")
            continue
        unpaired_b.remove(best)
        max_box = max(max_box, best_d)
        ds = abs(s - b[best][0])
        max_score = max(max_score, ds)
        if ds > score_tol:
            problems.append(f"label {lab}: score differs by {ds:.5f}")
    for j in unpaired_b:
        if b[j][0] - floor > score_tol:
            problems.append(f"ONNX detection label {b[j][1]} score {b[j][0]:.4f} has no PyTorch counterpart")
    return {"pytorch_detections": len(a), "onnx_detections": len(b), "max_box_diff_px": max_box,
            "max_score_diff": max_score, "ok": not problems, "problems": problems}


def export(project: Project, run: str | None = None, log=print) -> bool:
    import onnx
    import onnxruntime as ort

    cfg = load_config(project.config_path)
    xcfg = cfg["export"]
    floor = cfg["evaluate"]["score_floor"]
    run_dir = project.run_dir(run)
    model, classes, ckpt = load_run_model(run_dir, floor, torch.device("cpu"))

    frames = [f for f in load_manifest(project) if f["split"] == "test"] or load_manifest(project)
    tensors = [load_frame(project.root / f["path"]) for f in frames[: max(int(xcfg["verify_frames"]) * 4, 8)]]
    with torch.no_grad():
        counts = [len(model([t])[0]["boxes"]) for t in tensors]
    if max(counts) == 0:
        raise SitetuneError("the model detects nothing on the test frames; cannot trace a valid ONNX graph")
    trace_idx = int(np.argmax(counts))

    out_dir = project.export_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, ([tensors[trace_idx]],), str(onnx_path), opset_version=int(xcfg["opset"]),
                          input_names=["image"], output_names=["boxes", "labels", "scores"],
                          dynamic_axes={"image": {1: "height", 2: "width"}, "boxes": {0: "n"},
                                        "labels": {0: "n"}, "scores": {0: "n"}},
                          dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # verify on frames other than the trace frame first, so the check is not only on the traced input
    order = [i for i in range(len(tensors)) if i != trace_idx] + [trace_idx]
    checked = []
    for i in order[: int(xcfg["verify_frames"])]:
        with torch.no_grad():
            p = model([tensors[i]])[0]
        o = sess.run(None, {"image": tensors[i].numpy()})
        pt = {k: p[k].numpy() for k in ("boxes", "labels", "scores")}
        ox = {"boxes": o[0], "labels": o[1], "scores": o[2]}
        r = compare_outputs(pt, ox, float(xcfg["box_tolerance_px"]), float(xcfg["score_tolerance"]), floor)
        r["frame_id"] = frames[i]["frame_id"]
        checked.append(r)

    ok = all(r["ok"] for r in checked)
    write_json(out_dir / "model.json", {
        "run": run_dir.name, "arch": ckpt["arch"], "classes": classes,
        "label_index": {str(i + 1): c for i, c in enumerate(classes)},
        "input": "float32 [3, H, W], RGB in [0, 1]; thermal: one channel repeated 3 times",
        "outputs": ["boxes [N,4] xyxy pixels", "labels [N] (see label_index)", "scores [N]"],
        "score_floor_baked_in": floor, "opset": int(xcfg["opset"]),
    })
    write_json(out_dir / "verification.json", {
        "ok": ok, "tolerances": {"box_px": xcfg["box_tolerance_px"], "score": xcfg["score_tolerance"]},
        "trace_frame": frames[trace_idx]["frame_id"], "frames": checked,
    })
    for r in checked:
        log(f"  {r['frame_id']}: {r['pytorch_detections']} vs {r['onnx_detections']} detections, max box diff "
            f"{r['max_box_diff_px']:.2e}px, max score diff {r['max_score_diff']:.2e} -> {'OK' if r['ok'] else 'MISMATCH'}")
    log(f"  wrote {project.rel(onnx_path)}; verification {'passed' if ok else 'FAILED'} "
        f"({project.rel(out_dir / 'verification.json')})")
    return ok
