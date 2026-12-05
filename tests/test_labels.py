from sitetune.labels import label_config_xml, validate_export

MANIFEST = {
    "c/1": {"frame_id": "c/1", "path": "frames/c/t1.jpg", "width": 200, "height": 100},
    "c/2": {"frame_id": "c/2", "path": "frames/c/t2.jpg", "width": 200, "height": 100},
    "c/3": {"frame_id": "c/3", "path": "frames/c/t3.jpg", "width": 200, "height": 100},
}
CLASSES = ["person", "vehicle", "animal"]


def _box(x, y, w, h, cls="person", ow=200, oh=100):
    return {"type": "rectanglelabels", "from_name": "label", "to_name": "image", "original_width": ow,
            "original_height": oh, "value": {"x": x, "y": y, "width": w, "height": h, "rotation": 0,
                                             "rectanglelabels": [cls]}}


def _task(fid, result, cancelled=False, **kw):
    return {"id": fid, "data": {"frame_id": fid, **kw},
            "annotations": [{"id": 1, "was_cancelled": cancelled, "result": result}]}


def test_valid_export_converts_percent_to_pixels():
    frames, problems, stats = validate_export([_task("c/1", [_box(10, 20, 50, 30)])], MANIFEST, CLASSES)
    assert problems == []
    assert frames["c/1"]["boxes"] == [[20.0, 20.0, 120.0, 50.0]]
    assert frames["c/1"]["classes"] == ["person"]


def test_empty_annotation_is_labelled_empty_and_cancelled_is_unlabelled():
    tasks = [_task("c/1", []), _task("c/2", [_box(1, 1, 5, 5)], cancelled=True),
             {"id": 3, "data": {"frame_id": "c/3"}, "annotations": []}]
    frames, problems, stats = validate_export(tasks, MANIFEST, CLASSES)
    assert problems == []
    assert frames == {"c/1": {"boxes": [], "classes": []}}
    assert stats["labelled_empty"] == 1 and stats["unlabelled"] == 2


def test_frame_found_by_image_path_when_frame_id_missing():
    t = {"id": 9, "data": {"image": "/data/local-files/?d=frames/c/t2.jpg"}, "annotations": [{"result": []}]}
    frames, problems, _ = validate_export([t], MANIFEST, CLASSES)
    assert problems == [] and "c/2" in frames


def test_problems_are_reported():
    tasks = [
        _task("c/1", [_box(10, 10, 10, 10, cls="kangaroo")]),     # unknown class
        _task("c/2", [_box(95, 10, 20, 10)]),                       # off the right edge by 20 px
        _task("c/3", [_box(10, 10, 10, 10, ow=640, oh=480)]),       # image size mismatch
        _task("nope", []),                                           # not in manifest
        _task("c/1", []),                                            # duplicate frame
    ]
    _, problems, _ = validate_export(tasks, MANIFEST, CLASSES)
    text = "\n".join(problems)
    assert "kangaroo" in text and "outside" in text and "does not match" in text
    assert "not found" in text and "more than one task" in text


def test_zero_area_box_rejected_and_small_overflow_clipped():
    _, problems, _ = validate_export([_task("c/1", [_box(10, 10, 0, 10)])], MANIFEST, CLASSES)
    assert any("no area" in p for p in problems)
    frames, problems, _ = validate_export([_task("c/1", [_box(0, 0, 100.3, 100)])], MANIFEST, CLASSES)
    assert problems == [] and frames["c/1"]["boxes"][0][2] == 200.0


def test_latest_annotation_is_used():
    t = {"id": 1, "data": {"frame_id": "c/1"}, "annotations": [
        {"id": 1, "updated_at": "2026-01-01T00:00:00Z", "result": [_box(1, 1, 5, 5)]},
        {"id": 2, "updated_at": "2026-02-01T00:00:00Z", "result": []}]}
    frames, _, stats = validate_export([t], MANIFEST, CLASSES)
    assert frames["c/1"]["boxes"] == [] and stats["multiple_annotations"] == 1


def test_label_config_lists_every_class():
    xml = label_config_xml(["person", "leaking pipe"])
    assert '<Label value="person"' in xml and '<Label value="leaking pipe"' in xml
