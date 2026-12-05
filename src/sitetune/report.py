"""report: a self-contained HTML report for the customer.

Rule: every figure comes from eval/evaluation.json or eval/data_summary.json
through the formatters below. Nothing is hard-coded, estimated or invented; a
missing value prints as "not available". Wording that compares numbers
("fewer", "more") is derived from the numbers themselves.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .project import Project, SitetuneError, read_json

NA = "not available"


# --- formatters (unit-tested) ---------------------------------------------------

def fmt_pct(v) -> str:
    return NA if v is None else f"{100 * v:.1f}%"


def fmt_num(v, digits: int = 1) -> str:
    if v is None:
        return NA
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.{digits}f}"


def fmt_int(v) -> str:
    return NA if v is None else f"{int(v):,}"


def fmt_hours(h) -> str:
    if h is None:
        return NA
    if h < 1:
        return f"{h * 60:.1f} minutes"
    return f"{h:.1f} hours"


def fmt_score(v) -> str:
    return NA if v is None else f"{v:.3f}"


def fmt_time(iso) -> str:
    if not iso:
        return NA
    try:
        dt = datetime.fromisoformat(str(iso))
    except ValueError:
        return esc(iso)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    return dt.strftime("%Y-%m-%d %H:%M")


def esc(s) -> str:
    return html.escape(str(s)) if s is not None else NA


def compare_phrase(ours, theirs, lower_is_better: bool, unit: str) -> str:
    """'fewer'/'more'/'the same' wording derived from the two numbers."""
    if ours is None or theirs is None:
        return f"a comparison of {unit} is {NA}"
    if abs(ours - theirs) < 1e-9:
        return f"the same {unit}"
    better = (ours < theirs) if lower_is_better else (ours > theirs)
    if lower_is_better:
        word = "fewer" if ours < theirs else "more"
    else:
        word = "higher" if ours > theirs else "lower"
    return f"{word} {unit} ({'better' if better else 'worse'})"


# --- images ------------------------------------------------------------------------

def _font():
    try:
        return ImageFont.load_default(size=13)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def draw_frame(path: Path, gt: list[dict], dets: list[dict] | None, title: str, max_w: int = 440) -> str:
    img = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(img)
    f = _font()
    for g in gt:
        d.rectangle(g["box"], outline=(255, 255, 255), width=2)
        d.text((g["box"][0] + 3, g["box"][3] - 16), f"truth: {g['class']}", fill=(255, 255, 255), font=f)
    for det in dets or []:
        col = (40, 200, 90) if det["matched"] else (235, 40, 40)
        d.rectangle(det["box"], outline=col, width=3)
        d.text((det["box"][0] + 3, max(0, det["box"][1] - 15)), f"{det['class']} {det['score']:.2f}", fill=col, font=f)
    d.rectangle([0, 0, img.width, 18], fill=(20, 20, 20))
    d.text((5, 2), title, fill=(255, 255, 255), font=f)
    if img.width > max_w:
        img = img.resize((max_w, round(img.height * max_w / img.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --- sections ------------------------------------------------------------------------

CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 20px;color:#1d2330;line-height:1.5}
h1{margin-bottom:0}h2{margin-top:36px;border-bottom:2px solid #e3e6ec;padding-bottom:4px}
.sub{color:#5b6475;margin-top:4px}
.banner{background:#fff4d6;border:1px solid #e8c766;padding:10px 14px;border-radius:6px;margin:14px 0}
.warn{background:#fdecec;border:1px solid #e3a1a1;padding:10px 14px;border-radius:6px;margin:14px 0}
.cards{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}
.card{flex:1;min-width:260px;border:1px solid #e3e6ec;border-radius:8px;padding:14px 16px}
.card h3{margin:0 0 8px 0;font-size:15px;color:#5b6475;font-weight:600}
.pair{display:flex;gap:20px}.pair div{flex:1}.big{font-size:28px;font-weight:700}.lab{font-size:13px;color:#5b6475}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:10px 0;font-size:14px}
th,td{border-bottom:1px solid #e3e6ec;padding:6px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
th{background:#f5f6f9}
.ex{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0 22px 0}.ex img{border-radius:4px;max-width:100%}
.cap{font-size:13px;color:#3b4252;margin:2px 0 4px 0}
.small{font-size:12px;color:#5b6475}
ul.lim li{margin-bottom:6px}
"""


def _headline(ev: dict) -> str:
    ours = ev["models"]["fine_tuned"]
    gen = ev["models"].get("generic_pretrained")
    ot = ours["test"]
    target = ev["settings"]["target_detection_rate"]
    parts = ['<div class="cards">']
    gt = gen["test"] if gen else {}
    parts.append(f"""<div class="card"><h3>False alarms per hour of test footage</h3><div class="pair">
<div><div class="big">{fmt_num(gt.get('false_alarms_per_hour'))}</div><div class="lab">generic detector (before)</div></div>
<div><div class="big">{fmt_num(ot['false_alarms_per_hour'])}</div><div class="lab">site-tuned model (after)</div></div></div></div>""")
    parts.append(f"""<div class="card"><h3>Detection rate on test footage (target objects found)</h3><div class="pair">
<div><div class="big">{fmt_pct(gt.get('detection_rate'))}</div><div class="lab">generic detector (before)</div></div>
<div><div class="big">{fmt_pct(ot['detection_rate'])}</div><div class="lab">site-tuned model (after)</div></div></div></div>""")
    parts.append("</div>")
    if gen:
        sentence = (f"On held-out test footage that neither model was tuned on, the site-tuned model raised "
                    f"{compare_phrase(ot['false_alarms_per_hour'], gt.get('false_alarms_per_hour'), True, 'false alarms per hour')} "
                    f"than the generic detector, with a "
                    f"{compare_phrase(ot['detection_rate'], gt.get('detection_rate'), False, 'detection rate')}.")
    else:
        sentence = "No generic-detector baseline was configured, so no before/after comparison is available."
    parts.append(f"<p>{esc(sentence)}</p>")
    parts.append(f"<p>Each model's alert threshold was set on separate validation footage so that it finds at least "
                 f"{fmt_pct(target)} of target objects there; the figures above are from test footage only. "
                 f"Test footage evaluated: {fmt_hours(ev['test_footage']['hours_evaluated'])} "
                 f"({fmt_int(ev['test_footage']['clips_evaluated_for_false_alarms'])} clips).</p>")
    for key, label in (("fine_tuned", "site-tuned model"), ("generic_pretrained", "generic detector")):
        m = ev["models"].get(key)
        if m and not m["threshold"]["reached"]:
            parts.append(f'<div class="warn">The {label} could not reach the target detection rate of '
                         f'{fmt_pct(target)} on validation footage at any threshold (best: '
                         f'{fmt_pct(m["threshold"]["recall"])}). Its figures are reported at its lowest '
                         f'threshold and are not a like-for-like comparison.</div>')
    return "\n".join(parts)


def _alert_log_section(ev: dict) -> str:
    a = ev.get("alert_log")
    if not a:
        return ""
    ours = ev["models"]["fine_tuned"]["test"]
    syn = ('<div class="banner">The alert log used here is <b>synthetic</b>, generated for the demo to show how '
           'this comparison works. It is not output from any real system.</div>') if a.get("synthetic") else ""
    return f"""<h2>Compared with your current system's alert log</h2>{syn}
<p>Your system's alerts on the test footage were checked against our labelled frames: an alert is <i>true</i> if a
target object is in view within {fmt_num(a.get('match_seconds'))} seconds of it, <i>false</i> if the labelled footage
around it contains no target, and <i>unverifiable</i> if no labelled footage covers that time.</p>
<div class="tw"><table><tr><th>System</th><th>False alarms per hour</th><th>Target events detected</th><th>True alerts</th><th>False alarms</th><th>Unverifiable</th></tr>
<tr><td>Your current system</td><td>{fmt_num(a.get('false_alarms_per_hour'))}</td>
<td>{fmt_int(a.get('events_detected_by_alert_log'))} of {fmt_int(a.get('target_events'))} ({fmt_pct(a.get('event_detection_rate_alert_log'))})</td>
<td>{fmt_int(a.get('true_alerts'))}</td><td>{fmt_int(a.get('false_alarms'))}</td><td>{fmt_int(a.get('unverifiable_alerts'))}</td></tr>
<tr><td>Site-tuned model</td><td>{fmt_num(ours.get('false_alarms_per_hour'))}</td>
<td>{fmt_int(a.get('events_detected_by_model'))} of {fmt_int(a.get('target_events'))} ({fmt_pct(a.get('event_detection_rate_model'))})</td>
<td colspan="3" class="small">counted per event, see "How we measured"</td></tr></table></div>
<p class="small">Alerts in the log: {fmt_int(a.get('alerts_total'))}; on fully labelled test footage:
{fmt_int(a.get('alerts_evaluated'))}; outside the test period: {fmt_int(a.get('alerts_outside_test'))}; in test clips that
were not fully labelled: {fmt_int(a.get('alerts_in_excluded_clips'))}; naming files we did not receive:
{fmt_int(a.get('alerts_unmatched_source'))}.</p>"""


def _class_table(ev: dict) -> str:
    ours = ev["models"]["fine_tuned"]["test"]["per_class"]
    gen = ev["models"].get("generic_pretrained")
    targets = set(ev["settings"]["targets"])
    rows = []
    for c, o in ours.items():
        g = gen["test"]["per_class"].get(c) if gen else None
        if g is None:
            gcells = f"<td>{NA}</td><td>{NA}</td><td>{NA}</td>"
        elif g.get("not_detectable"):
            gcells = '<td colspan="3">cannot detect this class</td>'
        else:
            gcells = f"<td>{fmt_score(g['ap50'])}</td><td>{fmt_pct(g['precision'])}</td><td>{fmt_pct(g['recall'])}</td>"
        role = "alert" if c in targets else "look-alike (never alerts)"
        rows.append(f"<tr><td>{esc(c)}</td><td>{role}</td><td>{fmt_int(o['n_gt'])}</td><td>{fmt_score(o['ap50'])}</td>"
                    f"<td>{fmt_pct(o['precision'])}</td><td>{fmt_pct(o['recall'])}</td>{gcells}</tr>")
    return f"""<h2>Per-class results (test footage)</h2>
<p>Precision: of the boxes a model drew, the share that were right. Recall: of the real objects, the share found.
Both at each model's alert threshold. AP@0.5 summarises precision and recall over all thresholds (1.000 is perfect).</p>
<div class="tw"><table><tr><th>Class</th><th>Role</th><th>Objects in test</th><th>Ours AP@0.5</th><th>Ours precision</th><th>Ours recall</th>
<th>Generic AP@0.5</th><th>Generic precision</th><th>Generic recall</th></tr>{''.join(rows)}</table></div>
<p class="small">Alert thresholds: site-tuned {fmt_score(ev['models']['fine_tuned']['threshold']['threshold'])},
generic {fmt_score(gen['threshold']['threshold']) if gen else NA}. Mean AP@0.5: site-tuned
{fmt_score(ev['models']['fine_tuned']['test']['map50'])}, generic {fmt_score(gen['test']['map50']) if gen else NA}
(generic averaged over the classes it can detect).</p>"""


def _examples(project: Project, ex: dict) -> str:
    out = ["<h2>Examples</h2>",
           "<p class='small'>White boxes: our labelled truth. Green: correct detection. Red: false detection. Only "
           "detections at or above each model's alert threshold are drawn.</p>",
           "<h3>False alarms the site-tuned model removed</h3>"]
    removed = ex.get("false_alarms_removed") or []
    if not removed:
        out.append("<p>None in the test footage: there was no frame where the generic detector raised a false alarm "
                   "and the site-tuned model did not.</p>")
    for e in removed:
        p = project.root / e["path"]
        out.append(f"<div class='cap'>{esc(e['what'])}</div><div class='ex'>"
                   f"<img src='{draw_frame(p, e['gt'], e.get('baseline'), 'generic detector')}'>"
                   f"<img src='{draw_frame(p, e['gt'], e.get('ours'), 'site-tuned model')}'></div>")
    out.append("<h3>Remaining failures of the site-tuned model</h3>")
    fails = ex.get("remaining_failures") or []
    if not fails:
        out.append("<p>None in the test footage.</p>")
    for e in fails:
        p = project.root / e["path"]
        out.append(f"<div class='cap'>{esc(e['what'])}</div><div class='ex'>"
                   f"<img src='{draw_frame(p, e['gt'], e.get('ours'), 'site-tuned model')}'></div>")
    return "\n".join(out)


def _data_section(ds: dict) -> str:
    classes = ds["classes"]["targets"] + ds["classes"]["distractors"]
    head = "".join(f"<th>{esc(c)} boxes</th>" for c in classes)
    rows = []
    names = {"train": "Training", "val": "Validation (threshold choice)", "test": "Test (all figures above)"}
    for s in ("train", "val", "test"):
        v = ds["splits"][s]
        cells = "".join(f"<td>{fmt_int(v['boxes_per_class'].get(c))}</td>" for c in classes)
        rows.append(f"<tr><td>{names[s]}</td><td>{fmt_int(v['clips'])}</td><td>{fmt_hours(v['hours'])}</td>"
                    f"<td>{fmt_int(v['frames_labelled'])}</td><td>{fmt_int(v['frames_labelled_empty'])}</td>"
                    f"<td>{fmt_int(v['clips_colour'])} / {fmt_int(v['clips_thermal'])}</td>{cells}</tr>")
    period = "".join(f"<li>{names[s]}: {fmt_time(ds['splits'][s]['recorded_from'])} to {fmt_time(ds['splits'][s]['recorded_to'])}</li>"
                     for s in ("train", "val", "test"))
    return f"""<h2>Data used</h2>
<p>Footage was sampled at {fmt_num(ds['sample_fps'], 2)} frames per second and near-identical consecutive frames were
removed. The footage was split by recording time, whole clips at a time: the earliest for training, the next for
choosing the alert threshold, and the latest for testing. No clip contributes to more than one part, so the test
results come from footage the model never saw.</p>
<div class="tw"><table><tr><th>Part</th><th>Clips</th><th>Footage</th><th>Labelled frames</th><th>of which empty</th><th>Colour / thermal clips</th>{head}</tr>
{''.join(rows)}</table></div><p>Recording periods:</p><ul>{period}</ul>
<p>Alert classes: {esc(', '.join(ds['classes']['targets']))}. Look-alikes the model learns to ignore:
{esc(', '.join(ds['classes']['distractors']) or 'none')}.</p>"""


def _method_section(ev: dict) -> str:
    s = ev["settings"]
    return f"""<h2>How we measured</h2><ul>
<li>A detection is correct when its box overlaps a labelled object of the same class by at least
{fmt_pct(s['iou_threshold'])} (intersection over union).</li>
<li>Detection rate: the share of labelled target objects ({esc(', '.join(s['targets']))}) found at the alert threshold.</li>
<li>A false alarm is a target detection that matches no labelled object of that class, including one on an animal,
bird or other look-alike. Consecutive frames with a false alarm count as one false alarm, because that is how an
operator experiences it.</li>
<li>False alarms per hour = false alarms on the test footage divided by the hours of test footage. Only test clips
whose frames were all labelled are counted.</li>
<li>Target events (used when comparing with an alert log): a stretch of consecutive frames with a target in view.
An event counts as detected if an alert overlaps it.</li>
<li>The alert threshold for each model was chosen on validation footage only, as the highest threshold that finds at
least {fmt_pct(s['target_detection_rate'])} of target objects there.</li></ul>"""


def limitations(ev: dict, ds: dict) -> list[str]:
    """Plain-language limitations; every number here is read from the evaluation files."""
    out = []
    ours = ev["models"]["fine_tuned"]["test"]
    gen = ev["models"].get("generic_pretrained")
    test = ds["splits"]["test"]
    if ev["project"].get("demo"):
        out.append("This is a demonstration on public photos (Open Images) assembled into synthetic clips. It says "
                   "nothing about performance at any real site. The 'thermal' clips are grayscale photos, not thermal "
                   "footage.")
    out.append(f"All figures come from {fmt_int(test['clips'])} test clips ({fmt_hours(test['hours'])}) recorded between "
               f"{fmt_time(test['recorded_from'])} and {fmt_time(test['recorded_to'])}. Performance in other seasons, weather or "
               f"lighting, or after cameras are moved or replaced, may differ.")
    n_obj = ours.get("target_objects")
    if n_obj is not None and n_obj < 50:
        out.append(f"The test footage contains only {fmt_int(n_obj)} labelled target objects, so these figures could "
                   f"change noticeably with more footage. Treat them as indicative, not precise.")
    fa_counts = [ours.get("false_alarm_events")] + ([gen["test"].get("false_alarm_events")] if gen else [])
    if any(c is not None and c < 10 for c in fa_counts):
        shown = " and ".join(fmt_int(c) for c in fa_counts)
        out.append(f"The false-alarm rates rest on few false alarms ({shown}) in "
                   f"{fmt_hours(ev['test_footage']['hours_evaluated'])} of footage; a small change in count moves the "
                   f"hourly rate a lot.")
    for key, label in (("fine_tuned", "site-tuned model"), ("generic_pretrained", "generic detector")):
        m = ev["models"].get(key)
        if m and not m["threshold"]["reached"]:
            out.append(f"The {label} did not reach the target detection rate on validation footage "
                       f"({esc(m['threshold'].get('reason') or '')}).")
    if ev["test_footage"]["excluded_clips"]:
        out.append(f"{fmt_int(len(ev['test_footage']['excluded_clips']))} test clip(s) were not fully labelled and are "
                   f"left out of the false-alarm rate.")
    if gen and gen.get("classes_not_detectable"):
        out.append(f"The generic detector has no class for {esc(', '.join(gen['classes_not_detectable']))}; it cannot "
                   f"find these at all, which counts against its detection rate.")
    a = ev.get("alert_log")
    if a:
        if a.get("unverifiable_alerts"):
            out.append(f"{fmt_int(a['unverifiable_alerts'])} of your system's alerts could not be checked because no "
                       f"labelled footage covers their time.")
        if a.get("alerts_unmatched_source"):
            out.append(f"{fmt_int(a['alerts_unmatched_source'])} alerts name video files we did not receive and are "
                       f"not included.")
    if test.get("clips_thermal", 0) == 0 and sum(ds["splits"][s]["clips_thermal"] for s in ds["splits"]) > 0:
        out.append("No thermal footage fell in the test period, so thermal performance is not measured here.")
    if sum(ds["splits"][s]["clips_thermal"] for s in ds["splits"]) == 0:
        out.append("No thermal footage was used; these results apply to colour cameras only.")
    if ds.get("recording_time_sources", {}).get("file_mtime"):
        out.append(f"For {fmt_int(ds['recording_time_sources']['file_mtime'])} clip(s) the recording time was taken "
                   f"from the file's modified date, which may not be when it was recorded; this affects which clips "
                   f"were used for testing.")
    out.append(f"Footage is examined at {fmt_num(ds['sample_fps'], 2)} frames per second, so very brief events between "
               f"sampled frames are not counted for either model.")
    out.append("The labelled truth was produced by our team. Labelling mistakes affect every figure in this report, for "
               "both models equally.")
    return out


def build_report(project: Project, log=print) -> Path:
    ev_path = project.require(project.eval_dir / "evaluation.json", "Run `sitetune evaluate` first.")
    ds_path = project.require(project.eval_dir / "data_summary.json", "Run `sitetune evaluate` first.")
    ev = read_json(ev_path)
    ds = read_json(ds_path)
    ex = read_json(project.eval_dir / "examples.json") if (project.eval_dir / "examples.json").exists() else {}
    sha = hashlib.sha256(ev_path.read_bytes()).hexdigest()
    p = ev["project"]
    demo = ('<div class="banner"><b>Demonstration report.</b> Built from public Open Images photos turned into '
            'synthetic clips. The numbers show how the report works and say nothing about any customer site.</div>'
            if p.get("demo") else "")
    run = ev.get("run", {})
    body = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Detection results: {esc(p['customer'])}, {esc(p['site'])}</title><style>{CSS}</style></head><body>
<h1>Detection results</h1><div class="sub">{esc(p['customer'])}, {esc(p['site'])}. Evaluated {esc(ev['generated_at'][:10])}.</div>
{demo}
<h2>Summary</h2>{_headline(ev)}
{_alert_log_section(ev)}
{_class_table(ev)}
{_examples(project, ex)}
{_data_section(ds)}
{_method_section(ev)}
<h2>Limitations</h2><ul class="lim">{''.join(f'<li>{x}</li>' for x in limitations(ev, ds))}</ul>
<hr><p class="small">Every figure in this report is read from <code>eval/evaluation.json</code> (SHA-256 {sha}) and
<code>eval/data_summary.json</code>. Model run {esc(run.get('run'))}, architecture {esc(run.get('arch'))}, best epoch
{esc(run.get('best_epoch'))}. Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by sitetune.</p>
</body></html>"""
    out = project.report_dir / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    log(f"  wrote {project.rel(out)} ({out.stat().st_size // 1024} KB, self-contained)")
    return out
