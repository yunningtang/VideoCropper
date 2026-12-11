"""What following a window through hand-set single-frame boxes does to finished videos.

    python tools/motion_check.py P258 P479     # these videos (by name prefix)
    python tools/motion_check.py --all         # every finished video that has such boxes

Reads the workspace (ZC_WORKSPACE) and writes nothing into it: the per-frame paths are
computed into a temporary folder. For each video it prints, over the stretches where
hand-set single-frame boxes lie in a movement, how the crop behaves from frame to frame
now (segments.json, as rendered) and with this code:
  switches  times the crop changes between a hand-set box and an automatic one
  resizes   frames on which the crop's width changes by 2 px or more
  jerk      change of the crop's speed between frames, mean / largest (px)
and how many of those stretches were followed (the rest stay as they are).
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zoomcrop import motion, timeline  # noqa: E402
from zoomcrop.detect import iou  # noqa: E402

WORK = Path(os.environ.get("ZC_WORKSPACE") or ROOT / "workspace")
STEP = 1 / 30


def seg_at(segs, t):
    return next((s for s in segs if s["start"] <= t < s["end"]), None)


def behaviour(segs, spans):
    n = switches = resizes = 0
    total = worst = 0.0
    for a, b in spans:
        prev = vel = was_manual = width = None
        t = a - 0.2
        while t < b + 0.2:
            s = seg_at(segs, t)
            box = motion.box_at(s, t) if s else None
            t += STEP
            if not box:
                prev = vel = None
                continue
            manual = "manual" in s["flags"] and not s.get("path")
            if was_manual is not None and manual != was_manual:
                switches += 1
            if width is not None and abs((box[2] - box[0]) - width) >= 2:
                resizes += 1
            was_manual, width = manual, box[2] - box[0]
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            if prev is not None:
                v = (c[0] - prev[0], c[1] - prev[1])
                if vel is not None:
                    j = ((v[0] - vel[0]) ** 2 + (v[1] - vel[1]) ** 2) ** 0.5
                    total += j
                    worst = max(worst, j)
                    n += 1
                vel = v
            prev = c
    return {"switches": switches, "resizes": resizes, "jerk": round(total / max(1, n), 2), "worst": round(worst)}


def check(jdir: Path, experimenters, tmp: Path):
    job = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
    if job.get("status") != "done" or job.get("child_pid") is None:
        return None
    analysis = json.loads((jdir / "analysis.json").read_text(encoding="utf-8"))
    others = {p["id"] for p in job["participants"] if p["id"] != job["child_pid"]
              and (p.get("face") or timeline.is_experimenter(p, experimenters))}
    built = timeline.build(analysis, job["child_pid"], job.get("overrides") or [], others)
    found = [(i, j) for i, j in motion.runs(built) if any(motion._anchor(s) for s in built[i + 1:j])]
    if not found:
        return None
    spans = [(built[i]["end"], built[j]["start"]) for i, j in found]
    anchors = [s for i, j in found for s in built[i + 1:j] if motion._anchor(s)]
    cache = tmp / (job["id"] + ".json")
    if (jdir / "motion.json").exists():
        shutil.copy(jdir / "motion.json", cache)
    new = motion.refine(job["src"], built, cache)
    followed = sum(1 for a, b in spans if any(s.get("path") and s["start"] <= a + 1e-3 and s["end"] >= b - 1e-3 for s in new))
    agree = []
    for s in anchors:
        t = (s["start"] + s["end"]) / 2
        q = seg_at(new, t)
        if q and q.get("path"):
            agree.append(iou(motion.box_at(q, t), s["box"]))
    try:
        old = json.loads((jdir / "segments.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = built
    return {"name": job["name"], "confirmed": bool(job.get("reviewed")), "stretches": len(spans), "followed": followed,
            "seconds": round(sum(b - a for a, b in spans), 1), "anchors": len(anchors),
            "anchor_iou_min": round(min(agree), 2) if agree else None,
            "now": behaviour(old, spans), "new": behaviour(new, spans)}


def main(argv):
    want = [a for a in argv if not a.startswith("-")]
    try:
        experimenters = json.loads((WORK / "settings.json").read_text(encoding="utf-8")).get("experimenters", [])
    except (OSError, ValueError):
        experimenters = []
    tmp = Path(tempfile.mkdtemp(prefix="motion_check_"))
    tot = {"videos": 0, "stretches": 0, "followed": 0}
    try:
        for f in sorted((WORK / "jobs").glob("*/job.json")):
            name = json.loads(f.read_text(encoding="utf-8")).get("name", "")
            if not ("--all" in argv or any(name.startswith(w) for w in want)):
                continue
            try:
                r = check(f.parent, experimenters, tmp)
            except Exception as e:  # one unreadable video must not stop the rest
                print(f"{name[:18]:18} error {e!r}"[:200], flush=True)
                continue
            if r is None:
                continue
            tot["videos"] += 1
            tot["stretches"] += r["stretches"]
            tot["followed"] += r["followed"]
            print(f"{r['name'][:18]:18} {'C' if r['confirmed'] else ' '} stretches {r['followed']}/{r['stretches']} followed, "
                  f"{r['seconds']}s, {r['anchors']} hand boxes (path on them: IoU >= {r['anchor_iou_min']}) | "
                  f"now {r['now']} | new {r['new']}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("total", tot, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
