"""Batch self-check: does the cropped box agree with an independent look at the frame?

    python tools/selfcheck.py [--step 2] [--workers 3] [--only P475 P478 ...]

For every finished video, one frame every `step` seconds is decoded and both tile
finders (learned model + geometric) are run on it afresh. The box the timeline chose
for that moment is compared with what they see: agreement means some found tile
overlaps it by IoU >= 0.7. Moments without agreement are listed per video in
workspace/jobs/<id>/selfcheck.json, and a one-line-per-video table goes to
workspace/selfcheck_summary.csv. The batch score (share of moments in agreement) is
the number to watch after any change to the algorithm: it is measured on every video
you have, not on a handful of benchmarks.

A moment with no box (the child marked as absent) counts as disagreement only when
the finders see a tile of the child's usual size there.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JOBS = ROOT / "workspace" / "jobs"
AGREE_IOU = 0.7


def check_job(jdir: str, step: float) -> dict:
    import av
    import cv2
    from zoomcrop import motion
    from zoomcrop.detect import find_tiles, iou
    from zoomcrop.tiledet import TileDetector, merge

    d = Path(jdir)
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    segs = json.loads((d / "segments.json").read_text(encoding="utf-8"))
    det = TileDetector() if TileDetector.available() else None
    boxes = [s["box"] for s in segs if s.get("box")]
    usual = None
    if boxes:
        ws = sorted(b[2] - b[0] for b in boxes)
        hs = sorted(b[3] - b[1] for b in boxes)
        usual = (ws[len(ws) // 2], hs[len(hs) // 2])
    n = agree = 0
    doubtful = []
    with av.open(job["src"]) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        nxt = 0.5
        for fr in c.decode(v):
            t = fr.time
            if t is None or t < nxt:
                continue
            nxt = t + step
            n += 1
            bgr = fr.to_ndarray(format="bgr24")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            # every box any finder sees: the merge can drop the right one (a model box
            # cut in two beats the geometric whole), and that is not the timeline's fault
            geo = find_tiles(gray)
            tiles = list(geo)
            if det is not None:
                learned = det.detect(bgr, gray)
                tiles += learned + merge(learned, geo)
            seg = next((s for s in segs if s["start"] <= t < s["end"]), None)
            b = motion.box_at(seg, t) if seg else None
            if b is None:
                # absent: fine unless a tile of the child's usual size is right there
                seen = usual and any(abs((tl.x1 - tl.x0) - usual[0]) <= 0.15 * usual[0]
                                     and abs((tl.y1 - tl.y0) - usual[1]) <= 0.15 * usual[1] for tl in tiles)
                if seen:
                    doubtful.append([round(t, 2), None, 0.0])
                else:
                    agree += 1
                continue
            best = max((iou(b, tl.box) for tl in tiles), default=0.0)
            if best >= AGREE_IOU:
                agree += 1
            else:
                doubtful.append([round(t, 2), b, round(best, 2)])
    out = {"step": step, "frames": n, "agree": agree, "score": round(agree / n, 4) if n else None,
           "doubtful": doubtful, "rev": job.get("rev"), "checked": time.strftime("%Y-%m-%d %H:%M")}
    (d / "selfcheck.json").write_text(json.dumps(out), encoding="utf-8")
    return {"name": job["name"], "id": job["id"], **{k: out[k] for k in ("frames", "agree", "score")},
            "doubtful_s": round(len(doubtful) * step, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="video name prefixes")
    args = ap.parse_args()
    jobs = []
    for p in sorted(JOBS.glob("*/job.json")):
        job = json.loads(p.read_text(encoding="utf-8"))
        if job.get("status") != "done" or not (p.parent / "segments.json").exists():
            continue
        if args.only and not any(job["name"].startswith(x) for x in args.only):
            continue
        if not Path(job["src"]).exists():
            continue
        jobs.append(p.parent)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(check_job, str(d), args.step): d for d in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                print(f"  {futs[f].name}: failed: {e}", flush=True)
                continue
            rows.append(r)
            print(f"  {r['name']:<22} {r['score'] * 100 if r['score'] is not None else 0:5.1f}%  doubtful {r['doubtful_s']:6.1f}s of {r['frames'] * args.step:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["score"] if r["score"] is not None else 0))
    out = ROOT / "workspace" / "selfcheck_summary.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "job", "frames", "agree", "score", "doubtful_s"])
        for r in rows:
            w.writerow([r["name"], r["id"], r["frames"], r["agree"], r["score"], r["doubtful_s"]])
    tot = sum(r["frames"] for r in rows)
    agr = sum(r["agree"] for r in rows)
    print(f"\n{len(rows)} videos, {tot} moments, batch score {100 * agr / tot if tot else 0:.1f}%  "
          f"({time.time() - t0:.0f}s)\nworst: " + ", ".join(f"{r['name']} {r['score'] * 100:.0f}%" for r in rows[:8]))
    print(f"table: {out}")


if __name__ == "__main__":
    main()
