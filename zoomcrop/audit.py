"""Looks at every frame of every finished crop and lists the moments that look wrong.

    python -m zoomcrop.audit            # every finished video not audited at its current revision
    python -m zoomcrop.audit P084 V008  # only these (name prefixes), audited again

Nothing is changed: each video gets an audit.json next to its job.json, and the list is
printed. What is looked for, in the file a research assistant would export:

flash     a few frames that show something else, with the same picture before and after:
          the window moved and the crop followed late, or jumped away and back
white     the crop shows a blank or slide-like picture
black     the crop is black although the timeline has a box there
gap       the timeline has no box (the page already marks these "No child")
no_face   a long stretch without a face in the crop
adult     the face in the crop matches a remembered experimenter
off_tile  the crop is not on the window the analysis found for the child
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("ZC_WORKSPACE") or ROOT / "workspace")
JOBDIR = WORK / "jobs"

TW, TH = 64, 36       # every frame is compared at this size
FLASH_DIFF = 26.0     # mean grey difference that makes a frame "another picture"
FLASH_BACK = 0.45     # ... and how close (as a share of that) the picture after it is to the one before
FLASH_MAX_S = 1.5
FACE_EVERY_S = 1.0
NO_FACE_S = 8.0
ADULT_SHARE = 0.6     # of the faces seen; a child is often taken for some adult on a few small, soft frames
NEAR_MOVE_S = 0.6     # a flash this close to a change of the crop box is the crop being in the wrong place
OFF_TILE_S = 2.0
VERSION = 2           # bumped when what is looked for changes: every video is audited again


def _runs(flags, times, min_s=0.0):
    """[(start, end)] of consecutive true flags."""
    out, a = [], None
    for i, f in enumerate(flags):
        if f and a is None:
            a = i
        if a is not None and (not f or i == len(flags) - 1):
            b = i if f else i - 1
            end = times[b + 1] if b + 1 < len(times) else times[b]
            if end - times[a] >= min_s:
                out.append((round(times[a], 3), round(end, 3)))
            a = None
    return out


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def audit(jid: str) -> dict:
    d = JOBDIR / jid
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    segs = json.loads((d / "segments.json").read_text(encoding="utf-8"))
    try:
        settings = json.loads((WORK / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}
    from .analyze import FACE_SAME, FaceReader
    reader = FaceReader()
    known = [(e["name"], np.asarray(e["vectors"], np.float32)) for e in settings.get("known_faces") or []
             if e.get("model") == FaceReader.MODEL and e.get("vectors")]

    times, thumbs, face_t, face_ok, adult = [], [], [], [], {}
    next_face = 0.0
    with av.open(job["output"]) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for fr in c.decode(v):
            t = float(fr.time or 0.0)
            times.append(t)
            thumbs.append(fr.reformat(width=TW, height=TH, format="gray").to_ndarray()[:TH, :TW])
            if t >= next_face:
                next_face = t + FACE_EVERY_S
                bgr = fr.to_ndarray(format="bgr24")
                feat, _, _ = reader.read(bgr, [0, 0, bgr.shape[1], bgr.shape[0]])
                face_t.append(t)
                face_ok.append(feat is not None)
                if feat is not None and known:
                    f = np.asarray(feat, np.float32).ravel()
                    f /= max(1e-6, float(np.linalg.norm(f)))
                    for name, vec in known:
                        sim = float((vec @ f / np.maximum(1e-6, np.linalg.norm(vec, axis=1))).max())
                        if sim >= FACE_SAME:
                            adult.setdefault(name, []).append(round(t, 1))
    n = len(times)
    issues = []
    if n < 3:
        return {"id": jid, "name": job["name"], "rev": job.get("output_rev"), "frames": n,
                "issues": [{"kind": "empty", "start": 0, "end": 0, "detail": "no frames in the output"}]}
    T = np.asarray(thumbs, np.float32)
    mean = T.reshape(n, -1).mean(1)
    std = T.reshape(n, -1).std(1)
    bright = (T.reshape(n, -1) > 228).mean(1)

    def seg_at(t):
        return next((s for s in segs if s["start"] <= t < s["end"]), None)

    # moments at which the crop box changes. A child who moves, or holds something up to
    # the camera, also makes the picture jump; the crop is only at fault around these
    moves = [b["start"] for a, b in zip(segs, segs[1:]) if a.get("box") != b.get("box")]
    moves += [t for s in segs for t, _ in (s.get("path") or [])]

    def near_move(a, b):
        return any(a - NEAR_MOVE_S <= m <= b + NEAR_MOVE_S for m in moves)

    # black / gap
    dark = (mean < 24) & (std < 5)
    for a, b in _runs(dark, times, 0.1):
        s = seg_at((a + b) / 2)
        kind = "gap" if s is None or not s.get("box") else "black"
        issues.append({"kind": kind, "start": a, "end": b, "detail": ",".join((s or {}).get("flags") or [])})
    # white
    for a, b in _runs((bright >= 0.6) & ~dark, times, 0.1):
        if b - a < 1.0 and not near_move(a, b):
            continue
        issues.append({"kind": "white", "start": a, "end": b, "detail": f"{b - a:.1f}s mostly blank"})

    # flash: frames i..j-1 unlike frame i-1, frame j like frame i-1 again
    fps = (n - 1) / max(1e-6, times[-1] - times[0])
    win = max(2, int(FLASH_MAX_S * fps))
    step = np.abs(T[1:] - T[:-1]).reshape(n - 1, -1).mean(1)
    i = 1
    while i < n:
        if step[i - 1] < FLASH_DIFF:
            i += 1
            continue
        base = T[i - 1]
        hit = None
        for j in range(i + 1, min(n, i + win + 1)):
            if float(np.abs(T[j] - base).mean()) <= FLASH_BACK * step[i - 1]:
                hit = j
                break
        if hit is None:
            i += 1
            continue
        if near_move(times[i], times[hit]):
            issues.append({"kind": "flash", "start": round(times[i], 3), "end": round(times[hit], 3),
                           "detail": f"{hit - i} frame(s) of another picture"})
        i = hit + 1

    # faces
    for a, b in _runs([not f for f in face_ok], face_t, NO_FACE_S):
        issues.append({"kind": "no_face", "start": a, "end": b, "detail": f"{b - a:.0f}s"})
    for name, ts in adult.items():
        if len(ts) >= max(5, ADULT_SHARE * sum(face_ok)):
            issues.append({"kind": "adult", "start": ts[0], "end": ts[-1],
                           "detail": f"{name}: {len(ts)} of {sum(face_ok)} faces"})

    # the crop against the child's window in the analysis
    try:
        samples = json.loads((d / "analysis.json").read_text(encoding="utf-8"))["samples"]
    except (OSError, ValueError, KeyError):
        samples = []
    st, off = [], []
    for smp in samples:
        s = seg_at(smp["t"])
        mine = [tl["box"] for tl in smp["tiles"] if tl["pid"] == job.get("child_pid")]
        st.append(smp["t"])
        off.append(bool(mine) and s is not None and bool(s.get("box")) and "manual" not in (s.get("flags") or [])
                   and max(_iou(s["box"], m) for m in mine) < 0.5)
    for a, b in _runs(off, st, OFF_TILE_S):
        issues.append({"kind": "off_tile", "start": a, "end": b, "detail": "crop is not on the child's window"})

    issues.sort(key=lambda x: x["start"])
    return {"id": jid, "name": job["name"], "rev": job.get("output_rev"), "v": VERSION, "frames": n, "duration": round(times[-1], 2),
            "face_share": round(sum(face_ok) / max(1, len(face_ok)), 3), "issues": issues}


# -- repair ---------------------------------------------------------------------
FIND_MIN = 0.72      # how alike (0..1) the picture at the found place must be to the window just before or after
FIND_W = 640         # frames are searched at this width
REPAIR_KINDS = ("flash", "white")
REPAIR_MAX_S = 2.0


def propose(jid: str) -> list:
    """For each flash the audit found: where the child's window really was on those frames.

    The window looked the same a frame earlier and a frame later; it is searched for, by
    that picture, on each frame of the flash in the source video. Returns fixes in the
    form the page saves ([{"start", "end", "box"}, ...]); frames on which the window is
    found nowhere (it is not on screen, or is being redrawn) are left as they are."""
    import cv2
    from .motion import box_at
    d = JOBDIR / jid
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    segs = json.loads((d / "segments.json").read_text(encoding="utf-8"))
    try:
        found = json.loads((d / "audit.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if found.get("rev") != job.get("output_rev") or found.get("rev") != job.get("rev"):
        return []

    def seg_at(t):
        return next((s for s in segs if s["start"] <= t < s["end"]), None)

    spans = []
    for x in found.get("issues") or []:
        if x["kind"] not in REPAIR_KINDS or x["end"] - x["start"] > REPAIR_MAX_S:
            continue
        if spans and x["start"] <= spans[-1][1] + 0.05:
            spans[-1][1] = max(spans[-1][1], x["end"])
        else:
            spans.append([x["start"], x["end"]])
    fixes = []
    if not spans:
        return fixes
    with av.open(job["src"]) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for a, b in spans:
            c.seek(int(max(0.0, a - 1.0) / v.time_base), stream=v)
            frames = []
            for fr in c.decode(v):
                t = float(fr.time or 0.0)
                if t < a - 0.25:
                    continue
                k = FIND_W / fr.width
                frames.append((t, fr.reformat(width=FIND_W, height=int(round(fr.height * k)) // 2 * 2, format="gray").to_ndarray()))
                if t >= b + 0.1:
                    break
            if len(frames) < 3:
                continue
            k = FIND_W / v.width
            H = frames[0][1].shape[0]

            def cut(img, box):
                x0, y0 = max(0, int(round(box[0] * k))), max(0, int(round(box[1] * k)))
                x1, y1 = min(FIND_W, int(round(box[2] * k))), min(H, int(round(box[3] * k)))
                return (img[y0:y1, x0:x1], x0 - box[0] * k, y0 - box[1] * k) if x1 - x0 >= 24 and y1 - y0 >= 16 else None

            bad = [i for i, (t, _) in enumerate(frames) if a - 1e-3 <= t < b - 1e-3]
            if not bad or bad[0] == 0 or bad[-1] + 1 >= len(frames):
                continue
            tmpl = []
            for i in (bad[0] - 1, bad[-1] + 1):  # the last good frame before, the first good one after
                s = seg_at(frames[i][0])
                box = box_at(s, frames[i][0]) if s and s.get("box") and "manual" not in s["flags"] else None
                part = cut(frames[i][1], box) if box else None
                if part is not None and part[0].std() > 8:  # a flat patch matches everywhere
                    tmpl.append((part, box))
            if not tmpl:
                continue
            for i in bad:
                t, img = frames[i]
                s = seg_at(t)
                if s is None or "manual" in (s.get("flags") or []):
                    continue
                best = None
                for (patch, dx, dy), box in tmpl:
                    if patch.shape[0] > img.shape[0] or patch.shape[1] > img.shape[1]:
                        continue
                    res = cv2.matchTemplate(img, patch, cv2.TM_CCOEFF_NORMED)
                    _, score, _, loc = cv2.minMaxLoc(res)
                    if best is None or score > best[0]:
                        x0, y0 = (loc[0] - dx) / k, (loc[1] - dy) / k
                        best = (score, [int(round(x0)), int(round(y0)), int(round(x0)) + box[2] - box[0], int(round(y0)) + box[3] - box[1]])
                if best is None or best[0] < FIND_MIN:
                    continue
                now = box_at(s, t) if s.get("box") else None
                if now is not None and _iou(now, best[1]) >= 0.9:
                    continue  # the crop is on the window: the picture itself changed
                end = frames[i + 1][0]
                if fixes and abs(fixes[-1]["end"] - t) < 1e-3 and max(abs(p - q) for p, q in zip(fixes[-1]["box"], best[1])) <= 3:
                    fixes[-1]["end"] = round(end, 4)
                else:
                    fixes.append({"start": round(t, 4), "end": round(end, 4), "box": best[1], "score": round(float(best[0]), 2)})
    return fixes


def _one(jid):
    t0 = time.time()
    try:
        res = audit(jid)
    except Exception as e:  # one unreadable file must not stop the rest
        res = {"id": jid, "name": jid, "rev": None, "issues": [{"kind": "error", "start": 0, "end": 0, "detail": repr(e)[:200]}]}
    res["took"] = round(time.time() - t0, 1)
    (JOBDIR / jid / "audit.json").write_text(json.dumps(res), encoding="utf-8")
    return res


def line(res) -> str:
    by = {}
    for x in res["issues"]:
        by.setdefault(x["kind"], []).append(x)
    parts = []
    for k, xs in by.items():
        show = " ".join(f"{x['start']:.1f}-{x['end']:.1f}" for x in xs[:8])
        parts.append(f"{k}x{len(xs)}[{show}{' ..' if len(xs) > 8 else ''}]")
    return f"{res['name'][:14]:14} face {res.get('face_share', 0):.2f}  " + ("  ".join(parts) or "clean")


def main(argv):
    want = [a for a in argv if not a.startswith("-")]
    todo = []
    for f in sorted(JOBDIR.glob("*/job.json")):
        job = json.loads(f.read_text(encoding="utf-8"))
        if job.get("status") != "done" or not job.get("output") or not Path(job["output"]).exists():
            continue
        if job.get("output_rev", job.get("rev")) != job.get("rev"):
            continue  # its preview file is being made again
        if want:
            if not any(job["name"].startswith(w) for w in want):
                continue
        else:
            try:
                done = json.loads((f.parent / "audit.json").read_text(encoding="utf-8"))
                if done.get("rev") == job.get("output_rev") and done.get("v") == VERSION:
                    continue
            except (OSError, ValueError):
                pass
        todo.append(job["id"])
    print(f"{len(todo)} videos to audit", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("ZC_AUDIT_WORKERS") or 3)) as pool:
        for res in pool.map(_one, todo):
            print(line(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
