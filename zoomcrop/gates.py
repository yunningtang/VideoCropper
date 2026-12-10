"""Five checks every finished video has to pass before it counts as complete. A script
decides, not a person's impression: the result is written to gates/status.json in the
workspace and that file is the only thing a report may quote.

    python -m zoomcrop.gates               # check every video, write gates/status.json
    python -m zoomcrop.gates P246 P273     # only these (name prefixes); the others keep their entry
    python -m zoomcrop.gates --baseline    # record the protected state of confirmed videos and
                                           # of manual fixes not yet recorded (never overwrites)
    python -m zoomcrop.gates --dispose P475 151.5 false_alarm "tile redraws"
                                           # record what was decided about one audit mark
    python -m zoomcrop.gates --selftest    # prove the frame check catches a lost frame

frames     the cropped file has one frame for every frame the source shows, at the same time;
           none twice, none out of order; the sound is the source's own packets
coverage   every source frame lies in a timeline segment that has a box or says why not;
           no holes; no few-frame segment that jumps away and back
audit      zoomcrop.audit found nothing in the current file, or every mark has a recorded
           decision (--dispose) with a picture of the moment
identity   no crop on a remembered experimenter's face, none off the child's window
protected  confirmed videos and recorded manual fixes are what they were at --baseline

Nothing but gates/ is written. Reads job.json, segments.json, audit.json, the source and
the cropped file (packet headers only: no picture is decoded, a video takes seconds).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import av

from .audit import JOBDIR, VERSION as AUDIT_VERSION, WORK

GATES = WORK / "gates"
STATUS = GATES / "status.json"
BASELINE = GATES / "baseline.json"
DISPOSED = GATES / "dispositions.json"
EVIDENCE = GATES / "evidence"

SHORT_FRAMES = 3     # a segment shorter than this that sits apart from both neighbours is a flash
AUDIT_KINDS = ("flash", "white", "black", "adult", "off_tile", "no_face", "empty", "error")
NO_FACE_S = 20.0     # as the page shows it
VERDICTS = ("false_alarm", "fixed", "to_ra")
ORDER = ("frames", "coverage", "audit", "identity", "protected")


def _read(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- frames

def packets(path) -> dict:
    """Presentation times of every video frame and what the first sound stream holds,
    read from the packet headers."""
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        a = next(iter(c.streams.audio), None)
        tb = v.time_base
        pts, order_ok, last_dts, hidden = [], True, None, 0
        an, abytes = 0, 0
        for p in c.demux([v] + ([a] if a is not None else [])):
            if p.size == 0 or p.pts is None:
                continue
            if p.stream.type == "video":
                if p.is_discard:
                    # frames before the start the file itself declares (an edit list): no player
                    # shows them and no decoder hands them out, so they are not frames to keep
                    hidden += 1
                    continue
                pts.append(p.pts)
                if p.dts is not None:
                    if last_dts is not None and p.dts < last_dts:
                        order_ok = False
                    last_dts = p.dts
            else:
                an += 1
                abytes += p.size
        return {"times": sorted(float(x * tb) for x in pts), "n": len(pts), "unique": len(set(pts)),
                "order_ok": order_ok, "time_base": str(tb), "hidden": hidden,
                "audio": None if a is None else {"codec": a.codec_context.name, "packets": an, "bytes": abytes}}


def check_frames(src, out, audio_mode=None) -> dict:
    s, o = packets(src), packets(out)
    st, ot = s["times"], o["times"]
    step = sorted(b - a for a, b in zip(st, st[1:]))[len(st) // 2] if len(st) > 2 else 1 / 30
    r = {"src_frames": s["n"], "out_frames": o["n"], "time_base": [s["time_base"], o["time_base"]]}
    why = []
    if s["n"] != o["n"]:
        why.append(f"{o['n']} frames in the crop, {s['n']} in the source")
    if o["unique"] != o["n"]:
        why.append(f"{o['n'] - o['unique']} frame times twice in the crop")
    if not o["order_ok"]:
        why.append("the crop's packets go back in time")
    if s["n"] == o["n"] and st:
        worst = max(abs(a - b) for a, b in zip(st, ot))
        r["max_time_diff_ms"] = round(worst * 1000, 3)
        if worst >= step / 2:
            i = next(i for i, (a, b) in enumerate(zip(st, ot)) if abs(a - b) >= step / 2)
            why.append(f"frame {i} is at {ot[i]:.4f}s in the crop, {st[i]:.4f}s in the source")
    elif st and ot:
        # say where the first frame goes missing: that is the moment to look at
        j = 0
        for i, t in enumerate(st):
            if j < len(ot) and abs(ot[j] - t) < step / 2:
                j += 1
            else:
                r["first_missing_s"] = round(t, 4)
                break
    sa, oa = s["audio"], o["audio"]
    note = []
    if s["hidden"]:
        r["src_hidden_frames"] = s["hidden"]
        note.append(f"the source holds {s['hidden']} frames before its own start that no player shows; they are not in the crop")
    if o["hidden"]:
        why.append(f"{o['hidden']} frames of the crop are marked not to be shown")
    if sa is None:
        r["audio"] = "none"
    elif oa is None:
        r["audio"] = "dropped"
        why.append("the source has sound, the crop has none")
    elif sa["codec"] == oa["codec"] and sa["packets"] == oa["packets"] and sa["bytes"] == oa["bytes"]:
        r["audio"] = "copied"
    elif audio_mode == "encoded" or sa["codec"] != oa["codec"]:
        r["audio"] = f"encoded ({sa['codec']} to {oa['codec']})"
        note.append("sound re-encoded: this source codec cannot be stored in MP4")
    else:
        r["audio"] = "differs"
        why.append(f"sound packets differ: {oa['packets']}/{oa['bytes']}B in the crop, {sa['packets']}/{sa['bytes']}B in the source")
    r.update(ok=not why, why=why, note=note)
    r["_src_times"] = st
    return r


# ---------------------------------------------------------------- coverage

def check_coverage(segs, times) -> dict:
    why = []
    if not segs:
        return {"ok": False, "why": ["the timeline is empty"], "note": []}
    step = sorted(b - a for a, b in zip(times, times[1:]))[len(times) // 2] if len(times) > 2 else 1 / 30
    holes = [(a["end"], b["start"]) for a, b in zip(segs, segs[1:]) if abs(b["start"] - a["end"]) > 2e-3]
    if holes:
        why.append(f"{len(holes)} holes or overlaps between segments, first at {holes[0][0]:.3f}s")
    if times and segs[0]["start"] > times[0] + step:
        why.append(f"the timeline starts at {segs[0]['start']:.3f}s, the video at {times[0]:.3f}s")
    if times and segs[-1]["end"] < times[-1] - step:
        why.append(f"the timeline ends at {segs[-1]['end']:.3f}s, the video at {times[-1]:.3f}s")
    unexplained = [s for s in segs if not s.get("box") and not s.get("flags")]
    if unexplained:
        why.append(f"{len(unexplained)} segments without a box and without a reason, first at {unexplained[0]['start']:.3f}s")
    lone = []
    for a, s, b in zip(segs, segs[1:], segs[2:]):
        if s["end"] - s["start"] >= SHORT_FRAMES * step - 1e-4 or s.get("path") or s.get("to") or "manual" in (s.get("flags") or []):
            continue
        if not (a.get("box") and b.get("box")) or a.get("path") or b.get("path") or a.get("to") or b.get("to"):
            continue  # between two different places it is a step of a move, not a flash
        if _iou(a["box"], b["box"]) >= 0.85 and (not s.get("box") or _iou(s["box"], a["box"]) < 0.5):
            lone.append(round(s["start"], 3))
    if lone:
        why.append(f"{len(lone)} segments shorter than {SHORT_FRAMES} frames that jump away and back: {lone[:6]}")
    absent = 0
    si = 0
    for t in times:
        while si + 1 < len(segs) and t >= segs[si + 1]["start"] - 1e-3:
            si += 1
        if not segs[si].get("box"):
            absent += 1
    return {"ok": not why, "why": why, "note": [], "segments": len(segs), "frames_without_child": absent}


# ---------------------------------------------------------------- audit / identity

def audit_marks(job, a) -> tuple[list, str]:
    """The marks the page shows for the current file, or why there are none to trust."""
    if not a:
        return [], "not audited yet"
    if a.get("v") != AUDIT_VERSION or a.get("rev") != job.get("output_rev") or a.get("rev") != job.get("rev"):
        return [], "the audit is of an older file"
    oks = [(o["start"], o["end"]) for o in job.get("overrides") or [] if o.get("mode") == "ok"]
    out = []
    for x in a.get("issues") or []:
        if x["kind"] not in AUDIT_KINDS or (x["kind"] == "no_face" and x["end"] - x["start"] < NO_FACE_S):
            continue
        if any(s <= x["start"] + 0.05 and e >= x["end"] - 0.05 for s, e in oks):
            continue
        if out and out[-1]["kind"] == x["kind"] and x["start"] - out[-1]["end"] < 1.0:
            out[-1]["end"] = max(out[-1]["end"], x["end"])
        else:
            out.append({"start": x["start"], "end": x["end"], "kind": x["kind"], "detail": x.get("detail", "")})
    return out, ""


def _disposed(dispo, job, m):
    for d in dispo.get(job["id"], []):
        if d["kind"] == m["kind"] and d["start"] <= m["start"] + 0.3 and d["end"] >= m["end"] - 0.3 \
                and (d["verdict"] != "fixed") and d.get("evidence") and (GATES / d["evidence"]).exists():
            return d
    return None


def check_audit(job, a, dispo) -> tuple[dict, dict]:
    marks, stale = audit_marks(job, a)
    if stale:
        r = {"ok": None, "why": [stale], "note": []}
        return r, dict(r)
    ident = [m for m in marks if m["kind"] in ("adult", "off_tile")]
    rest = [m for m in marks if m["kind"] not in ("adult", "off_tile")]

    def gate(ms):
        open_, noted, ra = [], [], []
        for m in ms:
            d = _disposed(dispo, job, m)
            tag = f"{m['kind']} {m['start']:.2f}-{m['end']:.2f}" + (f" ({m['detail']})" if m.get("detail") and m["kind"] == "adult" else "")
            if d is None:
                open_.append(tag)
            elif d["verdict"] == "to_ra":
                ra.append(f"{tag}: {d['note']}")
            else:
                noted.append(f"{tag}: {d['verdict']}, {d['note']}")
        return {"ok": not open_ and not ra, "why": open_ + ra, "note": noted, "marks": len(ms), "to_ra": len(ra)}
    return gate(rest), gate(ident)


# ---------------------------------------------------------------- protected

def _shape(segs):
    return [(s["start"], s["end"], s.get("box"), s.get("cut"), s.get("to"), bool(s.get("path"))) for s in segs]


def protect_entry(job, segs) -> dict:
    e = {"name": job["name"], "at": time.strftime("%Y-%m-%d %H:%M"),
         "fixes": [_sha(o) for o in job.get("overrides") or []]}
    if job.get("reviewed"):
        e.update(reviewed=True, child_pid=job.get("child_pid"), segments=_sha(_shape(segs)))
    return e


def check_protected(job, segs, base) -> dict:
    b = base.get(job["id"])
    if b is None:
        if job.get("reviewed") or job.get("overrides"):
            return {"ok": None, "why": ["no baseline recorded for this video"], "note": []}
        return {"ok": True, "why": [], "note": ["nothing to protect: not confirmed, no fixes"]}
    why = []
    now = {_sha(o) for o in job.get("overrides") or []}
    gone = [h for h in b.get("fixes", []) if h not in now]
    if gone:
        why.append(f"{len(gone)} of {len(b['fixes'])} recorded manual fixes are gone or changed")
    if b.get("reviewed"):
        if not job.get("reviewed"):
            why.append("was confirmed at the baseline, is not now")
        if job.get("child_pid") != b.get("child_pid"):
            why.append("another person is chosen than at the baseline")
        if _sha(_shape(segs)) != b.get("segments"):
            why.append("the crop timeline of this confirmed video changed since the baseline")
    return {"ok": not why, "why": why, "note": [f"baseline of {b.get('at')}"]}


def baseline():
    base = _read(BASELINE, {})
    added = grown = 0
    for f in sorted(JOBDIR.glob("*/job.json")):
        job = _read(f)
        if not job or job.get("status") != "done" or not (job.get("reviewed") or job.get("overrides")):
            continue
        segs = _read(f.parent / "segments.json", [])
        new = protect_entry(job, segs)
        old = base.get(job["id"])
        if old is None:
            base[job["id"]] = new
            added += 1
        else:
            # a fix made since, or a confirmation given since, becomes protected too;
            # what is recorded already is never replaced
            more = [h for h in new["fixes"] if h not in old["fixes"]]
            if more:
                old["fixes"] += more
                grown += 1
            if new.get("reviewed") and not old.get("reviewed"):
                old.update(reviewed=True, child_pid=new["child_pid"], segments=new["segments"], at=new["at"])
                grown += 1
    _write(BASELINE, base)
    print(f"baseline: {added} videos added, {grown} extended, {len(base)} in all")


# ---------------------------------------------------------------- one video

def check(job, base, dispo) -> dict:
    d = JOBDIR / job["id"]
    e = {"id": job["id"], "name": job["name"], "rev": job.get("rev"), "confirmed": bool(job.get("reviewed")),
         "fixes": len([o for o in job.get("overrides") or [] if o.get("box") or o.get("mode") not in (None, "ok")]),
         "checked": time.strftime("%Y-%m-%d %H:%M:%S"), "gates": {}}
    if job.get("status") != "done":
        e["state"] = "action" if job.get("status") == "choose" else "pending"
        e["reason"] = {"choose": "someone has to say who the child is"}.get(job["status"], job.get("status"))
        return e
    out = Path(job.get("output") or "")
    if job.get("rendering") or job.get("rerender_queued") or job.get("output_rev") != job.get("rev") or not out.exists():
        e.update(state="pending", reason="the cropped file is being made again")
        return e
    segs = _read(d / "segments.json", [])
    g = e["gates"]
    try:
        fr = check_frames(job["src"], out, (job.get("render") or {}).get("audio"))
    except Exception as ex:
        fr = {"ok": False, "why": [f"could not read the files: {ex!r}"[:200]], "note": [], "_src_times": []}
    times = fr.pop("_src_times")
    g["frames"] = fr
    g["coverage"] = check_coverage(segs, times)
    g["audit"], g["identity"] = check_audit(job, _read(d / "audit.json"), dispo)
    g["protected"] = check_protected(job, segs, base)
    oks = [g[k]["ok"] for k in ORDER]
    if any(o is None for o in oks):
        e["state"] = "unverified"
    elif all(oks):
        e["state"] = "complete"
    else:
        e["state"] = "to_check"
    e["failed"] = [k for k in ORDER if g[k]["ok"] is False]
    e["unverified"] = [k for k in ORDER if g[k]["ok"] is None]
    return e


def record(job, at, verdict, note) -> list:
    """Writes down what was decided about the audit mark(s) at `at` seconds of one video,
    with a picture of the moment. Raises ValueError when there is nothing to decide on."""
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}")
    marks, stale = audit_marks(job, _read(JOBDIR / job["id"] / "audit.json"))
    if stale:
        raise ValueError(stale)
    hit = [m for m in marks if m["start"] - 0.3 <= at <= m["end"] + 0.3]
    if not hit:
        raise ValueError(f"no audit mark at {at}s; marks: " + ", ".join(f"{m['kind']} {m['start']:.2f}" for m in marks))
    dispo = _read(DISPOSED, {})
    done = []
    for m in hit:
        ev = _evidence(job, m)
        rows = [d for d in dispo.get(job["id"], []) if not (d["kind"] == m["kind"] and abs(d["start"] - m["start"]) < 0.3)]
        rows.append({"kind": m["kind"], "start": m["start"], "end": m["end"], "verdict": verdict, "note": note,
                     "rev": job.get("rev"), "evidence": ev, "at": time.strftime("%Y-%m-%d %H:%M")})
        dispo[job["id"]] = rows
        done.append(f"{job['name']} {m['kind']} {m['start']:.2f}-{m['end']:.2f}: {verdict} ({ev})")
    _write(DISPOSED, dispo)
    return done


def dispose(name, at, verdict, note):
    jobs = [j for j in (_read(f) for f in JOBDIR.glob("*/job.json")) if j and j["name"].startswith(name)]
    if len(jobs) != 1:
        sys.exit(f"{len(jobs)} videos start with {name!r}")
    try:
        print(*record(jobs[0], at, verdict, note), sep=chr(10))
    except ValueError as e:
        sys.exit(str(e))


def _evidence(job, m) -> str:
    """The source frame in the middle of the mark with the crop box drawn, next to the
    cropped frame: what the decision was made on."""
    import cv2
    import numpy as np
    from .motion import box_at
    t = (m["start"] + m["end"]) / 2
    segs = _read(JOBDIR / job["id"] / "segments.json", [])
    seg = next((s for s in segs if s["start"] <= t < s["end"]), None)

    def grab(path):
        with av.open(str(path)) as c:
            v = c.streams.video[0]
            c.seek(int(max(0, t - 2) / v.time_base), stream=v)
            last = None
            for fr in c.decode(v):
                last = fr
                if (fr.time or 0) >= t - 1e-3:
                    break
            return last.to_ndarray(format="bgr24")
    src, out = grab(job["src"]), grab(job["output"])
    if seg and seg.get("box"):
        b = [int(x) for x in (box_at(seg, t) if seg.get("path") or seg.get("to") else seg["box"])]
        cv2.rectangle(src, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 3)
    h = 360
    src = cv2.resize(src, (int(src.shape[1] * h / src.shape[0]), h))
    out = cv2.resize(out, (int(out.shape[1] * h / out.shape[0]), h))
    rel = f"evidence/{job['name'].split('.')[0]}_{m['kind']}_{m['start']:.2f}_r{job.get('rev')}.jpg"
    (GATES / rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(GATES / rel), np.hstack([src, out]))
    return rel


def table(rows) -> str:
    mark = {True: "pass", False: "FAIL", None: "unverified"}
    out = [f"{'video':16} " + " ".join(f"{k:10}" for k in ORDER) + " state"]
    for e in sorted(rows, key=lambda e: e["name"]):
        g = e.get("gates") or {}
        cells = " ".join(f"{mark[g[k]['ok']] if k in g else '-':10}" for k in ORDER)
        out.append(f"{e['name'][:16]:16} {cells} {e['state']}" + (f"  [{e.get('reason')}]" if e.get("reason") else ""))
        for k in ORDER:
            for w in (g.get(k) or {}).get("why", []):
                out.append(f"{'':18}{k}: {w}")
    return "\n".join(out)


def selftest():
    """A lost frame, a doubled frame and a changed frame rate must each fail the frame check."""
    import tempfile
    import numpy as np
    from .render import render
    tmp = Path(tempfile.mkdtemp())

    def make(path, n=60, drop=(), rate=30):
        with av.open(str(path), "w") as c:
            s = c.add_stream("libx264", rate=rate)
            s.width, s.height, s.pix_fmt = 320, 180, "yuv420p"
            for i in range(n):
                if i in drop:
                    continue
                f = av.VideoFrame.from_ndarray(np.full((180, 320, 3), (i * 4) % 255, np.uint8), format="bgr24")
                f.pts = i
                f.time_base = s.codec_context.time_base
                for p in s.encode(f):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)
    src = tmp / "src.mp4"
    make(src)
    good = tmp / "good.mp4"
    render(src, good, [{"start": 0, "end": 1, "box": [40, 20, 200, 110], "flags": []},
                       {"start": 1, "end": 2, "box": None, "flags": ["gap"]}], out_h=180)
    res = {"rendered by the app": check_frames(src, good)["ok"]}
    lost, slow = tmp / "lost.mp4", tmp / "slow.mp4"
    make(lost, drop={17})
    make(slow, n=30, rate=15)
    res["one frame lost is caught"] = not check_frames(src, lost)["ok"]
    res["half the frame rate is caught"] = not check_frames(src, slow)["ok"]
    segs = [{"start": 0, "end": 1, "box": [0, 0, 10, 10], "flags": []}, {"start": 1.2, "end": 2, "box": [0, 0, 10, 10], "flags": []}]
    times = [i / 30 for i in range(60)]
    res["a hole in the timeline is caught"] = not check_coverage(segs, times)["ok"]
    blip = [{"start": 0, "end": 1, "box": [0, 0, 100, 100], "flags": []}, {"start": 1, "end": 1.034, "box": [300, 300, 400, 400], "flags": []},
            {"start": 1.034, "end": 2, "box": [0, 0, 100, 100], "flags": []}]
    res["a one-frame jump away and back is caught"] = not check_coverage(blip, times)["ok"]
    res["a whole timeline passes"] = check_coverage([{"start": 0, "end": 2, "box": [0, 0, 100, 100], "flags": []}], times)["ok"]
    for k, v in res.items():
        print(("ok    " if v else "WRONG ") + k)
    sys.exit(0 if all(res.values()) else 1)


def main(argv):
    if "--selftest" in argv:
        selftest()
    if "--dispose" in argv:
        i = argv.index("--dispose")
        return dispose(argv[i + 1], float(argv[i + 2]), argv[i + 3], " ".join(argv[i + 4:]))
    if "--baseline" in argv:
        return baseline()
    want = [a for a in argv if not a.startswith("-")]
    base, dispo = _read(BASELINE, {}), _read(DISPOSED, {})
    status = _read(STATUS, {"videos": {}})
    seen = set()
    for f in sorted(JOBDIR.glob("*/job.json")):
        job = _read(f)
        if not job:
            continue
        seen.add(job["id"])
        if want and not any(job["name"].startswith(w) for w in want):
            continue
        status["videos"][job["id"]] = check(job, base, dispo)
        e = status["videos"][job["id"]]
        print(f"{e['name'][:16]:16} {e['state']:10} " + " ".join(e.get("failed", []) + [u + "?" for u in e.get("unverified", [])]), flush=True)
    status["videos"] = {k: v for k, v in status["videos"].items() if k in seen}
    count = {}
    for e in status["videos"].values():
        count[e["state"]] = count.get(e["state"], 0) + 1
    status.update(written=time.strftime("%Y-%m-%d %H:%M:%S"), count=count)
    _write(STATUS, status)
    (GATES / "status.txt").write_text(table(status["videos"].values()) + f"\n\n{count}\n", encoding="utf-8")
    print(count)


if __name__ == "__main__":
    main(sys.argv[1:])
