"""Turn per-sample tile observations into crop segments for one participant.

A segment is a time span with one fixed crop box (or no box, when the child is
not on screen). Segments carry flags so that anything the pipeline was unsure
about can be reviewed instead of rewatching the whole video.
"""
from __future__ import annotations

import bisect
import csv
from pathlib import Path

import numpy as np

from .analyze import names_match
from .detect import iou

GROUP_TOL = 5      # px at 1080p: box jitter below this is the same layout
SAME_IOU = 0.85    # ... or boxes overlapping this much: two measurements of one window (loose model box, snapped edges)
VERSION = 16       # bumped when the rules here change: finished videos get their timeline rebuilt at start-up
GLIDE_STEP = 1.0   # s: a segment shorter than this whose window moved on by the next one is a step of a drag
NEST_MIN = 3       # frames a window must have been measured before a smaller box inside it counts as a piece of it
SWAP_MAX = 1.0     # s: the box jumps elsewhere for at most this long and comes back: a momentary mix-up, steadied


def _shift(a, b) -> float:
    """How far the centre moved between two boxes (px). Two measurements of one window
    differ in size, not in place; a window being dragged keeps its size and moves."""
    return max(abs((a[0] + a[2]) - (b[0] + b[2])), abs((a[1] + a[3]) - (b[1] + b[3]))) / 2
FILL_SAME = 3.0    # s: bridge a detection gap this short when the box is unchanged across it
FILL_ANY = 0.6     # s: bridge a gap this short even if the box changed (avoids black flashes)
MIN_AUTO_SHARE = 0.2  # a person must be on screen this much of the video to be cropped without asking
CONTINUE_GAP = 3.0    # s: an unrecognised window still counts as continuing the child's last one this long after it
ANCHOR_GAP = 6.0      # s: a lost child's tile is kept this long while the other person's tile stays put

FLAG_TEXT = {
    "missing": "Child's tile not found",
    "other": "Child's tile not identified in this span",
    "filled": "Lost briefly; previous box reused",
    "bridged": "Lost for a moment; same box before and after",
    "inferred": "Child not recognised in the tile; it is the window left once the other person's is accounted for",
    "anchored": "Tile not found for a moment; the other person's tile had not moved, so the child's box is kept",
    "held": "Window at the child's previous place; nobody on screen was recognised",
    "unsure": "A video window is on screen but could not be told apart from the experimenter's",
    "look": "Name label not visible; identified by appearance",
    "clipped": "Tile partly off-screen",
    "camera_off": "Camera may be off",
    "steadied": "Jumped elsewhere for a moment and came straight back; the surrounding box is kept",
    "manual": "Set by hand",
    "offwindow": "Set by hand, but the box does not line up with the window found here",
    "across": "Window not read while it was dragged; the crop goes straight from where it was to where it is next",
    "moving": "Window on the move; the crop follows it frame by frame",
    "checked": "Looked at and accepted",
}
REVIEW_FLAGS = ("held", "unsure", "look", "camera_off")  # "filled" (a sub-second gap bridged with the box before it) is noted, not reviewed
MIN_REVIEW = 0.5  # s: doubtful spans shorter than this, in a row, are not worth a look
OFF_OK, OFF_NEAR = 0.8, 0.3  # overlap of a hand-set box with a window of its size: on it / askew on it
SPLIT_FLAGS = {"held", "unsure", "inferred", "look", "camera_off"}  # a segment holds one of these states, not a mix

NOTICE_TEXT = {
    "no_experimenter": "Nobody in this video was recognised as an experimenter, so the only person found "
                       "was taken to be the child. Check that the cropped window is the child's.",
    "extra_people": "Other short-lived people were found and ignored. Check the spans where the child "
                    "is marked as not on screen.",
    "child_like_experimenter": "The person being cropped looks like a remembered experimenter. Make sure the "
                               "cropped window is the child's, not the experimenter's.",
}


def is_experimenter(p: dict, experimenters: list[str]) -> bool:
    """Known by face (remembered earlier) or by name (the Zoom label)."""
    return bool(p.get("experimenter")) or any(names_match(p["name"], e) for e in experimenters)


def decide(participants: list[dict], experimenters: list[str], child_hint: str = "") -> dict:
    """Who to crop: {"pid": id or None, "notice": why the choice should be checked}.

    Rule: take the experimenters out; whoever is left is the child. The user is only
    asked when more than one substantial person remains (a third window), or when
    nobody substantial does. One person left with no experimenter recognised at all
    is cropped but flagged, since nothing says the single window is not the
    experimenter's."""
    if child_hint:
        hits = [p for p in participants if names_match(p["name"], child_hint)]
        if len(hits) == 1:
            return {"pid": hits[0]["id"], "notice": ""}
    exps = [p for p in participants if is_experimenter(p, experimenters)]
    rest = [p for p in participants if not is_experimenter(p, experimenters)]
    # A "person" seen for a sliver of the video with no face is stray slide content or
    # a scrap of someone's window; a face makes even a brief appearance a real person.
    # And once faces were seen at all, a face-less "person" of any length is slide
    # content that moves (animations, a video on the slide): it is still offered on the
    # picker, but it does not count as a third person that forces the question.
    # A window Zoom wrote a name on is a participant's whether or not a face was ever
    # made out in it (a child sitting far back, looking down): it counts.
    any_face = any(p.get("face") for p in participants)
    real = lambda p: p.get("face") or not p.get("anon")  # noqa: E731
    major = [p for p in rest if (p.get("share", 1.0) >= MIN_AUTO_SHARE or p.get("face")) and (real(p) or not any_face)]
    if len(major) != 1:
        return {"pid": None, "notice": ""}
    notice = []
    if not exps:
        notice.append("no_experimenter")
    if len(rest) > 1:
        notice.append("extra_people")
    return {"pid": major[0]["id"], "notice": " ".join(notice)}


def pick_child(participants: list[dict], experimenters: list[str], child_hint: str = "") -> int | None:
    """Return the participant id to crop, or None if the user has to choose."""
    return decide(participants, experimenters, child_hint)["pid"]


def experimenter_ids(participants: list[dict], experimenters: list[str]) -> set[int]:
    return {p["id"] for p in participants if is_experimenter(p, experimenters)}


def _nested(inner, outer, tol: int = 4) -> bool:
    """inner lies within outer and is clearly smaller."""
    if (inner[2] - inner[0]) * (inner[3] - inner[1]) >= 0.85 * (outer[2] - outer[0]) * (outer[3] - outer[1]):
        return False
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def _fit_aspect(box, aspect=16 / 9):
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = w / aspect
    cy = (y0 + y1) / 2
    return [int(x0), int(round(cy - h / 2)), int(x1), int(round(cy - h / 2)) + int(round(h))]


def _sized_like(b, others, tol: float = 0.06) -> bool:
    """Same size as one of the other boxes: Zoom draws the tiles of a strip alike."""
    w, h = b[2] - b[0], b[3] - b[1]
    return any(abs((q[2] - q[0]) - w) <= tol * w and abs((q[3] - q[1]) - h) <= tol * h for q in others)


def build(analysis: dict, pid: int, overrides: list[dict] | None = None,
          exp_pids: set[int] | None = None) -> list[dict]:
    """exp_pids: the other real people in the video (experimenters, registered or not).
    Their windows are never the child's, and a frame where they are accounted for lets
    the child's window be taken by elimination when the child was not recognised in it;
    while their window stays put, a child's window the finder briefly lost is kept."""
    H = analysis["video"]["height"]
    duration = analysis["video"]["duration"]
    tol = max(3, round(GROUP_TOL * H / 1080))
    rank = {"label": 0, "carry": 0, "anon": 0, "look": 1}
    exp_pids = set(exp_pids or ())
    single = len(analysis.get("participants", [])) <= 1  # a video where only one person was ever found

    # one entry per analysed frame: the child's tile, or why there is none. When the
    # same window was measured twice in a frame, prefer the box that is the size of the
    # other people's tiles (Zoom draws them alike), then the one that continues the
    # previous choice (no twitching between two measurements), then the better-backed.
    entries = []
    prev_box = None
    prev_t = -1e9
    prev_score = 0.0
    prev_n = 0  # frames in a row that measured prev_box itself
    prev_others: list = []  # the other people's boxes when the child's box was last known
    for s in analysis["samples"]:
        mine = [t for t in s["tiles"] if t["pid"] == pid]
        peers = [t["box"] for t in s["tiles"] if t["pid"] is not None and t["pid"] != pid]
        exp_boxes = [t["box"] for t in s["tiles"] if t["pid"] in exp_pids]

        def overlaps_peer(b):  # tiles never overlap each other: a box that does is mis-measured
            return any(iou(b, q) >= 0.1 for q in peers)

        t = None
        flags = set()
        if mine:
            t = min(mine, key=lambda t: (rank.get(t["src"], 2), bool(t["clip"]), not _sized_like(t["box"], peers),
                                         overlaps_peer(t["box"]),
                                         not (prev_box is not None and iou(t["box"], prev_box) >= 0.5), -t["score"]))
            if t["src"] == "look":
                flags.add("look")
        else:
            # The child was not recognised in this frame. By elimination: live windows
            # that belong to nobody, once the people on screen are accounted for.
            # - a window continuing where the child's was a moment ago: the child, when the
            #   experimenter is seen elsewhere in the frame; otherwise tentatively ("held");
            # - else, with the experimenter seen, a single remaining window is the child's
            #   (a window the size of the experimenter's wins over slide scraps);
            # - a remaining window with nobody recognised could be anyone: left out, flagged.
            cands = [t for t in s["tiles"] if t["pid"] is None and t.get("live") and not overlaps_peer(t["box"])]
            if prev_box is not None and exp_boxes and prev_others \
                    and any(iou(a, b) >= 0.8 for a in exp_boxes for b in prev_others):
                # The other person's window stands where it stood when the child's was last
                # known: the layout is the same. The child's window is then where it was,
                # or (moved along the strip) still a window of that size. Anything else
                # alive on screen is a piece of the shared slide, not a window.
                cands = [t for t in cands if iou(t["box"], prev_box) >= 0.5
                         or _sized_like(t["box"], [prev_box] + exp_boxes)]
            recent = prev_box is not None and s["t"] - prev_t <= CONTINUE_GAP
            cont = [t for t in cands if recent and iou(t["box"], prev_box) >= 0.5]
            if cont:
                t = max(cont, key=lambda t: (iou(t["box"], prev_box), t["score"]))
                flags.add("inferred" if exp_boxes else "held")
            elif exp_boxes:
                pool = [t for t in cands if _sized_like(t["box"], exp_boxes)] or cands
                if len(pool) == 1:
                    t = pool[0]
                    flags.add("inferred")
                elif pool:
                    flags.add("unsure")
            elif single:
                # nobody else was ever found in this video: a window the size of the child's
                # last one is the child's (the detector may not have called it live yet)
                sized = [t for t in s["tiles"] if t["pid"] is None and prev_box is not None
                         and _sized_like(t["box"], [prev_box], 0.2) and not overlaps_peer(t["box"])]  # a toolbar may cut a strip off
                pool = sized or ([cands[0]] if len(cands) == 1 and prev_box is None else [])
                if len(pool) == 1:
                    t = pool[0]
                    flags.add("inferred")
                elif cands:
                    flags.add("unsure")
            elif cands:
                flags.add("unsure")
            if t is None and not cands and prev_box is not None and s["t"] - prev_t <= ANCHOR_GAP and exp_boxes and prev_others \
                    and any(iou(a, b) >= 0.8 for a in exp_boxes for b in prev_others):
                # the finder lost the child's tile, but the other person's tile has not
                # moved: the strip is where it was, and so is the child's window
                entries.append((s["t"], prev_box, {"anchored"}, None))
                prev_t = s["t"]
                continue
        if t is not None:
            box = t["box"]
            # a box that shrank into the previous one is a piece of the same window (an edge
            # inside the picture taken for the border): keep the window
            # ... unless the smaller box is clearly the better-backed one: then the bigger
            # box was the mistake (a 16:9 rectangle built on the screen edge around the tile)
            # ... and only a window that was itself seen more than in passing can keep its
            # place: one mis-measured frame (two tiles taken for one, a rectangle around the
            # tile) must not hold every right measurement after it. A bigger box lying over
            # another person's tile, or unlike the other tiles when the smaller one is like
            # them, was that mistake.
            if prev_box is not None and t["src"] != "label" and _nested(box, prev_box) and t["score"] < prev_score + 0.1                     and prev_n >= NEST_MIN and not overlaps_peer(prev_box)                     and not (_sized_like(box, peers) and not _sized_like(prev_box, peers)):
                box = prev_box
            else:
                prev_n = prev_n + 1 if prev_box is not None and iou(box, prev_box) >= SAME_IOU else 1
                prev_score = t["score"]
            prev_box, prev_t = box, s["t"]
            if exp_boxes:
                prev_others = exp_boxes
            if t["clip"]:
                flags.add("clipped")
            if t["flat"]:
                flags.add("camera_off")
            if t.get("cut") is not None:
                flags.add("clipped")
            entries.append((s["t"], box, flags, t.get("cut")))
        else:
            flags |= {"other"} if s["tiles"] else {"missing"}
            entries.append((s["t"], None, flags, None))

    # group consecutive entries with (nearly) the same box
    segs: list[dict] = []
    cur_boxes: list = []
    cur_cuts: list = []
    for t, box, flags, cut in entries:
        same = False
        if segs:
            last = segs[-1]
            if box is None:
                same = last["box"] is None
            elif last["box"] is not None:
                ref = np.median(np.array(cur_boxes), axis=0)
                refb = [float(v) for v in ref]
                # a loose box is the same window; a box that moved on is a window being dragged,
                # and the output has to follow it frame by frame rather than in steps
                same = bool(np.abs(ref - np.array(box)).max() <= tol) or (iou(refb, box) >= SAME_IOU and _shift(refb, box) <= 2 * tol)
            # a moment the pipeline was unsure about must not stretch over the whole
            # span of the same box: cut the segment where the review marks change
            if same and (flags & SPLIT_FLAGS) != (last["flags"] & SPLIT_FLAGS):
                same = False
        if same:
            segs[-1]["flags"] |= flags
            if box is not None:
                cur_boxes.append(box)
                cur_cuts.append(cut)
                segs[-1]["box"] = [int(v) for v in np.median(np.array(cur_boxes), axis=0)]
                known = [c for c in cur_cuts if c is not None]
                segs[-1]["cut"] = int(np.median(known)) if len(known) > len(cur_cuts) / 2 else None
        else:
            segs.append({"start": t, "box": box, "flags": set(flags), "cut": cut})
            cur_boxes = [box] if box is not None else []
            cur_cuts = [cut] if box is not None else []
    if segs:
        segs[0]["start"] = 0.0
    for a, b in zip(segs, segs[1:]):
        a["end"] = b["start"]
    if segs:
        segs[-1]["end"] = duration

    # bridge short gaps
    for i, s in enumerate(segs):
        if s["box"] is not None or i == 0 or segs[i - 1]["box"] is None:
            continue
        gap = s["end"] - s["start"]
        prev = segs[i - 1]
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        same_after = nxt is not None and nxt["box"] is not None and \
            (max(abs(a - b) for a, b in zip(prev["box"], nxt["box"])) <= 2 * tol or iou(prev["box"], nxt["box"]) >= SAME_IOU)
        if same_after and gap <= FILL_SAME:
            # the window was there before and after, at the same place: the detector
            # blinked, the output is continuous, nothing to look at
            s["box"] = list(prev["box"])
            s["flags"] = {"bridged"}
        elif nxt is not None and nxt["box"] is not None and gap <= FILL_ANY:
            s["box"] = list(prev["box"])
            s["flags"] = {"filled"}

    # A box that jumps elsewhere for a moment and comes straight back (two people's windows
    # mixed up for a few frames while Zoom redraws) is steadied to the box on both sides.
    for i in range(1, len(segs) - 1):
        s, p, n = segs[i], segs[i - 1], segs[i + 1]
        if s["box"] is None or p["box"] is None or n["box"] is None or s["end"] - s["start"] > SWAP_MAX:
            continue
        w = p["box"][2] - p["box"][0]
        if iou(p["box"], n["box"]) >= SAME_IOU and _shift(p["box"], n["box"]) <= 2 * tol                 and (iou(p["box"], s["box"]) < 0.3 or _shift(p["box"], s["box"]) > 0.25 * w):
            s["box"] = list(p["box"])
            s["cut"] = p.get("cut")
            s["flags"] = {"steadied"}

    segs = _across(segs, tol)
    segs = _merge(_unflip(_settle(segs, 2 * tol)))
    for s in segs:
        if s["box"] is not None:
            s["box"] = _fit_aspect(s["box"])

    for ov in overrides or []:
        if ov.get("mode") != "ok":  # "ok" = looked at and left as is; handled after the review pass
            segs = _apply_override(segs, dict(ov, start=max(0.0, float(ov["start"])), end=min(duration, float(ov["end"]))))

    out = []
    for s in segs:
        if s["end"] - s["start"] <= 1e-6:
            continue
        flags = sorted(s["flags"])
        out.append({"start": round(s["start"], 4), "end": round(s["end"], 4), "box": s["box"], "cut": s.get("cut"),
                    "status": "ok" if s["box"] is not None else "missing", "flags": flags, "review": False})
        if s.get("to") and s["box"] is not None:  # a hand-set slide
            out[-1]["to"] = s["to"]
    # A box set by hand that sits askew on a window of its own size is a slip of the hand or
    # a wrong measurement far more often than a choice: it is flagged. A hand-set box where
    # no such window was found is the reviewer's judgement and is left alone.
    times = [smp["t"] for smp in analysis["samples"]]
    for s in out:
        if "manual" not in s["flags"] or s["box"] is None or s.get("to"):
            continue
        b, w = s["box"], s["box"][2] - s["box"][0]
        on = off = 0
        for smp in analysis["samples"][bisect.bisect_left(times, s["start"]):bisect.bisect_left(times, s["end"])]:
            best = max((iou(b, t["box"]) for t in smp["tiles"] if abs((t["box"][2] - t["box"][0]) - w) <= 0.12 * w), default=0.0)
            if best >= OFF_OK:
                on += 1
            elif best >= OFF_NEAR:
                off += 1
        # askew for a good part of the span: a box that was right until the window moved
        # away under it is as wrong afterwards as one that never fitted
        if off >= 2 and off >= 0.25 * (on + off):
            s["flags"] = sorted(set(s["flags"]) | {"offwindow"})

    def doubtful(s):
        if "manual" in s["flags"]:
            return "offwindow" in s["flags"]
        return s["status"] == "missing" or any(f in REVIEW_FLAGS for f in s["flags"])

    # What a person should look at: spans without the child, and doubtful spans that add
    # up to at least MIN_REVIEW seconds in a row. A blink of a few frames where the box
    # was held or inferred makes no difference to anyone coding behaviour.
    i = 0
    while i < len(out):
        if not doubtful(out[i]):
            i += 1
            continue
        j = i + 1
        while j < len(out) and doubtful(out[j]) and out[j]["start"] - out[j - 1]["end"] < 0.3:
            j += 1
        run = out[i:j]
        if any(s["status"] == "missing" for s in run) or sum(s["end"] - s["start"] for s in run) >= MIN_REVIEW:
            for s in run:
                s["review"] = True
        i = j
    for ov in overrides or []:  # spans the reviewer looked at and accepted
        if ov.get("mode") == "ok":
            for s in out:
                if s["review"] and s["start"] < ov["end"] - 1e-6 and s["end"] > ov["start"] + 1e-6:
                    s["review"] = False
                    s["flags"] = sorted(set(s["flags"]) | {"checked"})
    # A window being dragged is sampled every few frames; between two samples the crop
    # slides from one box to the next ("to") instead of jumping, so the output keeps up.
    for s, n in zip(out, out[1:]):
        a, b = s["box"], n["box"]
        if not a or not b or "manual" in s["flags"] or "manual" in n["flags"] or s["end"] - s["start"] > GLIDE_STEP:
            continue
        w, h = a[2] - a[0], a[3] - a[1]
        if abs((b[2] - b[0]) - w) <= 0.06 * w and abs((b[3] - b[1]) - h) <= 0.06 * h and tol < _shift(a, b) <= 0.5 * w:
            s["to"] = list(b)
    return out


def _settle(segs, tol):
    """Neighbouring segments whose boxes differ by a few pixels are the same window
    measured slightly differently; give them the longer one's box so the output
    does not twitch."""
    # One forward pass over runs of near-identical boxes. (A loop "until nothing changes"
    # can oscillate forever when three slightly different boxes alternate in length.)
    i = 0
    while i < len(segs):
        if segs[i]["box"] is None:
            i += 1
            continue
        j = i + 1
        while j < len(segs) and segs[j]["box"] is not None and \
                (max(abs(p - q) for p, q in zip(segs[j - 1]["box"], segs[j]["box"])) <= tol
                 or (iou(segs[i]["box"], segs[j]["box"]) >= SAME_IOU and _shift(segs[i]["box"], segs[j]["box"]) <= tol)):  # anchored to the run's start: no drifting chains
            j += 1
        run = segs[i:j]
        box = list(max(run, key=lambda s: s["end"] - s["start"])["box"])
        for s in run:
            s["box"] = box
        i = j
    return _merge(segs)


ACROSS_MAX = 0.8  # s: a window on the move can go unread this long and still be followed across the gap
ACROSS_STEP = 1 / 30
DOUBT = {"inferred", "filled", "held", "anchored", "other", "unsure"}


def _across(segs, tol):
    """A window being dragged fast is a blur the finder does not read for a few frames. It
    was at one place before and is at another after, the same size: it went from the one
    to the other, and so does the crop. Whatever was guessed for those frames (the box
    left behind, some other rectangle on the slide) is not where the window was."""
    out, i = [], 0
    while i < len(segs):
        p = out[-1] if out else None
        j, span = i, 0.0
        while p is not None and p["box"] is not None and j < len(segs) and "manual" not in segs[j]["flags"]                 and (segs[j]["box"] is None or (set(segs[j]["flags"]) & DOUBT and iou(p["box"], segs[j]["box"]) < 0.5))                 and span + segs[j]["end"] - segs[j]["start"] <= ACROSS_MAX:
            span += segs[j]["end"] - segs[j]["start"]
            j += 1
        n = segs[j] if i < j < len(segs) else None
        if n is None or n["box"] is None or set(n["flags"]) & (DOUBT | {"manual"}) or set(p["flags"]) & (DOUBT | {"manual"})                 or not _sized_like(n["box"], [p["box"]]) or not tol < _shift(p["box"], n["box"])                 or any(q["box"] is not None and iou(n["box"], q["box"]) >= 0.5 for q in segs[i:j]):
            out.append(segs[i])
            i += 1
            continue
        t0, t1 = segs[i]["start"], segs[j - 1]["end"]
        k = max(1, int(round((t1 - t0) / ACROSS_STEP)))
        for q in range(k):
            f = (q + 1) / (k + 1)
            out.append(dict(p, start=t0 + (t1 - t0) * q / k, end=t0 + (t1 - t0) * (q + 1) / k, flags={"across"},
                            box=[int(round(a + (b - a) * f)) for a, b in zip(p["box"], n["box"])]))
        i = j
    return out


FLIP_MAX = 20.0  # s: a second reading of the same window can hold this long before the first one returns
FLIP_IOU = 0.6   # two readings of one window overlap at least this much
FLIP_BLINK = 1.0  # s: no window goes anywhere else and is back in its exact place this fast; whatever the
                  # reading was (two windows taken for one, a piece of a slide), it was a misreading
FLIP_BACK = SAME_IOU  # "came back to where it was": the box after is the window of the box before


def _unflip(segs):
    """A window read two ways (on some frames an edge inside the picture is taken for the
    border) shows as a box that changes to an overlapping one and then comes back exactly
    to where it was. The window never moved, and the output must not jump in and out with
    the readings: of the two, the one that holds the screen for less time over the whole
    video gives way to the other."""
    total: dict = {}
    for s in segs:
        if s["box"] is not None:
            total[tuple(s["box"])] = total.get(tuple(s["box"]), 0.0) + s["end"] - s["start"]
    i = 1
    while i < len(segs) - 1:
        p = segs[i - 1]
        if p["box"] is None:
            i += 1
            continue
        # the stretch of other readings after p, up to the first box back where p was
        j, span = i, 0.0
        while j < len(segs) and segs[j]["box"] is not None and segs[j]["box"] != p["box"]                 and iou(p["box"], segs[j]["box"]) < FLIP_BACK and "manual" not in segs[j]["flags"] and (iou(p["box"], segs[j]["box"]) >= FLIP_IOU or span + segs[j]["end"] - segs[j]["start"] <= FLIP_BLINK)                 and total.get(tuple(segs[j]["box"]), 0.0) < total.get(tuple(p["box"]), 0.0)                 and span + segs[j]["end"] - segs[j]["start"] <= FLIP_MAX:
            span += segs[j]["end"] - segs[j]["start"]
            j += 1
        if j > i and j < len(segs) and segs[j]["box"] is not None and iou(p["box"], segs[j]["box"]) >= FLIP_BACK:
            for s in segs[i:j]:
                s["box"] = list(p["box"])
                s["cut"] = p.get("cut")
            i = j
        else:
            i += 1
    return segs


def _merge(segs):
    out: list[dict] = []
    for s in segs:
        if out and out[-1]["box"] == s["box"] and (s["box"] is None or out[-1]["flags"] == s["flags"]):
            out[-1]["end"] = s["end"]
            out[-1]["flags"] |= s["flags"]
        else:
            out.append(dict(s, flags=set(s["flags"])))
    return out


def _apply_override(segs, ov):
    a, b = float(ov["start"]), float(ov["end"])
    box = ov.get("box")
    if b <= a:
        return segs
    if ov.get("mode") == "hold":  # reuse the last box before the span
        before = [s for s in segs if s["start"] < a and s["box"] is not None]
        box = (before[-1].get("to") or before[-1]["box"]) if before else None
    elif box is not None:
        box = _fit_aspect([int(round(v)) for v in box])
    to = _fit_aspect([int(round(v)) for v in ov["to"]]) if ov.get("to") and box is not None and ov.get("mode") != "hold" else None
    out = []
    for s in segs:
        if s["end"] <= a or s["start"] >= b:
            out.append(s)
            continue
        if s["start"] < a:
            out.append(dict(s, end=a, flags=set(s["flags"])))
        if s["end"] > b:
            out.append(dict(s, start=b, flags=set(s["flags"])))
    out.append({"start": a, "end": b, "box": box, "flags": {"manual"}})
    if to:
        out[-1]["to"] = to
    out.sort(key=lambda s: s["start"])
    return out


def summarize(segments: list[dict]) -> dict:
    total = sum(s["end"] - s["start"] for s in segments) or 1e-6
    visible = sum(s["end"] - s["start"] for s in segments if s["box"] is not None)
    review = [s for s in segments if s.get("review", s["status"] == "missing")]
    boxes = [s["box"] for s in segments if s["box"] is not None]
    changes = sum(1 for a, b in zip(boxes, boxes[1:]) if a != b)
    return {
        "duration": round(total, 2),
        "visible_s": round(visible, 2),
        "visible_pct": round(100 * visible / total, 1),
        "missing_s": round(total - visible, 2),
        "review_s": round(sum(s["end"] - s["start"] for s in review), 2),
        "review_n": len(review),
        "layout_changes": changes,
    }


def write_csv(segments: list[dict], path: str | Path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "duration_s", "status", "x", "y", "width", "height", "flags", "notes"])
        for s in segments:
            b = s["box"]
            note = "; ".join(FLAG_TEXT.get(f, f) for f in s["flags"])
            if s.get("path"):
                e = s["path"][-1][1]
                note += f" (box at the start; ends at {e[0]},{e[1]} {e[2] - e[0]}x{e[3] - e[1]}; per-frame boxes in the report)"
            w.writerow([s["start"], s["end"], round(s["end"] - s["start"], 4), s["status"],
                        *(([b[0], b[1], b[2] - b[0], b[3] - b[1]]) if b else ["", "", "", ""]),
                        "|".join(s["flags"]), note])
