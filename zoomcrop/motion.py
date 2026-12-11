"""Follow a window frame by frame while it is dragged or resized.

The analysis samples the video every half second and looks at a handful of frames
in between when the layout changes, so a drag comes out as a few steps. Here the
frames of those moments (and only those) are decoded again and the window is
followed in every one of them: its picture does not change while it moves, so the
previous frame's crop is searched for in the next frame, at a few scales for a
window being resized, and the geometric finder snaps the result onto real edges
whenever it sees them. The result is a per-frame path that the renderer and the
review page interpolate; the rest of the timeline is untouched.

Paths are cached per video (motion.json) under a key made of the span and its end
boxes, so that rebuilding the timeline after a manual fix does not decode anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import av
import cv2
import numpy as np

from .detect import find_tiles, iou

PAD = 0.5          # s decoded before the first and after the last step of a run
JOIN = 2.0         # s: steps closer than this belong to one run (one drag)
MAX_RUN = 20.0     # s: longer "runs" are something else (a slide show of layouts), left alone
SAME_IOU = 0.85    # boxes overlapping this much are the same window, not a step
TEMPLATE_W = 160   # px: the window's picture is matched at about this width
SEARCH = 0.4       # search this share of the box size around the previous place
SCALES = (0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12)
MIN_MATCH = 0.45   # correlation below which the window is lost in that frame
SNAP_EVERY = 4     # frames: how often the geometric finder is asked to tighten the box
SNAP_IOU = 0.8     # a geometric box this close to the tracked one is the same window, measured exactly
SMOOTH = 5         # keyframes: median window that removes a measurement flipping between two boxes


CACHE_VERSION = "v2"


def _key(t0: float, t1: float, a, z, anchors=()) -> str:
    k = f"{CACHE_VERSION}:{t0:.3f}-{t1:.3f}-{','.join(map(str, a))}-{','.join(map(str, z))}"
    if anchors:  # runs without hand-set readings keep the key (and the cached path) they had
        k += "-a" + ";".join(f"{s:.3f},{e:.3f},{','.join(map(str, b))}" for s, e, b in anchors)
    return k


ANCHOR_MAX = 0.5   # s: a hand-set box shorter than this is one reading of a moving window, not a held crop


def _anchor(s: dict) -> bool:
    """A box set by hand (or by the flash repair) for a frame or a few: where the window
    was at that moment. It is a point the per-frame path goes through, not a stop."""
    return bool(s.get("box")) and "manual" in s["flags"] and not s.get("to") and s["end"] - s["start"] < ANCHOR_MAX


def _blocked(s: dict) -> bool:
    return "manual" in s["flags"] and not _anchor(s)


def runs(segments: list[dict]) -> list[tuple[int, int]]:
    """(first, last) indices of segments that make up each run of steps: short
    segments between two windows at different places, none of them a crop held by
    hand. Boxes set by hand for single frames belong to the run they lie in: a run of
    frame-by-frame fixes with the automatic boxes left between them is one movement."""
    out = []
    i = 0
    n = len(segments)
    while i < n - 1:
        a, b = segments[i], segments[i + 1]
        if not (a["box"] and b["box"]) or _blocked(a) or _blocked(b) \
                or (iou(a["box"], b["box"]) >= SAME_IOU and not _anchor(b)):
            i += 1
            continue
        # a step at the boundary i|i+1: extend over following steps that come soon after
        j = i + 1
        while j < n - 1 and segments[j]["box"] and segments[j + 1]["box"] \
                and not _blocked(segments[j + 1]) \
                and segments[j]["end"] - segments[j]["start"] <= JOIN \
                and (iou(segments[j]["box"], segments[j + 1]["box"]) < SAME_IOU
                     or _anchor(segments[j]) or _anchor(segments[j + 1])) \
                and segments[j + 1]["start"] - segments[i]["end"] <= MAX_RUN:
            j += 1
        if _anchor(segments[j]) and j > i + 1:
            j -= 1  # a run ends on a window that stays, not on a single-frame reading
        if not _anchor(segments[j]):
            out.append((i, j))
        i = max(j, i + 1)
    return out


def _interp(path: list, t: float):
    """Box at time t, linearly between the path's keyframes."""
    if t <= path[0][0]:
        return path[0][1]
    if t >= path[-1][0]:
        return path[-1][1]
    lo, hi = 0, len(path) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if path[m][0] <= t:
            lo = m
        else:
            hi = m
    (ta, a), (tb, b) = path[lo], path[hi]
    f = (t - ta) / max(1e-6, tb - ta)
    return [int(round(p + (q - p) * f)) for p, q in zip(a, b)]


def box_at(seg: dict, t: float):
    """The crop box of a segment at time t (per-frame path, glide, or fixed)."""
    if not seg.get("box"):
        return None
    if seg.get("path"):
        return _interp(seg["path"], t)
    if seg.get("to"):
        f = min(1.0, max(0.0, (t - seg["start"]) / max(1e-6, seg["end"] - seg["start"])))
        return [int(round(a + (c - a) * f)) for a, c in zip(seg["box"], seg["to"])]
    return seg["box"]


class Tracker:
    """Follows one box through consecutive frames by matching its picture."""

    def __init__(self, gray: np.ndarray, box):
        self.box = [int(v) for v in box]
        self.tmpl = self._crop(gray, self.box)

    @staticmethod
    def _crop(gray, box):
        H, W = gray.shape
        x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        c = gray[y0:y1, x0:x1]
        s = TEMPLATE_W / c.shape[1]
        return cv2.resize(c, (TEMPLATE_W, max(2, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA)

    def step(self, gray: np.ndarray) -> float:
        """Move the box to where its picture is in this frame; returns the match score."""
        if self.tmpl is None:
            return 0.0
        H, W = gray.shape
        x0, y0, x1, y1 = self.box
        bw, bh = x1 - x0, y1 - y0
        mx, my = int(bw * SEARCH), int(bh * SEARCH)
        rx0, ry0 = max(0, x0 - mx), max(0, y0 - my)
        rx1, ry1 = min(W, x1 + mx), min(H, y1 + my)
        if rx1 - rx0 < 16 or ry1 - ry0 < 16:
            return 0.0
        region = gray[ry0:ry1, rx0:rx1]
        ds = TEMPLATE_W / bw  # same downscale as the template
        small = cv2.resize(region, (max(2, round(region.shape[1] * ds)), max(2, round(region.shape[0] * ds))),
                           interpolation=cv2.INTER_AREA)
        best = (-1.0, None, 1.0)
        for s in SCALES:
            tw, th = max(8, round(self.tmpl.shape[1] * s)), max(8, round(self.tmpl.shape[0] * s))
            if tw >= small.shape[1] or th >= small.shape[0]:
                continue
            t = cv2.resize(self.tmpl, (tw, th), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            r = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
            _, v, _, loc = cv2.minMaxLoc(r)
            # prefer no scale change unless the match is clearly better
            v -= 0.02 * abs(1 - s) / 0.04
            if v > best[0]:
                best = (v, loc, s)
        v, loc, s = best
        if loc is None or v < MIN_MATCH:
            return v if loc is not None else 0.0
        nx0 = rx0 + loc[0] / ds
        ny0 = ry0 + loc[1] / ds
        nw, nh = bw * s, bh * s
        self.box = [int(round(nx0)), int(round(ny0)), int(round(nx0 + nw)), int(round(ny0 + nh))]
        return v

    def snap(self, gray: np.ndarray):
        """Tighten onto a tile the geometric finder sees at the same place."""
        for tl in find_tiles(gray):
            if iou(tl.box, self.box) >= SNAP_IOU:
                self.box = list(tl.box)
                self.tmpl = self._crop(gray, self.box)
                return True
        return False


def _track_window(path: str, t0: float, t1: float, a, z, anchors=()) -> list | None:
    """Per-frame boxes from a (at t0) to z (at t1), or None when the window was lost.
    anchors: (start, end, box) readings set by hand; on those frames the window is where
    the reading says, and the search goes on from there."""
    keys = []
    with av.open(path) as c:
        v = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 0.5) / v.time_base), stream=v)
        tr = None
        n = 0
        lost = 0
        for fr in c.decode(v):
            t = fr.time
            if t is None or t < t0 - 1e-3:
                continue
            if t > t1 + 1e-3:
                break
            gray = fr.to_ndarray(format="gray")
            if tr is None:
                tr = Tracker(gray, a)
                tr.snap(gray)
                keys.append([round(t, 4), list(tr.box)])
                continue
            hit = next((b for s0, e0, b in anchors if s0 - 1e-3 <= t < e0 - 1e-3), None)
            if hit is not None:
                tr.box = [int(v) for v in hit]
                tr.tmpl = tr._crop(gray, tr.box)
                lost = 0
                keys.append([round(t, 4), list(tr.box)])
                continue
            score = tr.step(gray)
            n += 1
            if score < MIN_MATCH:
                lost += 1
                if lost > 3:
                    return None
                keys.append([round(t, 4), list(tr.box)])
                continue
            lost = 0
            if n % SNAP_EVERY == 0:
                tr.snap(gray)
            keys.append([round(t, 4), list(tr.box)])
    if len(keys) < 2:
        return None
    # the track must arrive where the analysis saw the window afterwards
    if iou(keys[-1][1], z) < 0.5:
        return None
    keys[-1][1] = list(z)
    if anchors:
        # one size from start to end unless the window itself changed size: readings of the
        # same window that differ by a few pixels make the picture pulse
        arr = np.array([b for _, b in keys], dtype=float)
        w, h = arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1]
        mw, mh = float(np.median(w)), float(np.median(h))
        if np.abs(w - mw).max() <= 0.06 * mw and np.abs(h - mh).max() <= 0.06 * mh:
            cx, cy = (arr[:, 0] + arr[:, 2]) / 2, (arr[:, 1] + arr[:, 3]) / 2
            zw, zh = z[2] - z[0], z[3] - z[1]
            if abs(zw - mw) <= 0.06 * mw:
                mw, mh = float(zw), float(zh)
            keys = [[t, [int(round(cx[i] - mw / 2)), int(round(cy[i] - mh / 2)),
                         int(round(cx[i] - mw / 2)) + int(round(mw)), int(round(cy[i] - mh / 2)) + int(round(mh))]]
                    for i, (t, _) in enumerate(keys)]
            keys[-1][1] = list(z)
    # a running median over the boxes: a measurement that flips between two readings
    # from frame to frame becomes one steady box, while a real move passes through
    if len(keys) >= SMOOTH:
        arr = np.array([b for _, b in keys], dtype=float)
        half = SMOOTH // 2
        sm = arr.copy()
        for i in range(half, len(keys) - half):
            sm[i] = np.median(arr[i - half:i + half + 1], axis=0)
        keys = [[t, [int(round(v)) for v in sm[i]]] for i, (t, _) in enumerate(keys)]
    return keys


def _linear_path(segments: list[dict], i: int, j: int, t0: float, t1: float) -> list:
    """Fallback: slide through the sampled boxes at the middle of each step."""
    keys = [[round(t0, 4), list(segments[i]["box"])]]
    for s in segments[i + 1:j]:
        keys.append([round((s["start"] + s["end"]) / 2, 4), list(s["box"])])
    keys.append([round(t1, 4), list(segments[j]["box"])])
    return keys


def refine(src: str | Path, segments: list[dict], cache_file: str | Path | None = None,
           compute: bool = True) -> list[dict]:
    """Replace each run of steps with one segment carrying a per-frame path.
    With compute=False only cached paths are used (instant)."""
    cache: dict = {}
    cache_file = Path(cache_file) if cache_file else None
    if cache_file and cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    changed = False
    out = []
    pos = 0
    for i, j in runs(segments):
        out.extend(segments[pos:i])
        first, last = segments[i], segments[j]
        t0 = max(first["start"], first["end"] - PAD)
        t1 = min(last["end"], last["start"] + PAD)
        a, z = first["box"], last["box"]
        anchors = tuple((s["start"], s["end"], tuple(s["box"])) for s in segments[i + 1:j] if _anchor(s))
        key = _key(t0, t1, a, z, anchors)
        path = cache.get(key)
        if path is None and compute:
            try:
                path = _track_window(str(src), t0, t1, a, z, anchors)
            except (OSError, av.FFmpegError):
                path = None
            cache[key] = path or "none"  # "none": not followed (an instant switch): left as cuts
            changed = True
        if not path or path == "none":  # not computed yet, or not a drag: keep the steps
            # (segment i may already be out as the previous run's tail; segment j is left
            # to the next run or the final extend)
            out.extend(segments[max(i, pos):j])
            pos = max(pos, j)
            continue
        flags = sorted(set(f for s in segments[i:j + 1] for f in s["flags"]) | {"moving"})
        moving = {"start": round(t0, 4), "end": round(t1, 4), "box": list(a), "path": path, "cut": None,
                  "status": "ok", "flags": flags, "review": any(s.get("review") for s in segments[i:j + 1])}
        if pos == i + 1 and out and out[-1].get("_src") == i:
            # this run starts on the segment the previous run ended on: shorten that tail
            out[-1]["end"] = round(t0, 4)
            if out[-1]["end"] - out[-1]["start"] <= 1e-6:
                out.pop()
        else:
            head = dict(first, end=round(t0, 4))
            head.pop("to", None)
            if head["end"] - head["start"] > 1e-6:
                out.append(head)
        out.append(moving)
        tail = dict(last, start=round(t1, 4), _src=j)
        if tail["end"] - tail["start"] > 1e-6:
            out.append(tail)
        pos = j + 1
    out.extend(segments[pos:])
    for s in out:
        s.pop("_src", None)
    if changed and cache_file:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cache), encoding="utf-8")
        except OSError:
            pass
    return out
