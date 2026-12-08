"""Learned tile finder: a small YOLO model that recognises camera pictures on screen.

Unlike detect.find_tiles it does not need the tile's border to be visible, so a tile
under a context menu, with the mouse over it, or with white content against a white
slide is still found. Its boxes are a few pixels loose; detect._snap pulls each side
onto the nearest real edge when there is one. The model file is produced by
tools/train.py and runs through onnxruntime (already needed for OCR); when the file is
missing, the geometric finder alone is used.
"""
from __future__ import annotations

from pathlib import Path

import os
import cv2
import numpy as np

from .detect import ASPECT, Tile, _snap, _title_bar_end, iou, settle_sides, side_support

MODEL_FILE = Path(__file__).resolve().parent / "models" / "tiles.onnx"
CONF = 0.35     # detections below this confidence are dropped
NMS_IOU = 0.5
TWIN_IOU = 0.5     # a geometric box overlapping a learned one this much is the same tile, measured exactly
PHANTOM_IOU = 0.25  # ... overlapping less than TWIN_IOU but at least this much is a phantom and is dropped


class TileDetector:
    def __init__(self, path: Path = MODEL_FILE, threads: int | None = None):
        if threads is None:  # four analyses run at once: share the cores instead of oversubscribing them
            threads = max(2, min(8, (os.cpu_count() or 8) // 4))
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        # the GPU when the installed onnxruntime offers one (onnxruntime-directml on
        # Windows: any DirectX 12 card, no CUDA needed), else the CPU
        avail = ort.get_available_providers()
        providers = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
        if "DmlExecutionProvider" in providers:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(str(path), so, providers=providers + ["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        self.size = int(inp.shape[2]), int(inp.shape[3])  # (h, w), fixed at export

    @staticmethod
    def available(path: Path = MODEL_FILE) -> bool:
        return path.exists()

    def detect(self, bgr: np.ndarray, gray: np.ndarray | None = None) -> list[Tile]:
        H, W = bgr.shape[:2]
        ih, iw = self.size
        r = min(ih / H, iw / W)
        nw, nh = round(W * r), round(H * r)
        canvas = np.full((ih, iw, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.name: np.ascontiguousarray(x)})[0][0]  # (4 + classes, N)
        boxes, scores = out[:4].T, out[4:].max(axis=0)
        keep = scores >= CONF
        boxes, scores = boxes[keep], scores[keep]
        if not len(boxes):
            return []
        xywh = [[float(b[0] - b[2] / 2), float(b[1] - b[3] / 2), float(b[2]), float(b[3])] for b in boxes]
        idx = cv2.dnn.NMSBoxes(xywh, scores.tolist(), CONF, NMS_IOU)
        idx = [int(i) for i in np.asarray(idx).ravel()] if len(idx) else []
        if gray is None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tiles = []
        for i in idx:
            cx, cy, w, h = (float(v) / r for v in boxes[i])
            x0, y0, x1, y1 = int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))
            # on-screen sides are refined to the picture's real edge; a side at the frame
            # boundary is probably the tile running off-screen, and the aspect ratio then
            # says how far
            sides = "".join(s for s, on in (("t", y0 > 2), ("b", y1 < H - 2), ("l", x0 > 2), ("r", x1 < W - 2)) if on)
            x0, y0, x1, y1 = _snap(gray, (max(0, x0), max(0, y0), min(W, x1), min(H, y1)), sides, win=8)
            # a floating window shows a dark title bar above the picture while the mouse
            # is over it; the model's box takes it in, the crop should not
            if "t" in sides and y1 - y0 > 0:
                yt = _title_bar_end(gray, x0, x1, y0, max(16, int(H * 0.06)))
                if yt > y0:
                    y0 = yt
                    y1 = min(H, y0 + round((x1 - x0) / ASPECT)) if "b" in sides else y1
            clip = ""
            if "t" not in sides and "b" in sides:
                y0, clip = y1 - round((x1 - x0) / ASPECT), "top"
            elif "b" not in sides and "t" in sides:
                y1, clip = y0 + round((x1 - x0) / ASPECT), "bottom"
            elif "l" not in sides and "r" in sides:
                x0, clip = x1 - round((y1 - y0) * ASPECT), "left"
            elif "r" not in sides and "l" in sides:
                x1, clip = x0 + round((y1 - y0) * ASPECT), "right"
            if clip and not ((clip == "top" and y0 < -2) or (clip == "bottom" and y1 > H + 2)
                             or (clip == "left" and x0 < -2) or (clip == "right" and x1 > W + 2)):
                clip = ""  # it just touches the frame edge
            if x1 - x0 < 24 or y1 - y0 < 14:
                continue
            tiles.append(Tile(x0, y0, x1, y1, float(scores[i]), clip, src="model"))
        return tiles


def _overlap(a: Tile, b: Tile) -> float:
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return ix * iy


def merge(learned: list[Tile], geometric: list[Tile], gray=None) -> list[Tile]:
    """The learned boxes come first; geometric boxes that overlap none of them are kept
    (they are exact when they exist). A geometric box that agrees with a learned one
    replaces it, since its sides are measured rather than regressed. A geometric box
    that partly overlaps a learned one without being it is a phantom: a rectangle
    straddling two neighbouring tiles, or a piece of one, and is dropped.
    gray: the frame itself. With it, "measured" is checked: a geometric box takes the
    model's place only with its sides brought onto real edges, and not at all when it
    then still sits on edges worse than the model's box does."""
    out = []
    used = set()

    def twin_of(g: Tile, tl: Tile) -> bool:
        """Same tile measured twice: same size, and not displaced by more than a fifth
        of it. A geometric box of another size is a piece of the tile or a box grown
        into the slide; one of the same size shifted further is the finder's guess of a
        tile running off-screen, both phantoms."""
        if abs(g.w - tl.w) > 0.08 * tl.w or abs(g.h - tl.h) > 0.08 * tl.h:
            return False
        if g.clip and not tl.clip:
            return False  # a box running off-screen is not the window the model sees whole
        dx = abs((g.x0 + g.x1) - (tl.x0 + tl.x1)) / 2
        dy = abs((g.y0 + g.y1) - (tl.y0 + tl.y1)) / 2
        return dx <= 0.12 * tl.w and dy <= 0.12 * tl.h

    def frames_it(g: Tile, tl: Tile) -> bool:
        """The model's box is the wrong shape (it cut the top off a tile, or took in the
        name strip below it) and a well-backed 16:9 geometric box holds it: that box is
        the tile."""
        if abs(g.w / g.h - ASPECT) > 0.04 * ASPECT or abs(tl.w / tl.h - ASPECT) < 0.08 * ASPECT:
            return False
        # well-backed: by its own score, or by the frame itself, with every side on an
        # edge. A window with dark bars beside its picture is such a box: the model sees
        # the picture, the bars' outer edges are the window's.
        if g.score < 0.9 and (gray is None or g.clip or side_support(gray, g.box) < 0.8):
            return False
        ix = max(0, min(g.x1, tl.x1) - max(g.x0, tl.x0))
        iy = max(0, min(g.y1, tl.y1) - max(g.y0, tl.y0))
        if ix * iy >= 0.8 * tl.w * tl.h and g.w * g.h <= 1.6 * tl.w * tl.h:
            return True
        # or the model's box ran on into the neighbouring tile (two windows side by side
        # with a faint line between them): the 16:9 box inside it is the tile
        return ix * iy >= 0.9 * g.w * g.h and g.w * g.h >= 0.6 * tl.w * tl.h

    # The model can cut one window in two along a strong edge inside its picture (a
    # bed frame, a shelf): two boxes of the wrong shape, stacked or side by side, that a
    # well-backed 16:9 geometric box holds and that between them fill it. That box is
    # the window.
    learned = list(learned)
    for g in geometric:
        if g.score < 0.9 or abs(g.w / g.h - ASPECT) > 0.04 * ASPECT:
            continue
        parts = [tl for tl in learned if abs(tl.w / tl.h - ASPECT) >= 0.08 * ASPECT and _overlap(g, tl) >= 0.8 * tl.w * tl.h]
        if len(parts) < 2 or sum(tl.w * tl.h for tl in parts) < 0.7 * g.w * g.h:
            continue
        learned = [tl for tl in learned if tl not in parts]
        learned.append(Tile(g.x0, g.y0, g.x1, g.y1, max([g.score] + [tl.score for tl in parts]), g.clip, g.cut, src="both"))
        used.add(id(g))

    # The model can also take two windows lying side by side (or one above the other) for
    # one. A well-backed 16:9 geometric box that fills one end of such a box leaves the
    # other window as the rest of it.
    for tl in list(learned):
        if abs(tl.w / tl.h - ASPECT) < 0.3 * ASPECT:
            continue
        for g in geometric:
            if g.score < 0.9 or abs(g.w / g.h - ASPECT) > 0.04 * ASPECT or _overlap(g, tl) < 0.9 * g.w * g.h:
                continue
            ty, tx = 0.08 * tl.h, 0.08 * tl.w
            rest = None
            if abs(g.y0 - tl.y0) <= ty and abs(g.y1 - tl.y1) <= ty:      # side by side
                if abs(g.x0 - tl.x0) <= 0.08 * g.w:
                    rest = (g.x1, tl.y0, tl.x1, tl.y1)
                elif abs(g.x1 - tl.x1) <= 0.08 * g.w:
                    rest = (tl.x0, tl.y0, g.x0, tl.y1)
            elif abs(g.x0 - tl.x0) <= tx and abs(g.x1 - tl.x1) <= tx:    # stacked
                if abs(g.y0 - tl.y0) <= 0.08 * g.h:
                    rest = (tl.x0, g.y1, tl.x1, tl.y1)
                elif abs(g.y1 - tl.y1) <= 0.08 * g.h:
                    rest = (tl.x0, tl.y0, tl.x1, g.y0)
            if rest is None or rest[2] - rest[0] < 16 or rest[3] - rest[1] < 16                     or abs((rest[2] - rest[0]) / (rest[3] - rest[1]) - ASPECT) > 0.08 * ASPECT:
                continue
            if gray is not None:
                rest = settle_sides(gray, rest)
            learned.remove(tl)
            learned.append(Tile(*rest, tl.score, src="model"))
            break

    for tl in learned:
        # the model's box can be off by a sidebar's width (icons next to the tile get
        # included); a geometric box that is the same tile measured on its real edges
        # replaces it
        twin = max((g for g in geometric if iou(g.box, tl.box) >= TWIN_IOU and g.score >= 0.6 and (twin_of(g, tl) or frames_it(g, tl))),
                   key=lambda g: iou(g.box, tl.box), default=None)
        if twin is not None and gray is not None and not twin.clip:
            box = settle_sides(gray, twin.box)
            if twin_of(twin, tl) and side_support(gray, box) < 0.5 and side_support(gray, tl.box, 4) >= side_support(gray, box) + 0.25:
                # still on no edge where the model's box is on one: the model's is the window
                used.add(id(twin))
                twin = None
            elif box != twin.box:
                used.add(id(twin))
                twin = Tile(*box, twin.score, twin.clip, twin.cut)
        if twin is not None:
            out.append(Tile(twin.x0, twin.y0, twin.x1, twin.y1, max(twin.score, tl.score), twin.clip or tl.clip, twin.cut, src="both"))
            used.add(id(twin))
        else:
            out.append(tl)
    kept = list(out)  # the learned boxes (or their twins): geometric boxes are judged against these only
    def piece_of(g: Tile) -> bool:
        """A rectangle inside a window the model found, with sides that lie on no edge of
        the frame: lines of the picture (a chair, a window frame behind the child) closed
        into a box. A real window inside another has its own edges and stays."""
        if gray is None:
            return False
        # only inside a window that is itself certain, every side of it on an edge: where
        # the frame backs neither box, the measure says nothing about the smaller one
        inside = any(_overlap(g, o) >= 0.9 * g.w * g.h and g.w * g.h <= 0.7 * o.w * o.h
                     and side_support(gray, o.box) >= 0.8 for o in kept)
        return inside and side_support(gray, g.box) < 0.5

    for g in geometric:
        if id(g) not in used and all(iou(g.box, o.box) < PHANTOM_IOU for o in kept) and not piece_of(g):
            out.append(g)
    return out
