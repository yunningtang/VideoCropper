"""A small copy of the recording for the review screen.

Zoom recordings are big (up to 5K at 60 fps) and keyframes are seconds apart, so a
browser stalls on every seek. The review copy is at most 1280 px wide, has a keyframe
every half second and the index at the front; timestamps are kept, so a frame in the
copy is the same frame in the original. It is made once per video, in the background,
and removed again when the video is marked as reviewed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import av

from .render import AUDIO_COPY_OK

MAX_W = 1280
CRF = 24


def make_review_copy(src: str | Path, dst: str | Path, progress: Callable[[float], None] | None = None,
                     cancel: Callable[[], bool] | None = None):
    dst = Path(dst)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    inp = av.open(str(src))
    out = av.open(str(tmp), "w", options={"movflags": "faststart"})
    try:
        iv = inp.streams.video[0]
        iv.thread_type = "AUTO"
        W, H = iv.width, iv.height
        scale = min(1.0, MAX_W / W)
        w, h = int(W * scale) & ~1, int(H * scale) & ~1
        fps = float(iv.average_rate or 30)
        duration = float(iv.duration * iv.time_base) if iv.duration else (inp.duration or 0) / 1e6
        ov = out.add_stream("libx264", rate=iv.average_rate or 30)
        ov.width, ov.height, ov.pix_fmt = w, h, "yuv420p"
        ov.codec_context.time_base = iv.time_base
        ov.options = {"crf": str(CRF), "preset": "veryfast", "g": str(max(1, round(fps / 2))), "keyint_min": "1"}
        ia = next((a for a in inp.streams.audio), None)
        oa = resampler = None
        if ia is not None and ia.codec_context.name in AUDIO_COPY_OK:
            oa = out.add_stream_from_template(ia)
        elif ia is not None:
            try:
                rate = int(ia.codec_context.sample_rate or 48000)
                oa = out.add_stream("aac", rate=rate)
                layout = "stereo" if (ia.codec_context.channels or 2) >= 2 else "mono"
                oa.codec_context.layout = layout
                resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
            except Exception:
                oa = None
        streams = [iv] + ([ia] if oa is not None else [])
        n = 0
        for packet in inp.demux(streams):
            if packet.stream.type == "audio":
                if resampler is not None:
                    for af in packet.decode():
                        for rf in resampler.resample(af):
                            for p in oa.encode(rf):
                                out.mux(p)
                elif packet.dts is not None:
                    packet.stream = oa
                    out.mux(packet)
                continue
            for frame in packet.decode():
                f = frame.reformat(width=w, height=h, format="yuv420p")
                f.pts = frame.pts
                f.time_base = iv.time_base
                for p in ov.encode(f):
                    out.mux(p)
                n += 1
                if n % 100 == 0:
                    if cancel and cancel():
                        raise RuntimeError("cancelled")
                    if progress and duration > 0 and frame.time:
                        progress(min(1.0, frame.time / duration))
        if resampler is not None:
            for rf in resampler.resample(None):
                for p in oa.encode(rf):
                    out.mux(p)
            for p in oa.encode():
                out.mux(p)
        for p in ov.encode():
            out.mux(p)
        out.close()
        inp.close()
        tmp.replace(dst)
    except BaseException:
        out.close()
        inp.close()
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
