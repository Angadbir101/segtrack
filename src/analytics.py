"""
analytics.py — turning per-frame detections / masks / track IDs into
scene-level information: line-crossing counts, motion trails and a
segmentation-based occupancy heat-map.
"""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np

from .viz import color_for, FONT, WHITE


class LineCounter:
    """Counts tracked objects crossing a virtual line.

    For a line from P1 to P2 and a point C, the sign of the 2-D cross product
        s = (P2 - P1) x (C - P1)
    tells which side of the line C is on. When a track's anchor point changes
    sign between consecutive frames (and the crossing falls within the segment)
    the object has crossed; the direction of the change gives IN vs OUT.
    Each track ID is counted at most once per direction.
    """

    def __init__(self, p1, p2):
        self.p1 = np.array(p1, float)
        self.p2 = np.array(p2, float)
        self.last_side = {}
        self.counted = set()
        self.n_in = 0
        self.n_out = 0
        self.flash = 0

    def _side(self, c):
        d = self.p2 - self.p1
        v = np.asarray(c, float) - self.p1
        return np.sign(d[0] * v[1] - d[1] * v[0])

    def _within_segment(self, c):
        d = self.p2 - self.p1
        t = np.dot(np.asarray(c, float) - self.p1, d) / (np.dot(d, d) + 1e-9)
        return -0.05 <= t <= 1.05

    def update(self, track_id, point):
        side = self._side(point)
        prev = self.last_side.get(track_id)
        self.last_side[track_id] = side
        if prev is None or side == 0 or prev == side or not self._within_segment(point):
            return None
        key = (track_id, "in" if side > 0 else "out")
        if key in self.counted:
            return None
        self.counted.add(key)
        if side > 0:
            self.n_in += 1
        else:
            self.n_out += 1
        self.flash = 6
        return key[1]

    def draw(self, img):
        c = (0, 255, 255) if self.flash > 0 else (255, 255, 255)
        self.flash = max(0, self.flash - 1)
        p1, p2 = tuple(map(int, self.p1)), tuple(map(int, self.p2))
        cv2.line(img, p1, p2, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.line(img, p1, p2, c, 3, cv2.LINE_AA)
        for p in (p1, p2):
            cv2.circle(img, p, 7, c, -1, cv2.LINE_AA)
        txt = f"IN {self.n_in}  OUT {self.n_out}"
        (tw, th), _ = cv2.getTextSize(txt, FONT, 0.7, 2)
        x, y = p2[0] - tw - 10, p2[1] - 14
        x = max(5, x)
        cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + 6), (0, 0, 0), -1)
        cv2.putText(img, txt, (x, y), FONT, 0.7, c, 2, cv2.LINE_AA)
        return img


class Trails:
    """Keeps the last N anchor points of every track and draws fading polylines."""

    def __init__(self, maxlen=30):
        self.pts = defaultdict(lambda: deque(maxlen=maxlen))

    def update(self, tid, point):
        self.pts[tid].append(tuple(map(int, point)))

    def draw(self, img, active_ids=None):
        for tid, pts in self.pts.items():
            if active_ids is not None and tid not in active_ids:
                continue
            pts = list(pts)
            c = color_for(tid)
            for i in range(1, len(pts)):
                th = max(1, int(1 + 3 * i / len(pts)))
                cv2.line(img, pts[i - 1], pts[i], c, th, cv2.LINE_AA)
        return img


class OccupancyHeatmap:
    """Accumulates instance-mask pixels over time.

    Because it uses segmentation masks (not boxes), only pixels actually
    covered by objects heat up — background inside a bounding box does not.
    A small exponential decay lets the map forget old activity.
    """

    def __init__(self, shape, decay=0.995):
        self.acc = np.zeros(shape[:2], np.float32)
        self.decay = decay

    def update(self, masks=None, boxes=None):
        self.acc *= self.decay
        if masks is not None and len(masks):
            self.acc += np.any(masks, axis=0).astype(np.float32)
        elif boxes is not None:
            for x1, y1, x2, y2 in boxes.astype(int):
                self.acc[y1:y2, x1:x2] += 1.0

    def render(self, img, alpha=0.55):
        if self.acc.max() <= 0:
            return img.copy()
        a = self.acc / self.acc.max()
        a = cv2.GaussianBlur(a, (0, 0), 3)
        hm = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_JET)
        weight = (a[..., None] ** 0.5) * alpha
        return (img * (1 - weight) + hm * weight).astype(np.uint8)


def anchor_point(box):
    """Bottom-centre of a box ≈ where a person's feet touch the ground plane."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, y2)
