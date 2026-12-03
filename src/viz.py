"""
viz.py — drawing utilities and per-stage visualisations of the CV pipeline.
"""
from __future__ import annotations

import cv2
import numpy as np

_HEX = ("FF3838 FF9D97 FF701F FFB21D CFD231 48F90A 92CC17 3DDB86 1A9334 00D4BB "
        "2C99A8 00C2FF 344593 6473FF 0018EC 8438FF 520085 CB38FF FF95C8 FF37C7").split()
PALETTE = [tuple(int(h[i:i + 2], 16) for i in (4, 2, 0)) for h in _HEX]  # BGR

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (24, 24, 28)
ACCENT = (255, 194, 0)    # BGR (cyan-ish blue)
WHITE = (245, 245, 245)
GREY = (160, 160, 160)


def color_for(i: int):
    return PALETTE[int(i) % len(PALETTE)]


def put_label(img, text, x, y, color, scale=0.5, thick=1):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y = max(y, th + base + 2)
    cv2.rectangle(img, (int(x), int(y - th - base - 2)), (int(x + tw + 4), int(y)), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (int(x + 2), int(y - base)), FONT, scale,
                (0, 0, 0) if lum > 140 else WHITE, thick, cv2.LINE_AA)


def draw_detections(img, boxes, scores, classes, names, masks=None, ids=None,
                    alpha=0.45, draw_boxes=True, draw_contours=True, label_scale=0.5):
    """Overlay instance masks (alpha-blended + contour) and labelled boxes."""
    out = img.copy()
    if masks is not None and len(masks):
        overlay = out.copy()
        for i, m in enumerate(masks):
            c = color_for(ids[i] if ids is not None else classes[i])
            overlay[m] = c
        out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
        if draw_contours:
            for i, m in enumerate(masks):
                c = color_for(ids[i] if ids is not None else classes[i])
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, cnts, -1, c, 2, cv2.LINE_AA)
    if draw_boxes:
        for i, (b, s, k) in enumerate(zip(boxes, scores, classes)):
            c = color_for(ids[i] if ids is not None else k)
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(out, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
            txt = f"{names[int(k)]} {s:.2f}"
            if ids is not None:
                txt = f"#{int(ids[i])} " + txt
            put_label(out, txt, x1, y1, c, label_scale)
    return out


def draw_candidates(img, boxes, scores, max_draw=2000):
    """Pre-NMS candidates, coloured by confidence (blue = low, red = high)."""
    out = img.copy()
    if len(scores) == 0:
        return out
    order = scores.argsort()[:max_draw]
    lo, hi = scores.min(), scores.max()
    for i in order:
        t = (scores[i] - lo) / (hi - lo + 1e-9)
        c = cv2.applyColorMap(np.uint8([[int(t * 255)]]), cv2.COLORMAP_JET)[0, 0].tolist()
        x1, y1, x2, y2 = map(int, boxes[i])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 1, cv2.LINE_AA)
    return out


def heatmap_overlay(img, conf_map, alpha=0.55):
    """Up-sample a coarse per-anchor confidence grid and blend it onto img."""
    h, w = img.shape[:2]
    hm = cv2.resize(conf_map.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    hm = cv2.applyColorMap((hm.clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(hm, alpha, img, 1 - alpha, 0)


def draw_grid(img, stride, color=(255, 255, 255), alpha=0.25):
    out = img.copy()
    h, w = img.shape[:2]
    for x in range(0, w, stride):
        cv2.line(out, (x, 0), (x, h), color, 1)
    for y in range(0, h, stride):
        cv2.line(out, (0, y), (w, y), color, 1)
    return cv2.addWeighted(out, alpha, img, 1 - alpha, 0)


def normalise_u8(a):
    a = a.astype(np.float32)
    a = (a - a.min()) / (a.max() - a.min() + 1e-9)
    return (a * 255).astype(np.uint8)


def proto_grid(protos, cols=8, cell=110, pad=4):
    """Tile the 32 prototype masks as colour-mapped thumbnails."""
    n = len(protos)
    rows = int(np.ceil(n / cols))
    H = rows * (cell + pad) + pad
    W = cols * (cell + pad) + pad
    canvas = np.full((H, W, 3), BG, np.uint8)
    for i, p in enumerate(protos):
        r, c = divmod(i, cols)
        th = cv2.applyColorMap(normalise_u8(p), cv2.COLORMAP_VIRIDIS)
        th = cv2.resize(th, (cell, cell), interpolation=cv2.INTER_LINEAR)
        y, x = pad + r * (cell + pad), pad + c * (cell + pad)
        canvas[y:y + cell, x:x + cell] = th
        cv2.putText(canvas, str(i), (x + 4, y + 16), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
    return canvas


def coeff_bars(coeffs, w=520, h=160, color=ACCENT):
    """Bar chart of one detection's 32 mask coefficients."""
    canvas = np.full((h, w, 3), BG, np.uint8)
    n = len(coeffs)
    m = np.abs(coeffs).max() + 1e-9
    mid = h // 2
    bw = w / n
    cv2.line(canvas, (0, mid), (w, mid), GREY, 1)
    for i, v in enumerate(coeffs):
        x1 = int(i * bw + 1)
        x2 = int((i + 1) * bw - 1)
        y = int(mid - v / m * (h / 2 - 6))
        cv2.rectangle(canvas, (x1, min(mid, y)), (x2, max(mid, y)),
                      color if v > 0 else (90, 90, 255), -1)
    return canvas


def fit(img, w, h, bg=BG):
    """Resize preserving aspect ratio and centre on a w x h canvas."""
    ih, iw = img.shape[:2]
    r = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * r)), max(1, int(ih * r))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), bg, np.uint8)
    y, x = (h - nh) // 2, (w - nw) // 2
    canvas[y:y + nh, x:x + nw] = rs
    return canvas


def text_block(canvas, lines, x, y, scale=0.6, color=WHITE, gap=1.6, thick=1):
    for i, ln in enumerate(lines):
        cv2.putText(canvas, ln, (x, int(y + i * 22 * scale * gap)), FONT, scale, color, thick, cv2.LINE_AA)
    return canvas


def caption(frame, title, subtitle="", step=None):
    """Bottom caption bar used in the demo video and pipeline view."""
    h, w = frame.shape[:2]
    bar_h = 78 if subtitle else 50
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (12, 12, 14), -1)
    frame[:] = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)
    x = 20
    if step is not None:
        tag = f"STEP {step}"
        cv2.rectangle(frame, (x, h - bar_h + 12), (x + 82, h - bar_h + 38), ACCENT, -1)
        cv2.putText(frame, tag, (x + 7, h - bar_h + 31), FONT, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        x += 96
    cv2.putText(frame, title, (x, h - bar_h + 33), FONT, 0.8, WHITE, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(frame, subtitle, (20, h - 18), FONT, 0.55, GREY, 1, cv2.LINE_AA)
    return frame


def hud(frame, lines, x=10, y=10, scale=0.55):
    """Semi-transparent heads-up display panel in the top-left corner."""
    pad = 8
    widths = [cv2.getTextSize(l, FONT, scale, 1)[0][0] for l in lines] or [0]
    lh = int(26 * scale / 0.55)
    w = max(widths) + 2 * pad
    h = lh * len(lines) + pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    for i, l in enumerate(lines):
        cv2.putText(frame, l, (x + pad, y + pad + lh * i + int(lh * 0.6)), FONT, scale, WHITE, 1, cv2.LINE_AA)
    return frame


def pipeline_panel(res, W=1280, H=720):
    """2x2 grid summarising a single frame's pipeline (used by live_demo 'p' mode)."""
    cw, ch = W // 2, H // 2
    lb = res.letterboxed
    p3 = heatmap_overlay(lb, res.scale_conf[0])
    cand_lb = draw_candidates(res.image, res.cand_boxes, res.cand_scores)
    final = draw_detections(res.image, res.boxes, res.scores, res.classes, res.names, res.masks)
    tiles = [
        (draw_grid(lb, 32), f"1. Letterbox input {lb.shape[1]}x{lb.shape[0]} (32px grid)"),
        (p3, "2. P3 (stride 8) class-confidence map"),
        (cand_lb, f"3. {len(res.cand_scores)} candidates > conf (pre-NMS)"),
        (final, f"4. {len(res.scores)} instances after NMS + masks"),
    ]
    canvas = np.full((H, W, 3), BG, np.uint8)
    for i, (img, t) in enumerate(tiles):
        r, c = divmod(i, 2)
        tile = fit(img, cw, ch)
        cv2.rectangle(tile, (0, 0), (cw, 28), (0, 0, 0), -1)
        cv2.putText(tile, t, (8, 20), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
        canvas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = tile
    cv2.line(canvas, (cw, 0), (cw, H), (60, 60, 60), 2)
    cv2.line(canvas, (0, ch), (W, ch), (60, 60, 60), 2)
    return canvas
