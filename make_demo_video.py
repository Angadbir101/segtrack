
import argparse
import glob
import json
import os
import shutil
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.analytics import LineCounter, OccupancyHeatmap, Trails, anchor_point
from src.pipeline import YOLOPipeline, box_iou, letterbox
from src.viz import (BG, coeff_bars, draw_candidates, draw_detections, draw_grid, fit,
                     heatmap_overlay, normalise_u8, proto_grid)

W, H, FPS = 1280, 720, 25
CONTENT_H = 632               # area above the caption bar
ACCENT = (0, 194, 255)        # RGB for PIL text
WHITE_RGB = (245, 245, 245)
GREY_RGB = (165, 165, 170)

# --------------------------------------------------------------------------- #
# Text rendering (PIL TrueType for crisp text, falls back to OpenCV Hershey)
# --------------------------------------------------------------------------- #
_FONT_CANDIDATES = {
    False: ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf",
            "C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
    True: ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf",
           "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
}
_font_cache = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        f = None
        for c in _FONT_CANDIDATES[bold]:
            try:
                f = ImageFont.truetype(c, size)
                break
            except OSError:
                continue
        _font_cache[key] = f
    return _font_cache[key]


def ptext(img, items):
    """items: list of (text, (x, y), size, rgb, bold). Draws in-place on a BGR image."""
    if font(20) is None:  # no TrueType font available
        for t, (x, y), s, c, b in items:
            cv2.putText(img, t, (x, y + s), cv2.FONT_HERSHEY_SIMPLEX, s / 32, c[::-1], 2 if b else 1, cv2.LINE_AA)
        return img
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    for t, xy, s, c, b in items:
        d.text(xy, t, font=font(s, b), fill=c)
    img[:] = np.asarray(pil)[:, :, ::-1]
    return img


def text_w(t, size, bold=False):
    f = font(size, bold)
    return int(f.getlength(t)) if f else len(t) * size // 2


def caption(frame, title, sub="", step=None):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, CONTENT_H), (W, H), (14, 14, 16), -1)
    frame[:] = cv2.addWeighted(overlay, 0.92, frame, 0.08, 0)
    cv2.line(frame, (0, CONTENT_H), (W, CONTENT_H), (0, 194, 255)[::-1], 2)
    x = 24
    items = []
    if step is not None:
        cv2.rectangle(frame, (x, CONTENT_H + 14), (x + 86, CONTENT_H + 44), (255, 194, 0), -1)
        items.append((f"STEP {step}", (x + 9, CONTENT_H + 18), 18, (0, 0, 0), True))
        x += 102
    items.append((title, (x, CONTENT_H + 14), 26, WHITE_RGB, True))
    if sub:
        items.append((sub, (24, CONTENT_H + 54), 18, GREY_RGB, False))
    return ptext(frame, items)


def panel_title(img, t, size=18):
    cv2.rectangle(img, (0, 0), (img.shape[1], size + 14), (0, 0, 0), -1)
    return ptext(img, [(t, (10, 5), size, WHITE_RGB, False)])


def card(title, lines=(), kicker=None):
    f = np.full((H, W, 3), BG, np.uint8)
    cv2.rectangle(f, (80, 250), (88, 250 + 70), (255, 194, 0), -1)
    items = []
    if kicker:
        items.append((kicker, (110, 205), 22, ACCENT, True))
    items.append((title, (110, 250), 44, WHITE_RGB, True))
    for i, ln in enumerate(lines):
        items.append((ln, (110, 345 + i * 36), 24, GREY_RGB, False))
    return ptext(f, items)


# --------------------------------------------------------------------------- #
# Video writer with holds and cross-fades
# --------------------------------------------------------------------------- #
class Film:
    def __init__(self, path):
        self.path = path
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        self.last = np.zeros((H, W, 3), np.uint8)
        self.n = 0

    def write(self, f):
        if f.shape[:2] != (H, W):
            f = cv2.resize(f, (W, H))
        self.vw.write(f)
        self.last = f
        self.n += 1

    def fade_to(self, f, secs=0.4):
        a = self.last
        k = max(1, int(secs * FPS))
        for i in range(1, k + 1):
            self.write(cv2.addWeighted(f, i / k, a, 1 - i / k, 0))

    def hold(self, f, secs, fade=0.4):
        if fade:
            self.fade_to(f, fade)
        for _ in range(int(secs * FPS)):
            self.write(f)

    def close(self):
        self.vw.release()


def side_by_side(a, b, ta, tb):
    cw = W // 2 - 6
    A = panel_title(fit(a, cw, CONTENT_H), ta)
    B = panel_title(fit(b, cw, CONTENT_H), tb)
    f = np.full((H, W, 3), BG, np.uint8)
    f[:CONTENT_H, :cw] = A
    f[:CONTENT_H, W - cw:] = B
    return f


def full(img, title=None):
    f = np.full((H, W, 3), BG, np.uint8)
    f[:CONTENT_H] = fit(img, W, CONTENT_H)
    if title:
        panel_title(f, title)
    return f


# --------------------------------------------------------------------------- #
# Part 1 — pipeline walkthrough on one image
# --------------------------------------------------------------------------- #
def nms_steps(boxes, scores, classes, iou_thr):
    """Greedy class-aware NMS that records which boxes each kept box suppressed."""
    off = boxes + classes[:, None] * 1e5
    order = scores.argsort()[::-1]
    steps = []
    while order.size:
        i = order[0]
        rest = order[1:]
        if rest.size:
            ious = box_iou(off[i:i + 1], off[rest])[0]
            sup = rest[ious > iou_thr]
            order = rest[ious <= iou_thr]
        else:
            sup, order = np.array([], int), rest
        steps.append((i, sup))
    return steps


def part1(film, pipe, img_path, extra_imgs):
    img = cv2.imread(img_path)
    pipe(img)  # warm-up
    r = pipe(img)
    h, w = img.shape[:2]
    lb = r.letterboxed
    LH, LW = lb.shape[:2]
    n_anchor = sum(m.size for m in r.scale_conf)

    film.hold(card("Part 1 - Inside the pipeline",
                   ["One image, followed through every computer-vision stage.",
                    "Pre-/post-processing is hand-written (src/pipeline.py);",
                    "only the CNN forward pass uses pretrained YOLOv8n-seg weights."],
                   kicker="SEGTRACK"), 4)

    # 1 input
    f = full(img)
    film.hold(caption(f, "Input image", f"{w} x {h} pixels, 3-channel BGR (OpenCV). Any size or aspect ratio.", 1), 3)

    # 2 letterbox: original | full square letterbox | minimal-rectangle letterbox (what we use)
    sq, _ = letterbox(img, pipe.imgsz, auto=False)
    f = np.full((H, W, 3), BG, np.uint8)
    cw = W // 3 - 6
    for i, (t, tt) in enumerate([(img, f"original  {w}x{h}"),
                                 (draw_grid(sq, 32, alpha=0.35), "square letterbox 640x640"),
                                 (draw_grid(lb, 32, alpha=0.35), f"minimal rectangle {LW}x{LH} (used)")]):
        tile = panel_title(fit(t, cw, CONTENT_H), tt, 16)
        f[:CONTENT_H, i * (cw + 9):i * (cw + 9) + cw] = tile
    film.hold(caption(f, "Letterbox resize + normalise",
                      f"scale = min(640/h, 640/w) = {r.info.ratio:.3f}, keeps aspect ratio; grey (114) padding "
                      f"only up to a multiple of 32. Then BGR->RGB, /255, HWC->CHW.", 2), 5)

    # 3 multi-scale heat-maps
    f = np.full((H, W, 3), BG, np.uint8)
    cw = W // 3 - 6
    names = ["P3  stride 8", "P4  stride 16", "P5  stride 32"]
    for i, cm in enumerate(r.scale_conf):
        tile = fit(heatmap_overlay(lb, cm, 0.6), cw, CONTENT_H)
        panel_title(tile, f"{names[i]}  ({cm.shape[1]}x{cm.shape[0]} cells)")
        f[:CONTENT_H, i * (cw + 9):i * (cw + 9) + cw] = tile
    film.hold(caption(f, "Multi-scale detection heads (PAN-FPN)",
                      f"{n_anchor} anchor points; colour = best class score per cell. "
                      f"Fine P3 grid finds small objects, coarse P5 finds large ones.", 3), 5)

    # 4 candidates
    cand = draw_candidates(img, r.cand_boxes, r.cand_scores)
    f = full(cand, "colour = confidence (blue low -> red high)")
    film.hold(caption(f, "Confidence filter",
                      f"{len(r.cand_scores)} of {n_anchor} anchors have max class score > {pipe.conf}. "
                      f"Each object is predicted many times by neighbouring cells.", 4), 4)

    # 5 animated NMS
    steps = nms_steps(r.cand_boxes, r.cand_scores, r.cand_classes, pipe.iou)
    alive = np.ones(len(r.cand_scores), bool)
    kept = []
    film.fade_to(caption(full(cand), "Non-Maximum Suppression (written from scratch)",
                         "Take the highest score, delete every box with IoU > 0.45 to it, repeat.", 5))
    per_step = max(4, int(min(0.7, 8.0 / max(len(steps), 1)) * FPS))
    for k, sup in steps:
        base = img.copy()
        for j in np.where(alive)[0]:
            x1, y1, x2, y2 = map(int, r.cand_boxes[j])
            cv2.rectangle(base, (x1, y1), (x2, y2), (170, 170, 170), 1, cv2.LINE_AA)
        for j in sup:
            x1, y1, x2, y2 = map(int, r.cand_boxes[j])
            cv2.rectangle(base, (x1, y1), (x2, y2), (40, 40, 255), 2, cv2.LINE_AA)
        kept.append(k)
        for j in kept:
            x1, y1, x2, y2 = map(int, r.cand_boxes[j])
            cv2.rectangle(base, (x1, y1), (x2, y2), (60, 220, 60), 3, cv2.LINE_AA)
        f = caption(full(base, "green = kept    red = suppressed now    grey = still to process"),
                    "Non-Maximum Suppression (written from scratch)",
                    f"step {len(kept)}: keep '{r.names[int(r.cand_classes[k])]}' "
                    f"{r.cand_scores[k]:.2f}, suppress {len(sup)} overlapping boxes  |  "
                    f"{len(r.cand_scores)} -> {len(steps)} detections", 5)
        for _ in range(per_step):
            film.write(f)
        alive[k] = False
        alive[sup] = False
    nms_out = draw_detections(img, r.boxes, r.scores, r.classes, r.names, label_scale=0.6)
    film.hold(caption(side_by_side(cand, nms_out, f"before NMS: {len(r.cand_scores)} boxes",
                                   f"after NMS: {len(r.scores)} boxes"),
                      "Non-Maximum Suppression (written from scratch)",
                      f"{len(r.cand_scores)} -> {len(r.scores)} detections. Class-aware: boxes of different "
                      f"classes never suppress each other.", 5), 3.5)

    # 6 prototypes
    pg = proto_grid(r.protos, cols=8, cell=140)
    film.hold(caption(full(pg), "32 prototype masks (ProtoNet branch)",
                      f"Predicted once per image at 1/4 resolution ({r.protos.shape[2]}x{r.protos.shape[1]}); "
                      f"every instance mask is a mix of these.", 6), 4.5)

    # 7 mask assembly for the largest instance
    if len(r.scores):
        areas = r.masks.reshape(len(r.masks), -1).sum(1)
        k = int(areas.argmax())
        c = r.coeffs[k]
        lin = c @ r.protos.reshape(len(c), -1)
        lin = lin.reshape(r.protos.shape[1:])
        bars = coeff_bars(c, w=600, h=300)
        p_lin = cv2.applyColorMap(normalise_u8(lin), cv2.COLORMAP_VIRIDIS)
        p_sig = cv2.applyColorMap((r.proto_masks[k] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        one = draw_detections(img, r.boxes[k:k + 1], r.scores[k:k + 1], r.classes[k:k + 1], r.names,
                              masks=r.masks[k:k + 1], alpha=0.55, label_scale=0.7)
        f = np.full((H, W, 3), BG, np.uint8)
        cw = W // 4 - 6
        tiles = [(bars, "a) 32 coefficients c_i"), (p_lin, "b) sum c_i * P_i"),
                 (p_sig, "c) sigmoid + crop to box"), (one, "d) upsample, threshold 0.5")]
        for i, (t, tt) in enumerate(tiles):
            tile = fit(t, cw, CONTENT_H)
            panel_title(tile, tt, 16)
            f[:CONTENT_H, i * (cw + 8):i * (cw + 8) + cw] = tile
        film.hold(caption(f, f"Mask assembly for one instance ('{r.names[int(r.classes[k])]}')",
                          "mask = sigmoid( sum_i c_i * P_i ), cropped to its box, upsampled x4, "
                          "thresholded at 0.5", 7), 6)

    # 8 final
    fin = draw_detections(img, r.boxes, r.scores, r.classes, r.names, masks=r.masks, label_scale=0.6)
    tm = r.timings
    film.hold(caption(full(fin), "Final: instance segmentation",
                      f"{len(r.scores)} instances. CPU time: pre {tm['preprocess_ms']:.0f} ms, "
                      f"network {tm['inference_ms']:.0f} ms, post {tm['postprocess_ms']:.0f} ms", 8), 4)

    # other scenes
    for p in extra_imgs:
        im = cv2.imread(p)
        rr = pipe(im)
        fin = draw_detections(im, rr.boxes, rr.scores, rr.classes, rr.names, masks=rr.masks, label_scale=0.6)
        film.hold(caption(side_by_side(im, fin, "input", f"{len(rr.scores)} instances"),
                          "Same pipeline, other scenes", os.path.basename(p)), 2.4, fade=0.3)


# --------------------------------------------------------------------------- #
# Part 2 — video
# --------------------------------------------------------------------------- #
def stats_panel(lines, w, h):
    p = np.full((h, w, 3), (30, 30, 34), np.uint8)
    items = [("LIVE STATS", (20, 18), 20, ACCENT, True)]
    y = 60
    for k, v in lines:
        items.append((k, (20, y), 16, GREY_RGB, False))
        items.append((str(v), (20, y + 20), 28, WHITE_RGB, True))
        y += 70
    return ptext(p, items)


def compose_video_frame(out, stats, title, sub):
    f = np.full((H, W, 3), BG, np.uint8)
    vw = int(W * 0.70)
    f[:CONTENT_H, :vw] = fit(out, vw, CONTENT_H)
    f[:CONTENT_H, vw + 6:] = stats_panel(stats, W - vw - 6, CONTENT_H)
    return caption(f, title, sub)


def play(film, frames_iter, src_fps, speed=1.0):
    """Write frames so playback matches the source's real-time speed."""
    acc = 0.0
    step = FPS / (src_fps * speed)
    for fr in frames_iter:
        acc += step
        while acc >= 1:
            film.write(fr)
            acc -= 1


def part2(film, video, crowd, quick):
    cap = cv2.VideoCapture(video)
    sfps = cap.get(cv2.CAP_PROP_FPS) or 10
    vw_, vh_ = int(cap.get(3)), int(cap.get(4))
    film.hold(card("Part 2 - Live video",
                   ["Detection -> instance segmentation -> multi-object tracking",
                    "-> line-crossing counts -> occupancy heat-map.",
                    "Same code as live_demo.py (works with a webcam too)."], kicker="SEGTRACK"), 4)

    det = YOLO("weights/yolov8n.pt")
    seg = YOLO("weights/yolov8n-seg.pt")
    n_det = 25 if quick else 60
    n_seg = 60 if quick else 420

    # detection only
    def det_frames():
        for i in range(n_det):
            ok, fr = cap.read()
            if not ok:
                return
            t = time.perf_counter()
            r = det.predict(fr, conf=0.35, verbose=False)[0]
            ms = (time.perf_counter() - t) * 1e3
            b = r.boxes
            out = draw_detections(fr, b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy().astype(int), r.names)
            yield compose_video_frame(out, [("mode", "DETECTION"), ("objects", len(b)),
                                            ("model", "YOLOv8n"), ("CPU latency", f"{ms:.0f} ms")],
                                      "Mode 1 - Object detection",
                                      "Bounding box + class + confidence per object. Fast, but no shape information.")
    play(film, det_frames(), sfps)

    # segmentation + tracking + counting
    counter = LineCounter((0.05 * vw_, 0.55 * vh_), (0.95 * vw_, 0.55 * vh_))
    trails = Trails(40)
    heat = OccupancyHeatmap((vh_, vw_), decay=1.0)
    last_frame = [None]

    def seg_frames():
        for i in range(n_seg):
            ok, fr = cap.read()
            if not ok:
                return
            t = time.perf_counter()
            r = seg.track(fr, persist=True, tracker="bytetrack.yaml", conf=0.35, iou=0.5,
                          retina_masks=True, verbose=False)[0]
            ms = (time.perf_counter() - t) * 1e3
            b = r.boxes
            boxes = b.xyxy.numpy()
            masks = (r.masks.data.numpy() > 0.5) if r.masks is not None else np.zeros((0, vh_, vw_), bool)
            ids = b.id.numpy().astype(int) if b.id is not None else None
            person = b.cls.numpy().astype(int) == 0
            heat.update(masks=masks[person] if len(masks) else masks)
            out = draw_detections(fr, boxes, b.conf.numpy(), b.cls.numpy().astype(int), r.names,
                                  masks=masks, ids=ids, label_scale=0.45)
            if ids is not None:
                for tid, box in zip(ids, boxes):
                    p = anchor_point(box)
                    trails.update(tid, p)
                    counter.update(tid, p)
                trails.draw(out, set(ids.tolist()))
            counter.draw(out)
            last_frame[0] = fr
            yield compose_video_frame(
                out, [("mode", "SEG + TRACK"), ("instances now", len(b)),
                      ("unique track IDs", len(trails.pts)),
                      ("crossed line  IN / OUT", f"{counter.n_in} / {counter.n_out}"),
                      ("CPU latency", f"{ms:.0f} ms"), ("frame", i + 1)],
                "Mode 3 - Segmentation + ByteTrack + line counter",
                "Pixel masks per instance, persistent IDs (#n) with motion trails; "
                "feet crossing the white line are counted.")
    play(film, seg_frames(), sfps)

    if last_frame[0] is not None:
        hm = heat.render(last_frame[0], alpha=0.7)
        film.hold(caption(full(hm, f"accumulated over {n_seg} frames"), "Occupancy heat-map from masks",
                          "Sum of person-mask pixels over time: shows where people actually walked "
                          "(mask pixels, not whole boxes)."), 4)

    # crowd clip
    if crowd and os.path.exists(crowd):
        c2 = cv2.VideoCapture(crowd)
        cf = c2.get(cv2.CAP_PROP_FPS) or 30
        seg2 = YOLO("weights/yolov8n-seg.pt")

        def crowd_frames():
            while True:
                ok, fr = c2.read()
                if not ok:
                    return
                r = seg2.track(fr, persist=True, tracker="bytetrack.yaml", conf=0.3, retina_masks=True,
                               verbose=False)[0]
                b = r.boxes
                masks = (r.masks.data.numpy() > 0.5) if r.masks is not None else None
                ids = b.id.numpy().astype(int) if b.id is not None else None
                out = draw_detections(fr, b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy().astype(int), r.names,
                                      masks=masks, ids=ids, draw_boxes=False)
                yield caption(full(out, f"{len(b)} people segmented and tracked (0.5x speed)"),
                              "Crowded scene", "Dense, small, overlapping objects - the hard case for "
                                               "detection and NMS.")
        play(film, crowd_frames(), cf, speed=0.5)


# --------------------------------------------------------------------------- #
# Part 3 — results
# --------------------------------------------------------------------------- #
def part3(film, author):
    lines = []
    if os.path.exists("outputs/verify.json"):
        v = json.load(open("outputs/verify.json"))
        lines.append(f"Hand-written pipeline vs Ultralytics ({v['images']} COCO images): "
                     f"{v['matched']}/{v['library_dets']} detections matched")
        lines.append(f"   mean box IoU {v['mean_box_iou']:.4f}   mean mask IoU {v['mean_mask_iou']:.4f}")
    if os.path.exists("outputs/metrics.json"):
        m = json.load(open("outputs/metrics.json"))
        if "yolov8n_box_map50_95" in m:
            lines.append(f"COCO128 box mAP50-95:  YOLOv8n {m['yolov8n_box_map50_95']:.3f}   "
                         f"YOLOv8n-seg {m['yolov8n_seg_box_map50_95']:.3f}")
            lines.append(f"COCO128 mask mAP50-95: YOLOv8n-seg {m['yolov8n_seg_mask_map50_95']:.3f}   "
                         f"(mask mAP50 {m['yolov8n_seg_mask_map50']:.3f})")
        fps = m.get("video_fps", {})
        if fps:
            lines.append("CPU FPS (2 threads): " + "   ".join(f"{k} {v:.1f}" for k, v in fps.items()))
    lines.append("COCO128 images are from the training set: a sanity check, not a held-out score.")
    film.hold(card("Part 3 - Measured results", lines, kicker="SEGTRACK"), 7)
    film.hold(card("Thank you", [author, "Code: src/pipeline.py, live_demo.py, make_demo_video.py"],
                   kicker="SEGTRACK"), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="assets/bus.jpg")
    ap.add_argument("--extra", nargs="*", default=None)
    ap.add_argument("--video", default="assets/vtest.avi")
    ap.add_argument("--crowd", default="assets/crowd.mp4")
    ap.add_argument("--out", default="outputs/segtrack_demo.mp4")
    ap.add_argument("--author", default="Vansh Dixit  |  B.E. Robotics & AI, Thapar Institute")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    extra = a.extra
    if extra is None:
        pick = ["000000000143", "000000000308", "000000000089", "000000000073"]
        extra = [f"assets/coco_{f}.jpg" for f in pick if os.path.exists(f"assets/coco_{f}.jpg")]
        if a.quick:
            extra = extra[:1]

    tmp = a.out.replace(".mp4", "_raw.mp4")
    film = Film(tmp)
    film.hold(card("SegTrack", ["Real-time object detection, instance segmentation & tracking",
                                "YOLOv8n / YOLOv8n-seg  +  ByteTrack  +  OpenCV", "", a.author],
                   kicker="COMPUTER VISION PROJECT"), 4, fade=0.6)
    pipe = YOLOPipeline("weights/yolov8n-seg.pt")
    part1(film, pipe, a.image, extra)
    part2(film, a.video, a.crowd, a.quick)
    part3(film, a.author)
    film.fade_to(np.zeros((H, W, 3), np.uint8), 0.8)
    film.close()

    if shutil.which("ffmpeg"):  # re-encode to H.264 so it plays everywhere (PowerPoint, browsers, phones)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-preset",
                        "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
                       check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, a.out)
    print(f"wrote {a.out}  ({film.n / FPS:.1f} s)")


if __name__ == "__main__":
    main()
