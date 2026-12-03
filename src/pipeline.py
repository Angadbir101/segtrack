"""
pipeline.py — YOLOv8 detection / instance-segmentation pipeline written out step by step.

Ultralytics' `model.predict()` hides pre- and post-processing. Here every
computer-vision stage is implemented explicitly with NumPy/OpenCV, and only the
neural-network forward pass is borrowed from the pretrained YOLOv8 weights:

    1. Letterbox resize      (aspect-preserving resize + grey padding to 640x640)
    2. Normalise + HWC->CHW  (BGR->RGB, /255, float32 tensor)
    3. Forward pass          (backbone -> neck (PAN-FPN) -> decoupled head)
    4. Decode 8400 anchors   (3 scales: 80x80 @ stride 8, 40x40 @ 16, 20x20 @ 32)
    5. Confidence filter     (max class score > conf threshold)
    6. Class-aware NMS       (greedy IoU suppression, written from scratch)
    7. Mask assembly         (mask coeffs (n x 32) @ prototypes (32 x H/4 x W/4)
                              -> sigmoid -> crop to box -> upsample -> threshold)
    8. Undo letterbox        (map boxes & masks back to original image pixels)

Every intermediate result is returned in a `PipelineOutput` so the stages can be
visualised (see viz.py and make_demo_video.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

STRIDES = (8, 16, 32)


# --------------------------------------------------------------------------- #
# 1-2. Pre-processing
# --------------------------------------------------------------------------- #
@dataclass
class LetterboxInfo:
    ratio: float                  # scale factor applied to the original image
    pad: Tuple[int, int]          # (left, top) padding in pixels
    shape: Tuple[int, int]        # (H, W) of the network input
    orig_shape: Tuple[int, int]   # (h, w) of the original image


def letterbox(img: np.ndarray, size: int = 640, color=(114, 114, 114), auto: bool = True):
    """Resize keeping aspect ratio (longest side -> size), then pad.

    auto=False pads to a full size x size square. auto=True ("minimal
    rectangle", what Ultralytics uses at inference) pads only up to the next
    multiple of the largest stride (32), e.g. 1080x810 -> 640x480: fewer
    wasted pixels, so fewer anchors and faster inference.

    Plain resizing to 640x640 would distort object shapes (a standing person
    would become fat), and CNN filters learnt on undistorted COCO images would
    respond worse. Letterboxing preserves geometry; the padded pixels carry
    no information and are removed again after inference.
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = size - nw, size - nh
    if auto:
        dw, dh = dw % STRIDES[-1], dh % STRIDES[-1]
    left, top = dw // 2, dh // 2
    out = cv2.copyMakeBorder(resized, top, dh - top, left, dw - left,
                             cv2.BORDER_CONSTANT, value=color)
    return out, LetterboxInfo(r, (left, top), out.shape[:2], (h, w))


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 HxWx3 -> RGB float32 1x3xHxW in [0, 1]."""
    rgb = img_bgr[:, :, ::-1].transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255.0).unsqueeze(0)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def xywh2xyxy(b: np.ndarray) -> np.ndarray:
    out = np.empty_like(b)
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N,4) and b (M,4) in xyxy format -> (N,M).

    IoU = |A ∩ B| / |A ∪ B| = inter / (area_a + area_b - inter)
    """
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


# --------------------------------------------------------------------------- #
# 6. Non-Maximum Suppression (from scratch)
# --------------------------------------------------------------------------- #
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy NMS: keep the highest-scoring box, drop every remaining box whose
    IoU with it exceeds iou_thr, repeat on what is left. O(N^2) worst case."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def batched_nms(boxes, scores, classes, iou_thr):
    """Class-aware NMS via the coordinate-offset trick: shifting every class
    into its own far-away region of the plane means boxes of different classes
    can never overlap, so one NMS call handles all classes at once."""
    offset = classes[:, None].astype(np.float32) * 7680.0
    return nms(boxes + offset, scores, iou_thr)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class PipelineOutput:
    image: np.ndarray                     # original BGR image
    letterboxed: np.ndarray               # 640x640 network input (BGR)
    info: LetterboxInfo
    scale_conf: List[np.ndarray]          # per-scale max-class-confidence maps (80², 40², 20²)
    cand_boxes: np.ndarray                # pre-NMS candidates, original-image xyxy
    cand_scores: np.ndarray
    cand_classes: np.ndarray
    boxes: np.ndarray                     # final detections, original-image xyxy
    scores: np.ndarray
    classes: np.ndarray
    names: dict
    coeffs: Optional[np.ndarray] = None   # (n, 32) mask coefficients
    protos: Optional[np.ndarray] = None   # (32, H/4, W/4) prototype masks
    proto_masks: Optional[np.ndarray] = None  # (n, H/4, W/4) soft masks after crop
    masks: Optional[np.ndarray] = None    # (n, H, W) bool, original resolution
    timings: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #
class YOLOPipeline:
    def __init__(self, weights: str = "weights/yolov8n-seg.pt", imgsz: int = 640,
                 conf: float = 0.25, iou: float = 0.45, max_det: int = 100,
                 auto: bool = True):
        self.model = YOLO(weights)
        self.net = self.model.model.eval()
        self.names = self.net.names
        self.nc = len(self.names)
        self.is_seg = self.model.task == "segment"
        self.imgsz, self.conf, self.iou, self.max_det, self.auto = imgsz, conf, iou, max_det, auto

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> PipelineOutput:
        import time
        t = {}
        t0 = time.perf_counter()

        # 1-2 pre-process
        lb, info = letterbox(img, self.imgsz, auto=self.auto)
        x = to_tensor(lb)
        t["preprocess_ms"] = (time.perf_counter() - t0) * 1e3

        # 3 forward pass
        t1 = time.perf_counter()
        out = self.net(x)
        t["inference_ms"] = (time.perf_counter() - t1) * 1e3

        # 4 decode — head output is (1, 4 + nc [+ 32], 8400); boxes are already
        # converted from DFL distributions to xywh pixels by the Detect head.
        t2 = time.perf_counter()
        if self.is_seg:
            pred, protos = out[0][0][0].T.numpy(), out[0][1][0].numpy()
        else:
            pred, protos = out[0][0].T.numpy(), None
        xywh = pred[:, :4]
        cls_scores = pred[:, 4:4 + self.nc]
        coeffs_all = pred[:, 4 + self.nc:]
        conf = cls_scores.max(1)
        cls = cls_scores.argmax(1)

        # per-scale confidence maps: anchors are ordered P3 (stride 8), P4 (16),
        # P5 (32); for a 640x640 input that is 80x80 + 40x40 + 20x20 = 8400
        H, W = info.shape
        scale_conf, s = [], 0
        for st in STRIDES:
            gh, gw = H // st, W // st
            scale_conf.append(conf[s:s + gh * gw].reshape(gh, gw))
            s += gh * gw

        # 5 confidence filter
        m = conf > self.conf
        boxes_lb = xywh2xyxy(xywh[m])
        sc, cl, co = conf[m], cls[m], coeffs_all[m]

        # 6 NMS
        keep = batched_nms(boxes_lb, sc, cl, self.iou)[: self.max_det]
        fb_lb, fs, fc = boxes_lb[keep], sc[keep], cl[keep]

        res = PipelineOutput(
            image=img, letterboxed=lb, info=info, scale_conf=scale_conf,
            cand_boxes=self._unletterbox_boxes(boxes_lb, info),
            cand_scores=sc, cand_classes=cl,
            boxes=self._unletterbox_boxes(fb_lb, info), scores=fs, classes=fc,
            names=self.names,
        )

        # 7 masks
        if self.is_seg:
            res.protos = protos
            res.coeffs = co[keep]
            res.proto_masks, res.masks = self._assemble_masks(res.coeffs, protos, fb_lb, info)
        t["postprocess_ms"] = (time.perf_counter() - t2) * 1e3
        res.timings = t
        return res

    # ---- 8. undo letterbox ------------------------------------------------- #
    @staticmethod
    def _unletterbox_boxes(b: np.ndarray, info: LetterboxInfo) -> np.ndarray:
        b = b.copy()
        b[:, [0, 2]] = (b[:, [0, 2]] - info.pad[0]) / info.ratio
        b[:, [1, 3]] = (b[:, [1, 3]] - info.pad[1]) / info.ratio
        h, w = info.orig_shape
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        return b

    def _assemble_masks(self, coeffs, protos, boxes_lb, info):
        """YOLACT-style mask assembly.

        The network predicts 32 image-wide 'prototype' masks once per image
        (1/4 of the input resolution, 160x160 for 640x640) and, for every detection, 32 linear
        coefficients. An instance mask is the sigmoid of their linear
        combination, cropped to the detection box so other objects' pixels
        are zeroed.
        """
        n = len(coeffs)
        h, w = info.orig_shape
        if n == 0:
            return np.zeros((0, 160, 160), np.float32), np.zeros((0, h, w), bool)
        c, ph, pw = protos.shape
        soft = sigmoid(coeffs @ protos.reshape(c, -1)).reshape(n, ph, pw)

        # crop each soft mask to its box at prototype resolution (kept for visualisation)
        H, W = info.shape
        bx = boxes_lb * (ph / H)
        ys = np.arange(ph)[None, :, None]
        xs = np.arange(pw)[None, None, :]
        inside = ((xs >= bx[:, 0, None, None]) & (xs < bx[:, 2, None, None]) &
                  (ys >= bx[:, 1, None, None]) & (ys < bx[:, 3, None, None]))
        soft_cropped = soft * inside

        # full-resolution masks: upsample the *uncropped* soft mask to the input
        # size, strip the padding, resize to the original image, then crop with
        # the original-resolution box. Cropping after upsampling gives sharper
        # edges than cropping on the coarse 1/4-resolution grid.
        left, top = info.pad
        nw, nh = int(round(w * info.ratio)), int(round(h * info.ratio))
        boxes = self._unletterbox_boxes(boxes_lb, info)
        yy = np.arange(h)[:, None]
        xx = np.arange(w)[None, :]
        masks = np.zeros((n, h, w), dtype=bool)
        for i in range(n):
            up = cv2.resize(soft[i], (W, H), interpolation=cv2.INTER_LINEAR)
            up = up[top:top + nh, left:left + nw]
            full = cv2.resize(up, (w, h), interpolation=cv2.INTER_LINEAR)
            x1, y1, x2, y2 = boxes[i]
            box_region = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
            masks[i] = (full > 0.5) & box_region
        return soft_cropped.astype(np.float32), masks
