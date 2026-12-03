
import argparse
import glob
import json
import os
import platform
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.pipeline import YOLOPipeline


def write_yaml(root):
    root = os.path.abspath(root)
    y = os.path.join("outputs", "coco128-seg.yaml")
    names = YOLO("weights/yolov8n.pt").names
    with open(y, "w") as f:
        f.write(f"path: {root}\ntrain: images/train2017\nval: images/train2017\nnames:\n")
        for k, v in names.items():
            f.write(f"  {k}: {v}\n")
    return y


def accuracy(data_yaml, imgsz):
    out = {}
    m = YOLO("weights/yolov8n.pt").val(data=data_yaml, imgsz=imgsz, batch=8, device="cpu",
                                       plots=False, verbose=False, project="outputs", name="val_det",
                                       exist_ok=True)
    out["yolov8n_box_map50"] = float(m.box.map50)
    out["yolov8n_box_map50_95"] = float(m.box.map)
    m = YOLO("weights/yolov8n-seg.pt").val(data=data_yaml, imgsz=imgsz, batch=8, device="cpu",
                                           plots=False, verbose=False, project="outputs", name="val_seg",
                                           exist_ok=True)
    out["yolov8n_seg_box_map50"] = float(m.box.map50)
    out["yolov8n_seg_box_map50_95"] = float(m.box.map)
    out["yolov8n_seg_mask_map50"] = float(m.seg.map50)
    out["yolov8n_seg_mask_map50_95"] = float(m.seg.map)
    return out


def stage_latency(img_dir, n=40):
    pipe = YOLOPipeline("weights/yolov8n-seg.pt")
    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))[:n]
    pipe(cv2.imread(paths[0]))  # warm-up
    acc = {"preprocess_ms": [], "inference_ms": [], "postprocess_ms": []}
    for p in paths:
        r = pipe(cv2.imread(p))
        for k in acc:
            acc[k].append(r.timings[k])
    return {k: float(np.median(v)) for k, v in acc.items()}


def video_fps(video, n=100, imgsz=640):
    res = {}
    for name, w, kind in [("detect", "weights/yolov8n.pt", "predict"),
                          ("segment", "weights/yolov8n-seg.pt", "predict"),
                          ("segment+track", "weights/yolov8n-seg.pt", "track")]:
        model = YOLO(w)
        cap = cv2.VideoCapture(video)
        times = []
        for i in range(n):
            ok, f = cap.read()
            if not ok:
                break
            t = time.perf_counter()
            if kind == "track":
                model.track(f, persist=True, tracker="bytetrack.yaml", imgsz=imgsz, verbose=False)
            else:
                model.predict(f, imgsz=imgsz, verbose=False)
            times.append(time.perf_counter() - t)
        times = times[5:]  # drop warm-up
        res[name] = float(1.0 / np.mean(times))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../coco128-seg")
    ap.add_argument("--video", default="assets/vtest.avi")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--skip-accuracy", action="store_true")
    a = ap.parse_args()
    os.makedirs("outputs", exist_ok=True)

    metrics = {"hardware": f"{platform.processor() or platform.machine()} CPU, "
                           f"{torch.get_num_threads()} threads, torch {torch.__version__}"}
    if not a.skip_accuracy:
        metrics.update(accuracy(write_yaml(a.data), a.imgsz))
    metrics["stage_latency_ms_median"] = stage_latency(os.path.join(a.data, "images", "train2017"))
    metrics["video_fps"] = video_fps(a.video, imgsz=a.imgsz)

    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
