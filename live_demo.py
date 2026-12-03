
import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

from src.analytics import LineCounter, OccupancyHeatmap, Trails, anchor_point
from src.pipeline import YOLOPipeline
from src.viz import draw_detections, hud, pipeline_panel

MODES = {1: "DETECT", 2: "SEGMENT", 3: "TRACK+COUNT", 4: "PIPELINE"}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam index, video path or stream URL")
    ap.add_argument("--mode", default="track", choices=["detect", "segment", "track", "pipeline"])
    ap.add_argument("--det-weights", default="weights/yolov8n.pt")
    ap.add_argument("--seg-weights", default="weights/yolov8n-seg.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", type=int, nargs="*", default=None,
                    help="COCO class ids to keep, e.g. 0 for person only (default: all)")
    ap.add_argument("--line", type=float, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"),
                    help="counting line as fractions of width/height (default: horizontal at 55%)")
    ap.add_argument("--save", default=None, help="write annotated video to this path")
    ap.add_argument("--no-show", action="store_true", help="run headless (no window)")
    ap.add_argument("--max-frames", type=int, default=0)
    return ap.parse_args()


def main():
    a = parse()
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {a.source}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25

    det = YOLO(a.det_weights)
    seg = YOLO(a.seg_weights)
    pipe = None  # built lazily for pipeline mode

    mode = {"detect": 1, "segment": 2, "track": 3, "pipeline": 4}[a.mode]
    lf = a.line or [0.05, 0.55, 0.95, 0.55]
    counter = LineCounter((lf[0] * W, lf[1] * H), (lf[2] * W, lf[3] * H))
    trails = Trails(40)
    heat = OccupancyHeatmap((H, W))
    show_heat, show_boxes, paused = False, True, False
    conf = a.conf

    writer = None
    if a.save:
        os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
        out_size = (1280, 720) if mode == 4 else (W, H)
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, out_size)

    fps_ema, n = None, 0
    frame = None
    while True:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
        t0 = time.perf_counter()
        info = []

        if mode == 1:
            r = det.predict(frame, conf=conf, iou=a.iou, imgsz=a.imgsz, classes=a.classes, verbose=False)[0]
            b = r.boxes
            out = draw_detections(frame, b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy().astype(int), r.names,
                                  draw_boxes=True)
            info.append(f"objects: {len(b)}")

        elif mode in (2, 3):
            track = mode == 3
            if track:
                r = seg.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, iou=a.iou,
                              imgsz=a.imgsz, classes=a.classes, retina_masks=True, verbose=False)[0]
            else:
                r = seg.predict(frame, conf=conf, iou=a.iou, imgsz=a.imgsz, classes=a.classes,
                                retina_masks=True, verbose=False)[0]
            b = r.boxes
            boxes = b.xyxy.numpy()
            masks = (r.masks.data.numpy() > 0.5) if r.masks is not None else np.zeros((0, H, W), bool)
            ids = b.id.numpy().astype(int) if (track and b.id is not None) else None
            heat.update(masks=masks)
            base = heat.render(frame) if show_heat else frame
            out = draw_detections(base, boxes, b.conf.numpy(), b.cls.numpy().astype(int), r.names,
                                  masks=masks, ids=ids, draw_boxes=show_boxes)
            info.append(f"instances: {len(b)}")
            if track:
                if ids is not None:
                    for tid, box in zip(ids, boxes):
                        p = anchor_point(box)
                        trails.update(tid, p)
                        counter.update(tid, p)
                    trails.draw(out, set(ids.tolist()))
                counter.draw(out)
                info.append(f"unique IDs: {len(trails.pts)}")

        else:  # pipeline view
            if pipe is None:
                pipe = YOLOPipeline(a.seg_weights, imgsz=a.imgsz, conf=conf, iou=a.iou)
            pipe.conf = conf
            res = pipe(frame)
            out = pipeline_panel(res)
            tm = res.timings
            info.append(f"pre {tm['preprocess_ms']:.0f} | net {tm['inference_ms']:.0f} | "
                        f"post {tm['postprocess_ms']:.0f} ms")

        dt = time.perf_counter() - t0
        fps_ema = 1 / dt if fps_ema is None else 0.9 * fps_ema + 0.1 / dt
        hud(out, [f"MODE: {MODES[mode]}", f"FPS: {fps_ema:4.1f}", f"conf: {conf:.2f}"] + info,
            y=40 if mode == 4 else 10)

        if writer is not None:
            # frame size is fixed when the writer opens; resize if the mode changed it
            writer.write(out if (out.shape[1], out.shape[0]) == out_size else cv2.resize(out, out_size))

        if not a.no_show:
            cv2.imshow("SegTrack live demo", out)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
                mode = k - ord("0")
            elif k == ord("h"):
                show_heat = not show_heat
            elif k == ord("b"):
                show_boxes = not show_boxes
            elif k in (ord("+"), ord("=")):
                conf = min(0.95, conf + 0.05)
            elif k == ord("-"):
                conf = max(0.05, conf - 0.05)
            elif k == ord(" "):
                paused = not paused
            elif k == ord("c"):
                os.makedirs("outputs", exist_ok=True)
                p = f"outputs/screenshot_{int(time.time())}.jpg"
                cv2.imwrite(p, out)
                print("saved", p)
        if a.max_frames and n >= a.max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
        print("saved video to", a.save)
    cv2.destroyAllWindows()
    print(f"frames: {n}  counts IN={counter.n_in} OUT={counter.n_out}")


if __name__ == "__main__":
    main()
