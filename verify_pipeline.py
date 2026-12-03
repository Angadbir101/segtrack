
import argparse
import glob
import json
import os

import cv2
import numpy as np

from src.pipeline import YOLOPipeline, box_iou, mask_iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolov8n-seg.pt")
    ap.add_argument("--images", nargs="*", default=["assets/bus.jpg"])
    ap.add_argument("--folder", default=None)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    a = ap.parse_args()

    paths = a.images
    if a.folder:
        paths = sorted(glob.glob(os.path.join(a.folder, "*.jpg")))[: a.limit]

    pipe = YOLOPipeline(a.weights, conf=a.conf, iou=a.iou)
    n_lib = n_ours = n_matched = 0
    box_ious, m_ious = [], []
    for p in paths:
        img = cv2.imread(p)
        ours = pipe(img)
        lib = pipe.model.predict(img, conf=a.conf, iou=a.iou, verbose=False, retina_masks=True)[0]
        lb = lib.boxes.xyxy.cpu().numpy()
        lc = lib.boxes.cls.cpu().numpy().astype(int)
        lm = lib.masks.data.cpu().numpy() > 0.5 if lib.masks is not None else None
        n_lib += len(lb)
        n_ours += len(ours.boxes)
        if len(lb) == 0 or len(ours.boxes) == 0:
            continue
        ious = box_iou(lb, ours.boxes)
        ious[lc[:, None] != ours.classes[None, :]] = 0
        for i in range(len(lb)):
            j = ious[i].argmax()
            if ious[i, j] > 0.5:
                n_matched += 1
                box_ious.append(ious[i, j])
                if lm is not None and ours.masks is not None:
                    m_ious.append(mask_iou(lm[i], ours.masks[j]))

    print(f"images: {len(paths)}")
    print(f"detections  library={n_lib}  ours={n_ours}  matched={n_matched} "
          f"({100 * n_matched / max(n_lib, 1):.1f}% of library detections)")
    if box_ious:
        print(f"mean box IoU  (matched): {np.mean(box_ious):.4f}")
    if m_ious:
        print(f"mean mask IoU (matched): {np.mean(m_ious):.4f}")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/verify.json", "w") as f:
        json.dump({"images": len(paths), "library_dets": n_lib, "our_dets": n_ours,
                   "matched": n_matched,
                   "mean_box_iou": float(np.mean(box_ious)) if box_ious else None,
                   "mean_mask_iou": float(np.mean(m_ious)) if m_ious else None}, f, indent=2)


if __name__ == "__main__":
    main()
