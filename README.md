# SegTrack: Real-Time Object Detection, Instance Segmentation & Tracking

YOLOv8n / YOLOv8n-seg + ByteTrack + OpenCV. Works on images, video files and a live webcam, on a CPU.
The pre- and post-processing (letterbox, anchor decoding, NMS, mask assembly) is hand-written in
`src/pipeline.py` and verified against Ultralytics. Full technical write-up: **REPORT.md**.

## 1. Setup (Windows / macOS / Linux, Python 3.9+)

```bash
cd segtrack
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Weights are already in `weights/` (no internet needed on demo day).

## 2. Run

| What | Command |
|---|---|
| **Live webcam demo** (seg + tracking + counting) | `python live_demo.py` |
| Live demo on the sample CCTV video | `python live_demo.py --source assets/vtest.avi` |
| People only | `python live_demo.py --classes 0` |
| Start in pipeline view | `python live_demo.py --source assets/vtest.avi --mode pipeline` |
| Record the live demo to a file | `python live_demo.py --source 0 --save outputs/my_demo.mp4` |
| Images → results, stage views, masks, JSON | `python infer_images.py --source assets` |
| Render the documented explainer video | `python make_demo_video.py` |
| Check our pipeline vs. Ultralytics | `python verify_pipeline.py --folder path/to/coco128-seg/images/train2017 --limit 128` |
| Accuracy (mAP) + speed benchmark | `python evaluate.py --data path/to/coco128-seg` |

COCO128-seg (for `verify`/`evaluate`) downloads from
https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip (unzip next to this folder).

### Live demo keys
`1` detection · `2` segmentation · `3` seg + tracking + line counter · `4` pipeline view (2×2) ·
`h` occupancy heat-map · `b` boxes on/off · `+`/`-` confidence · `space` pause · `c` screenshot · `q` quit

Change the counting line with `--line X1 Y1 X2 Y2` (fractions of the frame), e.g. a vertical line:
`--line 0.5 0.05 0.5 0.95`.

## 3. Project structure

```
segtrack/
├── src/
│   ├── pipeline.py        # letterbox, decode, NMS (from scratch), mask assembly, un-letterbox
│   ├── viz.py             # mask/box drawing, heat-maps, prototype grid, pipeline panel
│   └── analytics.py       # line counter (cross product), trails, mask occupancy heat-map
├── live_demo.py           # real-time app (webcam / video / stream)
├── make_demo_video.py     # renders outputs/segtrack_demo.mp4 (explainer video)
├── infer_images.py        # batch image inference + JSON export
├── verify_pipeline.py     # hand-written pipeline vs Ultralytics (box & mask IoU)
├── evaluate.py            # COCO128 mAP + per-stage latency + FPS → outputs/metrics.json
├── weights/               # yolov8n.pt, yolov8n-seg.pt (COCO pretrained)
├── assets/                # bus.jpg, COCO sample images, vtest.avi (OpenCV sample), crowd.mp4
├── outputs/               # generated results, metrics.json, verify.json, demo video
├── REPORT.md              # technical explanation
└── requirements.txt
```

## 4. Measured results (2-thread CPU, see REPORT.md §9)
- Hand-written pipeline vs. Ultralytics on 128 images: 594/594 detections matched, box IoU 0.9996, mask IoU 0.989
- COCO128 box mAP50-95: YOLOv8n 0.447, YOLOv8n-seg 0.441; mask mAP50-95: 0.365 (training-set images, so a sanity check only)
- FPS: detect 14.7, segment 10.5, segment + track 10.5

## Credits
Model and tracker: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), ByteTrack (Zhang et al., ECCV 2022).
Sample video `vtest.avi`: OpenCV samples. `bus.jpg`, `crowd.mp4`: Ultralytics assets. Other images: COCO.
