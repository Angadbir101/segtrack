# SegTrack — Real-Time Object Detection, Instance Segmentation & Tracking

**Course project (Project 2): an application using detection / segmentation concepts**
Vansh Dixit · B.E. Robotics & Artificial Intelligence · Thapar Institute of Engineering & Technology

---

## 1. Objective

Build an end-to-end computer-vision application that takes any image, video file or live webcam
feed and produces, in real time on a CPU:

1. **Object detection:** a bounding box, class label and confidence for every object (80 COCO classes).
2. **Instance segmentation:** a pixel-accurate mask for every object, so two touching people get two separate masks.
3. **Multi-object tracking:** a persistent ID per object across frames.
4. **Scene analytics:** line-crossing counts (IN/OUT), motion trails and an occupancy heat-map built from masks.

The project doesn't treat the network as a black box. Every pre- and post-processing step around the
CNN (letterboxing, anchor decoding, non-maximum suppression, mask assembly, coordinate
back-projection) is written by hand in `src/pipeline.py`. It was then **verified against the
reference library**: on 128 COCO images it reproduces all 594 of Ultralytics' detections, with a
mean box IoU of 0.9996 and a mean mask IoU of 0.989.

---

## 2. Background: the four levels of "understanding an image"

| Task | Output | Question answered |
|---|---|---|
| Classification | one label per image | *What* is in the image? |
| Object detection | box + label + score per object | *What* and *where* (roughly)? |
| Semantic segmentation | a class for every pixel | Which pixels are "person"? (all people merged) |
| **Instance segmentation** | a mask + label per object | Which pixels belong to **person #1** vs **person #2**? |

Instance segmentation = detection + a per-object mask. That is why YOLOv8-seg is a detector
with an extra mask branch, and why this project can switch between the two modes.

---

## 3. System architecture

```
 camera / video / image
          │
          ▼
 ┌─────────────────────┐   1. letterbox (aspect-preserving resize + pad to /32)
 │   PRE-PROCESSING    │   2. BGR→RGB, /255, HWC→CHW, float32 tensor
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐   CSPDarknet backbone (C2f blocks, SPPF)
 │  YOLOv8n-seg CNN    │   PAN-FPN neck → 3 scales (stride 8 / 16 / 32)
 │  (pretrained, COCO) │   decoupled anchor-free head  +  ProtoNet (32 prototypes)
 └─────────┬───────────┘
           ▼  (1, 4+80+32, N_anchors)  and  (1, 32, H/4, W/4)
 ┌─────────────────────┐   4. decode boxes (DFL → xywh)
 │  POST-PROCESSING    │   5. confidence filter
 │  (hand-written)     │   6. class-aware greedy NMS
 │                     │   7. masks = σ(coeffs · prototypes) → crop → upsample → >0.5
 │                     │   8. undo letterbox → original pixel coordinates
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐   ByteTrack: Kalman prediction + 2-stage IoU matching (Hungarian)
 │      TRACKING       │
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐   line counter (cross-product sign test), trails,
 │     ANALYTICS       │   mask-based occupancy heat-map, HUD / video output
 └─────────────────────┘
```

---

## 4. The model: YOLOv8n-seg

YOLO ("You Only Look Once") is a **single-stage** detector. One forward pass predicts every box at
once. Two-stage detectors like Mask R-CNN instead propose regions first and then classify each one,
which makes them slower. The *n* (nano) variant was chosen because it runs in real time on a laptop CPU.

| Model | Params | GFLOPs @640 | COCO val box mAP50-95 | mask mAP50-95 |
|---|---|---|---|---|
| YOLOv8n (detect) | 3.2 M | 8.7 | 37.3 | — |
| YOLOv8n-seg | 3.4 M | 12.6 | 36.7 | 30.5 |

*(Published Ultralytics figures on COCO val2017. Our own measurements are in §9.)*

### 4.1 Backbone: feature extraction
- **Conv-BN-SiLU** blocks downsample the image by 2× each time. The resulting feature maps have
  strides 2, 4, 8, 16 and 32.
- **C2f blocks** (Cross-Stage-Partial with two convolutions and extra skip connections) split the
  channels. Only one half goes through a stack of bottlenecks, and then the halves are concatenated.
  This gives rich gradient flow at low cost.
- **SPPF** (Spatial Pyramid Pooling, Fast) applies three successive 5×5 max-pools and concatenates
  the results. This enlarges the receptive field so that large objects are "seen" whole.

### 4.2 Neck: PAN-FPN (multi-scale feature fusion)
Deep features carry strong semantics ("this is a person") but poor localisation. Shallow features
are the reverse. The **Feature Pyramid Network** passes deep semantics *down* to the high-resolution
maps, and the **Path Aggregation Network** passes precise localisation back *up*. The output is
three feature maps:

| Level | Stride | Grid at 640×640 | Best for |
|---|---|---|---|
| P3 | 8 | 80×80 = 6400 cells | small objects |
| P4 | 16 | 40×40 = 1600 cells | medium objects |
| P5 | 32 | 20×20 = 400 cells | large objects |

Together that is **8400 prediction points** per 640×640 image. The demo video shows the confidence
map of each level: the bus fires strongly on P5, and distant people on P3.

### 4.3 Head: decoupled and anchor-free
- **Anchor-free.** Each grid cell predicts the distances (left, top, right, bottom) from its centre
  to the box edges. No hand-tuned anchor boxes are needed.
- **Decoupled.** Classification and box regression use separate convolution branches, because the
  two tasks want different features.
- **Distribution Focal Loss (DFL) box encoding.** Each of the 4 distances is predicted as a discrete
  probability distribution over 16 bins (4 × 16 = 64 channels). The distance is the
  **expectation** `d = Σ_k k · softmax(p)_k`, multiplied by the stride. This represents boundary
  uncertainty, such as an occluded edge, better than a single regressed number.
- **Class scores** are 80 independent sigmoids (not a softmax), so a box can have low confidence for
  every class. That is exactly what the confidence filter uses.

### 4.4 Segmentation branch: YOLACT-style prototypes
Predicting a full mask per detection would be expensive. Instead, as in YOLACT, the network predicts:
- **32 prototype masks** `P ∈ ℝ^{32 × H/4 × W/4}`, computed once per image from the P3 feature map.
  These are generic "basis" patterns: foreground blobs, edges, left/right halves and so on.
- **32 mask coefficients** `c ∈ ℝ^{32}` per detection, as an extra output of the head.

An instance mask is a linear combination of the prototypes:

```
M = σ( Σ_{i=1..32} c_i · P_i )     → crop to the detection box → upsample ×4 → threshold 0.5
```

The crop is what turns a soft "foreground-ish" map into *this* instance's mask: pixels outside the
box are zeroed. The cost per object is a single 32-element dot product per pixel, so segmentation
adds only ~3 ms of post-processing in our measurements (§9).

### 4.5 How it was trained (for context; we use pretrained COCO weights)
- **Task-Aligned Assigner (TAL):** decides which grid cells are "positive" for each ground-truth box,
  using a metric `t = s^α · IoU^β` that rewards cells that classify *and* localise well.
- **Losses:** BCE for classes; CIoU + DFL for boxes; per-pixel BCE for masks (computed inside the box).
- **Augmentation:** mosaic (4 images stitched together), random affine, HSV jitter, horizontal flip.

---

## 5. The hand-written inference pipeline (`src/pipeline.py`)

### Step 1: Letterbox resize
The CNN expects an input whose sides are multiples of 32, because of the five stride-2 stages.
Squashing a 1080×810 photo into 640×640 would distort shapes, so we:

1. scale by `r = min(640/h, 640/w)` (for bus.jpg, `r = 0.593` → 480×640);
2. pad with grey (114,114,114) **only up to the next multiple of 32**. This is the "minimal
   rectangle" mode. A square 640×640 pad is also implemented (`auto=False`). The minimal rectangle
   means fewer anchors (6300 instead of 8400 for bus.jpg) and faster inference.

The pad offsets `(left, top)` and `r` are stored so that predictions can be mapped back later.

### Step 2: Normalisation
OpenCV gives BGR uint8 in H×W×C order. PyTorch expects RGB float in C×H×W order, scaled to [0, 1].
Getting this wrong is a classic silent bug: colours swap and accuracy drops without any error message.

### Step 3: Forward pass
This is the only step that uses the library: `net(x)` returns
- `pred` of shape `(1, 4 + 80 + 32, N)`: box (xywh, already DFL-decoded), 80 class probabilities and
  32 mask coefficients for each of the N anchor points;
- `protos` of shape `(1, 32, H/4, W/4)`.

### Step 4: Decode and confidence filter
`conf = max_c(class_score)` and `class = argmax_c(class_score)`. Anchors with `conf ≤ 0.25` are
discarded. For bus.jpg, **45 of 6300** anchors survive, and each real object is still predicted
by several neighbouring cells.

### Step 5: Non-Maximum Suppression (from scratch)

**IoU** (Intersection over Union) measures how much two boxes overlap:

```
IoU(A, B) = |A ∩ B| / |A ∪ B| = inter / (area_A + area_B − inter)
```

**Greedy NMS:**
```
sort candidates by score (descending)
while candidates remain:
    keep the top one, K
    remove every remaining candidate with IoU(K, ·) > 0.45
```
The worst case is O(N²) IoU computations, but N is small after the confidence filter.

**Class-aware NMS by coordinate offset.** We add `class_id × 7680` to every coordinate. Boxes of
different classes then live in non-overlapping regions of the plane, so their IoU is 0 and one NMS
call handles all classes. Without this, a confident "person" box could wrongly suppress a "bicycle"
box under it.

The demo video animates this step box by box: **45 → 6 detections** on bus.jpg.

### Step 6: Mask assembly
`soft = sigmoid(coeffs @ protos.reshape(32, −1))` gives an (n, H/4, W/4) soft mask per instance.
For full-resolution output we upsample (bilinear), strip the letterbox padding, resize to the
original image, crop with the box *at full resolution*, and threshold at 0.5.

Cropping **after** upsampling instead of on the coarse 1/4 grid raised agreement with the library
from mask IoU 0.93 to 0.99 (see §9). The detail matters at object boundaries.

### Step 7: Undo the letterbox
`x_orig = (x_net − pad_left) / r` and `y_orig = (y_net − pad_top) / r`, clipped to the image.

---

## 6. Multi-object tracking: ByteTrack

Detection is per-frame and stateless. Tracking links detections over time so that "person #7" stays #7.

1. **Motion model: Kalman filter.** Each track has the state `[x, y, a, h, ẋ, ẏ, ȧ, ḣ]` (centre,
   aspect ratio, height and their velocities) under a constant-velocity model. Every frame it
   *predicts* where each track should be, then *corrects* with the matched detection.
2. **Association by IoU.** A cost matrix `1 − IoU(predicted track box, detection box)` is solved
   optimally with the **Hungarian algorithm** (the `lap` package).
3. **ByteTrack's key idea: use the low-score boxes too.**
   - First pass: match tracks with **high-confidence** detections.
   - Second pass: match the *remaining* tracks with **low-confidence** detections (0.1 < s < thresh).
     An occluded or blurred person often scores only ~0.2. Most trackers throw that box away and the
     ID breaks. ByteTrack uses it to keep the track alive.
4. **Track lifecycle.** Unmatched high-score detections start new tracks. Unmatched tracks are kept
   "lost" for a buffer of frames, so they can be re-found after a short occlusion, and are then removed.

---

## 7. Scene analytics (`src/analytics.py`)

**Line-crossing counter.** For a line P1→P2 and a point C, the sign of the 2-D cross product

```
s = (P2 − P1) × (C − P1) = (x2−x1)(cy−y1) − (y2−y1)(cx−x1)
```

says which side of the line C is on. We track the **bottom-centre of the box** (where the feet meet
the ground) for each track ID. When its sign flips between frames, and the crossing projects onto
the segment, the object has crossed. The direction of the flip gives IN or OUT. Each ID is counted
once per direction, which makes the count robust to jitter.

**Trails.** The last 40 anchor points per ID are drawn as a fading polyline.

**Occupancy heat-map from masks.** Each frame, we add the union of the person masks to an
accumulator and render it with a JET colour-map. Because masks are used instead of boxes, only
pixels actually covered by people heat up. A box-based heat-map would also light up the background
inside every box. This is a direct, visible benefit of segmentation over detection.

---

## 8. Evaluation metrics

- **Precision** = TP / (TP + FP); **Recall** = TP / (TP + FN). A prediction is a true positive (TP)
  if its IoU with an unmatched ground-truth box of the same class is ≥ the threshold.
- **AP (Average Precision)**: the area under the precision–recall curve for one class, obtained by
  sweeping the confidence threshold (COCO uses 101-point interpolation).
- **mAP@0.5**: AP averaged over classes, with an IoU threshold of 0.5.
- **mAP@0.5:0.95**: also averaged over 10 IoU thresholds (0.50, 0.55 … 0.95). This rewards
  *precise* localisation and is the main COCO metric.
- **Mask mAP**: the same computation, but TP/FP is decided by **mask IoU** (pixel overlap) instead of box IoU.

---

## 9. Results (all measured with this repository's code)

Hardware: cloud x86-64 CPU (Intel Xeon @ 2.30 GHz), **2 threads**, no GPU. A normal laptop
CPU with more cores will be faster.

### 9.1 Correctness of the hand-written pipeline (`verify_pipeline.py`)
| Images | Library detections | Ours | Matched | Mean box IoU | Mean mask IoU |
|---|---|---|---|---|---|
| 128 (COCO128) | 594 | 594 | 594 (100 %) | 0.9996 | 0.9893 |

### 9.2 Accuracy on COCO128-seg (`evaluate.py`)
| Model | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|---|
| YOLOv8n | 0.606 | 0.447 | — | — |
| YOLOv8n-seg | 0.591 | 0.441 | 0.546 | 0.365 |

> **Honest caveat.** COCO128 is the first 128 images of COCO *train2017*, and these weights were
> trained on that set, so these numbers are a **sanity check of the evaluation setup, not a
> generalisation estimate**. The held-out reference is the official COCO val2017 figures in §4
> (37.3 / 36.7 box, 30.5 mask). Mask mAP is lower than box mAP because pixel-level overlap is a
> stricter test than box overlap.

### 9.3 Speed
| Stage (hand-written pipeline, median of 40 images) | Time |
|---|---|
| Pre-processing (letterbox + normalise) | 1.7 ms |
| CNN forward pass | 114.9 ms |
| Post-processing (decode + NMS + masks) | 3.8 ms |

| Mode (video, 768×576) | FPS on 2-thread CPU |
|---|---|
| Detection (YOLOv8n) | 14.7 |
| Segmentation (YOLOv8n-seg) | 10.5 |
| Segmentation + ByteTrack | 10.5 |

**Takeaways.** About 95 % of the time is the CNN, so pre/post-processing is not the bottleneck.
Segmentation costs ~40 % more than detection, mostly because the head and ProtoNet are larger.
Tracking is almost free (< 1 ms) because the Kalman filter and Hungarian matching operate on a few
dozen boxes, not pixels.

---

## 10. Observations and limitations

- **Small objects.** People in the `vtest.avi` CCTV clip are ~40–60 px tall. They are found mainly by
  the P3 head, and confidence drops for the most distant ones.
- **Occlusion.** Two people walking side by side are sometimes merged into one box. NMS can't fix this:
  if the two boxes overlap with IoU > 0.45, the lower-scoring one is suppressed. This is a known
  weakness of greedy NMS in crowds (Soft-NMS is a common remedy).
- **ID switches.** These happen after long occlusions or when two tracks cross closely, because
  ByteTrack uses no appearance features (DeepSORT and BoT-SORT add a re-ID network for this).
- **Mask resolution.** Prototypes are at 1/4 resolution, so fine structures (fingers, bicycle spokes)
  are smoothed.
- **Domain.** The 80 COCO classes only. A new class would need fine-tuning on labelled data (§11).

## 11. Possible extensions
1. Fine-tune on a custom dataset (e.g. Roboflow) with `yolo segment train data=... model=yolov8n-seg.pt`.
2. Export to ONNX or OpenVINO for 2–3× CPU speed-up; use TensorRT on GPU.
3. Zone-based analytics (polygon regions, dwell time), speed estimation via homography.
4. Compare with SAM (Segment Anything) for promptable, class-agnostic masks.

---

## 12. Likely viva questions (with short answers)

1. **Detection vs semantic vs instance segmentation?** A box per object vs a class per pixel vs a
   mask per object.
2. **Why letterbox instead of resize?** It preserves the aspect ratio, so object shapes match what
   the network was trained on. The padding is removed afterwards.
3. **Why does YOLO need NMS?** Neighbouring grid cells all predict the same object. NMS keeps the
   best box and removes duplicates with IoU > threshold.
4. **What happens if the NMS IoU threshold is too low or too high?** Too low suppresses genuinely
   adjacent objects (crowds). Too high leaves duplicate boxes.
5. **What is mAP50-95?** AP averaged over classes and over IoU thresholds from 0.5 to 0.95; it
   rewards tight boxes.
6. **How does YOLOv8 produce masks cheaply?** 32 shared prototypes per image plus 32 coefficients per
   object; mask = sigmoid of the linear combination, cropped to the box.
7. **Why three detection scales?** Small objects need fine grids (stride 8); large objects need a
   large receptive field (stride 32).
8. **What does anchor-free mean?** Each cell regresses distances to the box edges directly, instead
   of adjusting pre-defined anchor boxes.
9. **What does ByteTrack add over SORT?** A second association pass using low-confidence detections,
   which keeps occluded objects' IDs alive.
10. **Why the Hungarian algorithm?** It finds the globally optimal one-to-one track–detection
    matching for the IoU cost matrix. Greedy matching can make locally good but globally bad choices.
11. **Why count the bottom-centre point?** It approximates where the person touches the ground plane,
    so crossings are geometrically meaningful in a perspective camera view.
12. **Why is your COCO128 mAP higher than the official number?** COCO128 is part of the training
    set, so it is not held-out data.

---

## 13. References
1. Jocher, G., Chaurasia, A., Qiu, J. *Ultralytics YOLOv8*, 2023. https://github.com/ultralytics/ultralytics
2. Redmon, J. et al. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
3. Bolya, D. et al. *YOLACT: Real-time Instance Segmentation.* ICCV 2019.
4. Lin, T.-Y. et al. *Feature Pyramid Networks for Object Detection.* CVPR 2017.
5. Liu, S. et al. *Path Aggregation Network for Instance Segmentation.* CVPR 2018.
6. Li, X. et al. *Generalized Focal Loss (Distribution Focal Loss).* NeurIPS 2020.
7. Feng, C. et al. *TOOD: Task-aligned One-stage Object Detection.* ICCV 2021.
8. Zhang, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.
9. Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
