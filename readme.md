# Smart Vehicle Monitoring System

A computer vision system for traffic video analysis. The system detects and tracks vehicles, estimates their approximate speed, detects license plates using a custom-trained YOLO model, reads plate text using offline OCR, and exports a final annotated video plus a CSV report.

This project was built as a practical end-to-end vehicle monitoring pipeline, not just a single model demo.

---

## Features

- Vehicle detection using YOLO
- Vehicle tracking using ByteTrack
- Approximate vehicle speed estimation
- Custom YOLO license plate detection
- Offline number plate text recognition using EasyOCR
- Multi-frame voting for more stable plate predictions
- Annotated output video
- Final CSV report with vehicle ID, class, speed, plate text, tracking duration, and OCR votes

---

## Final Pipeline

```text
Input traffic video
        ↓
Vehicle detection using YOLO
        ↓
Vehicle tracking using ByteTrack
        ↓
Speed estimation from tracked motion
        ↓
License plate detection using our trained YOLO plate detector
        ↓
Plate crop preprocessing
        ↓
OCR using offline EasyOCR
        ↓
Multi-frame voting per vehicle ID
        ↓
Annotated video + CSV report
```

Important clarification:

```text
YOLO vehicle model:
    Detects cars, motorcycles, buses, and trucks.

Our trained YOLO plate model:
    Detects the license plate region.

EasyOCR:
    Reads text from the detected plate crop.
```

EasyOCR is not used for plate detection. Plate detection is handled by the YOLO model trained during this project.

---

## Project Structure

```text
smart-vehicle-monitoring/
│
├── data/
│   ├── input/
│   │   └── traffic.mp4
│   │
│   ├── license_plate_raw/
│   │   ├── images/
│   │   └── annotations/
│   │
│   ├── license_plate/
│   │   ├── train/
│   │   ├── valid/
│   │   └── data.yaml
│   │
│   ├── synthetic_plates/
│   │   ├── images/
│   │   └── labels.csv
│   │
│   └── pseudo_plates/
│       ├── images/
│       └── pseudo_labels.csv
│
├── models/
│   ├── license_plate_detector.pt
│   ├── attention_ocr_synthetic_best.pth
│   └── ...
│
├── outputs/
│   ├── final_vehicle_monitoring_output.mp4
│   ├── final_vehicle_monitoring_report.csv
│   └── final_debug/
│
├── src/
│   ├── vehicle_detection.py
│   ├── vehicle_tracking.py
│   ├── auto_speed_estimation.py
│   ├── speed_plate_detection.py
│   ├── final_vehicle_monitoring_system.py
│   │
│   └── ocr/
│       ├── easyocr_plate_reader.py
│       ├── test_easyocr_plate.py
│       ├── generate_synthetic_plates.py
│       ├── train_crnn_synthetic.py
│       └── fine_tune_attention_ocr_pseudo.py
│
└── README.md
```

---

## Installation

Create and activate a Python environment.

```bash
python -m venv vehicle-monitor
source vehicle-monitor/bin/activate
```

Install dependencies.

```bash
pip install ultralytics opencv-python easyocr torch torchvision pandas pillow tqdm
```

On Apple Silicon Macs, PyTorch can use the MPS backend for supported operations. YOLO inference can use `mps`, while EasyOCR may run on CPU depending on your environment.

---

## Data Preparation

### 1. Input Video

Place your traffic video here:

```text
data/input/traffic.mp4
```

### 2. License Plate Detection Dataset

The license plate detection dataset originally used Pascal VOC XML annotations. These were converted into YOLO format using:

```text
src/convert_voc_to_yolo.py
```

The converted dataset was saved as:

```text
data/license_plate/
```

The YOLO dataset structure was:

```text
data/license_plate/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── data.yaml
```

### 3. Training the YOLO Plate Detector

The license plate detector was trained using YOLO.

Example command:

```bash
yolo detect train model=yolov8n.pt data=data/license_plate/data.yaml epochs=50 imgsz=640 batch=8
```

After training, the best model was copied into the project:

```bash
mkdir -p models
cp /Users/parthwadhwa/runs/detect/train/weights/best.pt models/license_plate_detector.pt
```

This file is used in the final system:

```text
models/license_plate_detector.pt
```

---

## Running the Final System

Run the complete pipeline:

```bash
python src/final_vehicle_monitoring_system.py
```

Expected outputs:

```text
outputs/final_vehicle_monitoring_output.mp4
outputs/final_vehicle_monitoring_report.csv
```

The CSV contains:

```csv
vehicle_id,vehicle_class,final_plate,estimated_speed_kmph,frames_tracked,movement_pixels,ocr_reads,top_plate_votes
```

---

## Debug Outputs

The final system can save debug images to help diagnose plate detection and OCR issues.

```text
outputs/final_debug/frames/
outputs/final_debug/plate_crops/
```

Use these folders to check:

- whether vehicle boxes are being detected correctly
- whether blue license plate boxes appear
- whether the OCR crops are readable
- whether OCR is failing because the crop is too blurry, too small, or wrongly cropped

---

## Important Configuration Values

Inside:

```text
src/final_vehicle_monitoring_system.py
```

you can tune:

```python
VEHICLE_CONFIDENCE_THRESHOLD = 0.35
PLATE_CONFIDENCE_THRESHOLD = 0.10
PLATE_IMGSZ = 1280
OCR_EVERY_N_FRAMES = 5
MIN_OCR_CONFIDENCE = 0.25
MIN_REPORT_TRACK_FRAMES = 30
```

Useful changes:

- If plate boxes are missing, reduce `PLATE_CONFIDENCE_THRESHOLD`.
- If plate boxes are too small, increase `PLATE_IMGSZ`.
- If OCR is too slow, increase `OCR_EVERY_N_FRAMES`.
- If too many short-lived vehicle IDs appear, increase `MIN_REPORT_TRACK_FRAMES`.

---

## What Failed, What We Learned, and What We Changed

This project went through several failed attempts before reaching the final working pipeline. These failures were important because they shaped the final design.

### 1. Initial speed estimation using two virtual lines

At first, speed was estimated by checking when a vehicle crossed two fixed horizontal lines.

Problem:

- It worked only for a few vehicles.
- Many vehicles did not cross both lines clearly.
- It was sensitive to camera angle and road geometry.

Alternative used:

We switched to continuous tracking-based speed estimation. For every tracked vehicle, the system stores recent positions and estimates speed from pixel displacement over time.

Why this is better:

- It works for more vehicles.
- It does not depend on crossing exactly two lines.
- It integrates naturally with ByteTrack vehicle IDs.

Limitation:

Speed is still approximate because true real-world calibration is not available. A homography-based method would be more accurate, but it requires known road measurements or calibration points.

---

### 2. Homography-based speed estimation was considered but not used

A more accurate approach would be to map image pixels to real-world road coordinates using homography.

Problem:

- The traffic video was a random web/video source.
- We did not know real-world distances in the scene.
- Without calibration points, homography would be unreliable.

Alternative used:

We used an approximate scale based on average vehicle width.

Why this is acceptable for the project:

- It gives a reasonable demo-level speed estimate.
- It avoids fake precision.
- It keeps the pipeline practical without requiring manual road measurement.

---

### 3. Custom OCR using CRNN + CTC failed

We first tried to build a custom CRNN OCR model using:

```text
CNN feature extractor
BiLSTM
CTC loss
```

Problem:

- PyTorch's MPS backend did not support CTC loss directly.
- Moving CTC loss to CPU while keeping the model on MPS was unstable.
- The model failed even on small overfitting tests.
- Predictions collapsed into repeated patterns instead of learning plate text.

Alternative tried:

We replaced CTC with a fixed-position sequence classifier.

Problem:

- That also failed to overfit properly.
- It forced characters into fixed positions and did not handle alignment well.

Lesson:

OCR alignment is difficult. CTC is theoretically suitable, but the practical backend limitations and training instability made it unsuitable for our setup.

---

### 4. Synthetic OCR dataset had clipped labels

While debugging the OCR failure, we discovered that some synthetic plate images were corrupted.

Example:

```text
Label: UK67F6099
Image: UK67F609
```

The last character was clipped in the generated image.

Problem:

- The model was punished for not predicting characters that were not visible.
- This made training impossible.
- Even overfitting on 256 images failed.

Fix:

We rewrote the synthetic plate generator so that:

- the canvas was larger
- the font size was dynamically reduced
- text was guaranteed to fit inside the plate
- a debug grid was generated to visually verify image-label correctness

Result:

After fixing the synthetic data, the custom attention OCR model successfully overfit the small dataset.

---

### 5. Attention-based OCR worked well on clean synthetic plates

After fixing the synthetic data, we trained:

```text
CNN encoder
BiLSTM sequence encoder
attention decoder
CrossEntropyLoss
```

Result on synthetic validation data:

```text
valid_plate_acc = 0.9296
valid_char_acc  = 0.9922
```

This proved that the custom OCR model was capable of learning OCR when the data was clean and correctly labeled.

Problem:

Real plate crops looked very different from synthetic plates. They contained:

- black borders
- IND strip
- screws
- blur
- low resolution
- perspective distortion
- uneven lighting
- real-world fonts

So the synthetic-trained OCR model did not generalize well to real video crops.

---

### 6. Pseudo-label fine-tuning failed

We tried to solve the lack of labeled real data by using another OCR model to generate pseudo-labels for real cropped plates.

Problem:

- Pseudo-labels were noisy.
- Some labels were incomplete or wrong.
- The model started learning common patterns instead of reading the image.
- Validation accuracy stayed very low.

Example result:

```text
valid_plate_acc ≈ 0.0055
valid_char_acc  ≈ 0.48
```

Conclusion:

Fine-tuning on noisy labels was worse than using the clean synthetic model.

Alternative chosen:

We decided not to rely on noisy pseudo-label fine-tuning.

---

### 7. Final OCR decision: offline pretrained OCR

Since clean labeled real plate data was not available, we used an offline pretrained OCR model for final text recognition.

Final choice:

```text
EasyOCR
```

Why this was chosen:

- It runs locally.
- It does not require an external API.
- It works better on real-world scene text than our synthetic-only OCR model.
- It allows us to complete the full working system reliably.

This was an engineering trade-off:

```text
Custom OCR:
    Better for learning and experimentation,
    but not reliable without labeled real data.

Pretrained offline OCR:
    More reliable for final project completion,
    still local and practical.
```

---

## Final Design Decision

The final system uses:

```text
YOLO vehicle detection
ByteTrack vehicle tracking
Approximate speed estimation
Custom-trained YOLO plate detection
EasyOCR text recognition
Multi-frame voting
```

This gives the best balance between:

- working end-to-end performance
- no external APIs
- use of custom-trained plate detector
- reliable OCR without labeled real plate data
- explainable design decisions

---

## Limitations

This system is a project-level prototype, not a production traffic enforcement system.

Current limitations:

- Speed estimation is approximate.
- OCR accuracy depends heavily on plate crop quality.
- Very small or blurry plates may not be read correctly.
- ByteTrack may create multiple IDs for the same vehicle if detection is unstable.
- EasyOCR can confuse similar characters such as `O/0`, `I/1`, `B/8`, `G/6`.
- Night footage, motion blur, and extreme angles may reduce accuracy.

---

## Future Improvements

Possible upgrades:

1. Use camera calibration or homography for more accurate speed.
2. Train the plate detector on more diverse traffic images.
3. Generate more realistic synthetic plates with:
   - IND strip
   - screws
   - black frame
   - blur
   - shadows
   - compression artifacts
   - perspective distortion
4. Use multi-frame super-resolution before OCR.
5. Use plate-format correction more aggressively.
6. Build a small manually verified real plate dataset if possible.
7. Replace EasyOCR with a stronger offline OCR engine such as PaddleOCR if needed.
8. Improve vehicle ID stability with stronger tracker settings.

---

## Example Final Report

Example CSV output:

```csv
vehicle_id,vehicle_class,final_plate,estimated_speed_kmph,frames_tracked,movement_pixels,ocr_reads,top_plate_votes
1,car,KA03MS7979,28.4,112,719.85,5,KA03MS7979:4.25; KA03M57979:1.15
```

---

## Project Summary

This project started as an attempt to build a fully custom ANPR system. Along the way, several approaches failed:

- two-line speed estimation was too limited
- CTC OCR had backend and training issues
- synthetic OCR data was initially corrupted
- pseudo-label fine-tuning was too noisy

The final system uses the strongest parts of each attempt:

- YOLO for detection
- ByteTrack for tracking
- approximate motion-based speed estimation
- our trained YOLO model for plate localization
- EasyOCR for reliable offline text recognition
- voting over multiple frames for stability

This makes the final project practical, explainable, and complete.
