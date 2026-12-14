# Construction Safety Monitor

Detects missing helmets and high-visibility vests in construction-site video using YOLO11n,
tracks each worker, and (offline) adds a short description of each incident with a small
vision-language model. Includes an INT8 quantization study for CPU deployment.

**Live demo:** https://wadudconstructionsafetymonitor.streamlit.app/

## Pipeline

```mermaid
flowchart LR
    V[Video] --> D[YOLO11n ONNX: person, head, helmet, vest]
    D --> T[Person tracking]
    T --> L[Time-window logic: 3 s history, 1.5 s minimum evidence]
    L --> E[Event + snapshot]
    E --> M[SmolVLM-500M description, offline]
```

A person is flagged only if a bare head (or no vest) is seen for most of the last 3 seconds.
The detector decides; the VLM only describes what it sees and can contradict a flag.

## Detector results (SH17 validation set, 1,527 images)

| Class | mAP50 | Train instances |
|---|---|---|
| person | 0.898 | 11,068 |
| head | 0.889 | 9,558 |
| helmet | 0.622 | 773 |
| safety-vest | 0.388 | 433 |
| **all** | **0.699** | |

## Quantization (640 px, median latency over 150 runs)

| Model | Device | Size | mAP50 | Helmet | Vest | Latency |
|---|---|---|---|---|---|---|
| PyTorch FP32 | RTX 2050 | 5.5 MB | 0.699 | 0.621 | 0.388 | 12.7 ms |
| PyTorch FP16 | RTX 2050 | 5.5 MB | 0.699 | 0.622 | 0.388 | 11.5 ms |
| ONNX FP32 | i7-13620H | 10.7 MB | 0.699 | 0.623 | 0.386 | 30.8 ms |
| ONNX INT8 (head in FP32) | i7-13620H | 4.5 MB | 0.695 | 0.630 | 0.371 | 30.3 ms |

- The first INT8 attempt collapsed to 0 mAP: quantizing the detection head destroyed the class scores.
  Keeping the head in FP32 fixed it.
- INT8 is 2.4x smaller for -0.004 mAP50, with no CPU speedup on this machine.
- OpenVINO was slower and unstable on this hybrid-core CPU, so it was dropped.

## Known limitations

- The vest class is weak (recall about 0.40). It produced false "no vest" alarms on a test clip
  where workers wore vests from the side, from behind, or under a clear jacket.
  Lowering the vest threshold removed them.
- Violation detection has so far been tested mainly on clips without real violations.
  Recall on genuine violations is not yet measured.
- The cloud demo uses a simpler IoU tracker than the ByteTrack used locally, so IDs can swap in crowds.
- VLM descriptions come from a 500M model and can be wrong; they are supporting evidence only.

## Repo layout

- `app_cloud.py`, `engine.py`: CPU-only demo (ONNX Runtime, no PyTorch)
- `pipeline/`: dataset prep, training, local detection with ByteTrack, VLM, quantization, benchmarks
- `models/`: exported ONNX models
- `samples/`: precomputed example results

## Data and licence

Trained on the SH17 dataset (CC BY-NC-SA 4.0): Ahmad et al., "SH17: A Dataset for Human Safety and
Personal Protective Equipment Detection in Manufacturing Industry". Non-commercial use only.
Do not upload footage of identifiable people without their consent.