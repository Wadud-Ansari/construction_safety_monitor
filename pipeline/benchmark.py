# src/benchmark.py
import csv
from pathlib import Path
from ultralytics import YOLO

DATA = r"D:\construction-safety-monitor\dataset\data.yaml"
PT = r"D:\construction-safety-monitor\runs\ppe_yolo11n\weights\best.pt"
M = Path(r"D:\construction-safety-monitor\models")

CONFIGS = [  # name, path, device, half
    ("PyTorch FP32 (GPU)", PT, 0, False),
    ("PyTorch FP16 (GPU)", PT, 0, True),
    ("ONNX FP32 (CPU)", str(M / "ppe_fp32.onnx"), "cpu", False),
    ("ONNX INT8 (CPU)", str(M / "ppe_int8.onnx"), "cpu", False),
]

def main():
    rows = []
    for name, path, dev, half in CONFIGS:
        print("\n==", name)
        m = YOLO(path, task="detect").val(data=DATA, imgsz=640, batch=1,
                                          device=dev, half=half, plots=False, verbose=False)
        rows.append({
            "model": name,
            "size_MB": round(Path(path).stat().st_size / 1e6, 1),
            "mAP50": round(m.box.map50, 3),
            "mAP50-95": round(m.box.map, 3),
            "helmet_mAP50": round(m.box.ap50[2], 3),
            "vest_mAP50": round(m.box.ap50[3], 3),
            "inference_ms": round(m.speed["inference"], 1),
        })
    out = Path(r"D:\construction-safety-monitor\events\benchmarks.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print("\n| " + " | ".join(rows[0]) + " |")
    for r in rows:
        print("| " + " | ".join(str(v) for v in r.values()) + " |")

if __name__ == "__main__":
    main()