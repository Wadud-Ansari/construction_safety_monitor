# src/train.py
from ultralytics import YOLO

SMOKE_TEST = False   # True = quick pipeline check; set False for the real run

def main():
    model = YOLO("yolo11n.pt")          # downloads automatically on first run
    if SMOKE_TEST:
        model.train(
            data=r"D:\construction-safety-monitor\dataset\data.yaml",
            epochs=2, fraction=0.05,    # 5% of the data, 2 epochs
            imgsz=640, batch=12, workers=2, device=0,
            project=r"D:\construction-safety-monitor\runs", name="smoke",
            exist_ok=True,
        )
    else:
        model.train(
            data=r"D:\construction-safety-monitor\dataset\data.yaml",
            epochs=60, patience=15,
            imgsz=640, batch=8, workers=2, device=0,
            cache=False, amp=True,
            project=r"D:\construction-safety-monitor\runs", name="ppe_yolo11n",
            exist_ok=True,
        )
    metrics = YOLO(
        r"D:\construction-safety-monitor\runs\ppe_yolo11n\weights\best.pt"
        if not SMOKE_TEST else
        r"D:\construction-safety-monitor\runs\smoke\weights\best.pt"
    ).val(data=r"D:\construction-safety-monitor\dataset\data.yaml", imgsz=640)
    print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)

if __name__ == "__main__":      # required on Windows (dataloader workers)
    main()