# src/time_models.py
import copy, statistics, time
from pathlib import Path
import numpy as np, onnxruntime as ort, torch
from ultralytics import YOLO

PT = r"D:\construction-safety-monitor\runs\ppe_yolo11n\weights\best.pt"
M = Path(r"D:\construction-safety-monitor\models")
WARM, N = 20, 150
x_np = np.random.rand(1, 3, 640, 640).astype(np.float32)

def stats(ts):
    return round(statistics.median(ts), 1), round(float(np.percentile(ts, 95)), 1)

def time_ort(path):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    for _ in range(WARM):
        s.run(None, {name: x_np})
    ts = []
    for _ in range(N):
        t = time.perf_counter()
        s.run(None, {name: x_np})
        ts.append((time.perf_counter() - t) * 1000)
    return stats(ts)

def time_torch(half):
    m = YOLO(PT).model.fuse().cuda().eval()
    x = torch.from_numpy(x_np).cuda()
    if half:
        m, x = copy.deepcopy(m).half(), x.half()
    with torch.inference_mode():
        for _ in range(WARM):
            m(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(N):
            t = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    return stats(ts)

if __name__ == "__main__":
    print("threads available to ORT:", ort.get_device(), "| cuda:", torch.cuda.get_device_name(0))
    rows = [("PyTorch FP32 (GPU)", time_torch(False)),
            ("PyTorch FP16 (GPU)", time_torch(True)),
            ("ONNX FP32 (CPU)", time_ort(M / "ppe_fp32.onnx")),
            ("ONNX INT8 (CPU)", time_ort(M / "ppe_int8.onnx"))]
    print("\n| model | median_ms | p95_ms |")
    for n, (med, p95) in rows:
        print(f"| {n} | {med} | {p95} |")