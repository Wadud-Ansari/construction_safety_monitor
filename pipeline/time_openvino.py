# src/time_openvino.py
import statistics, time
from pathlib import Path
import numpy as np
import openvino as ov

FOLDER = Path(r"D:\construction-safety-monitor\runs\ppe_yolo11n\weights\best_openvino_model")
WARM, N = 20, 100
xml = next(FOLDER.glob("*.xml"))
x = np.random.rand(1, 3, 640, 640).astype(np.float32)

CONFIGS = {
    "default (LATENCY hint)": {"PERFORMANCE_HINT": "LATENCY"},
    "6 threads": {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 6},
    "P-cores only": {"PERFORMANCE_HINT": "LATENCY", "SCHEDULING_CORE_TYPE": "PCORE_ONLY"},
    "P-cores, no hyper-threading": {"PERFORMANCE_HINT": "LATENCY",
                                    "SCHEDULING_CORE_TYPE": "PCORE_ONLY",
                                    "ENABLE_HYPER_THREADING": False},
}

core = ov.Core()
model = core.read_model(xml)
print("model:", xml.name)
for name, cfg in CONFIGS.items():
    try:
        compiled = core.compile_model(model, "CPU", cfg)
        for _ in range(WARM):
            compiled([x])
        ts = []
        for _ in range(N):
            t = time.perf_counter()
            compiled([x])
            ts.append((time.perf_counter() - t) * 1000)
        print(f"{name:30s} median {statistics.median(ts):5.1f} ms   "
              f"p95 {np.percentile(ts, 95):5.1f} ms")
    except Exception as e:
        print(f"{name:30s} not supported: {str(e)[:80]}")