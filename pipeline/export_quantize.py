# src/export_quantize.py
import random
from pathlib import Path
import cv2, numpy as np, onnx
import onnxruntime as ort
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from onnxruntime.quantization import (quantize_static, CalibrationDataReader,
                                      QuantType, QuantFormat)

WEIGHTS = Path(r"D:\construction-safety-monitor\runs\ppe_yolo11n\weights\best.pt")
CALIB_DIR = Path(r"D:\construction-safety-monitor\dataset\images\train")
MODELS = Path(r"D:\construction-safety-monitor\models")
IMGSZ, N_CALIB = 640, 200
HEAD_PREFIX = "/model.23"      # the Detect head of YOLO11n

class Reader(CalibrationDataReader):
    def __init__(self, onnx_path):
        self.name = ort.InferenceSession(str(onnx_path),
                    providers=["CPUExecutionProvider"]).get_inputs()[0].name
        files = sorted(CALIB_DIR.glob("*.jpg"))
        random.Random(0).shuffle(files)
        self.files = iter(files[:N_CALIB])
        self.lb = LetterBox((IMGSZ, IMGSZ), auto=False)

    def get_next(self):
        f = next(self.files, None)
        if f is None:
            return None
        img = self.lb(image=cv2.imread(str(f)))
        x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return {self.name: np.ascontiguousarray(x)}

def main():
    MODELS.mkdir(exist_ok=True)
    onnx_fp32 = Path(YOLO(str(WEIGHTS)).export(
        format="onnx", imgsz=IMGSZ, opset=17, simplify=True, dynamic=False))
    fp32 = MODELS / "ppe_fp32.onnx"
    fp32.write_bytes(onnx_fp32.read_bytes())
    print("FP32 ONNX:", fp32, round(fp32.stat().st_size / 1e6, 2), "MB")

    # keep the whole detection head in FP32
    graph = onnx.load(str(fp32)).graph
    exclude = [n.name for n in graph.node if n.name.startswith(HEAD_PREFIX)]
    print(f"Excluding {len(exclude)} head nodes from quantization")
    if not exclude:
        names = [n.name for n in graph.node]
        raise SystemExit(f"No nodes start with {HEAD_PREFIX}. First/last node names: "
                         f"{names[:3]} ... {names[-5:]}")

    int8 = MODELS / "ppe_int8.onnx"
    quantize_static(str(fp32), str(int8), Reader(fp32),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=exclude)
    print("INT8 ONNX:", int8, round(int8.stat().st_size / 1e6, 2), "MB")

if __name__ == "__main__":
    main()