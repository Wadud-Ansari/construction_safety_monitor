# engine.py
import subprocess, os
from collections import defaultdict, deque
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort

PERSON, HEAD, HELMET, VEST = 0, 1, 2, 3
CLS_CONF = {PERSON: 0.40, HEAD: 0.35, HELMET: 0.30, VEST: 0.15}
NMS_IOU, IMGSZ, MAX_WIDTH = 0.45, 640, 960

HISTORY_SECONDS = 3.0
MIN_EVIDENCE_SECONDS = 1.5
NO_HELMET_RATIO = 0.70
NO_VEST_RATIO = 0.85

def load_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

def letterbox(img, size=IMGSZ):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top

def detect(session, frame):
    """Returns {class_id: Nx4 xyxy array in frame coordinates}."""
    canvas, r, left, top = letterbox(frame)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = session.run(None, {session.get_inputs()[0].name: np.ascontiguousarray(x)})[0]
    pred = out[0].T                      # (8400, 4 box + 4 class scores)
    boxes, scores = pred[:, :4], pred[:, 4:]
    result = {c: np.zeros((0, 4), dtype=np.float32) for c in range(4)}
    for c in range(4):
        m = scores[:, c] >= CLS_CONF[c]
        if not m.any():
            continue
        b, s = boxes[m], scores[m, c]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / r
        xywh = [[int(a), int(bb), int(cc - a), int(d - bb)] for a, bb, cc, d in xyxy]
        idx = np.array(cv2.dnn.NMSBoxes(xywh, s.astype(float).tolist(),
                                        CLS_CONF[c], NMS_IOU)).flatten().astype(int)
        if len(idx):
            result[c] = xyxy[idx]
    return result

def center(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
def inside(p, b): return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]
def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
def iou(a, b):
    i = inter(a, b)
    return i / max(area(a) + area(b) - i, 1e-6)

def head_has_helmet(head, helmets):
    return any(inter(head, m) / max(area(head), 1) > 0.25 or inside(center(m), head)
               for m in helmets)

class IoUTracker:
    """Simple greedy IoU tracker (lighter than ByteTrack; IDs can swap in crowds)."""
    def __init__(self, max_age=10, thr=0.3):
        self.tracks, self.next_id, self.max_age, self.thr = {}, 1, max_age, thr

    def update(self, boxes):
        ids = [None] * len(boxes)
        pairs = sorted(((iou(tb, b), tid, j) for tid, (tb, _) in self.tracks.items()
                        for j, b in enumerate(boxes) if iou(tb, b) >= self.thr), reverse=True)
        used_t, used_d = set(), set()
        for _, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j); ids[j] = tid
            self.tracks[tid] = [boxes[j], 0]
        for tid in list(self.tracks):
            if tid not in used_t:
                self.tracks[tid][1] += 1
                if self.tracks[tid][1] > self.max_age:
                    del self.tracks[tid]
        for j, b in enumerate(boxes):
            if ids[j] is None:
                ids[j] = self.next_id
                self.tracks[self.next_id] = [b, 0]
                self.next_id += 1
        return ids

def to_h264(src, dst):
    import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(src),
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(dst)], capture_output=True)
    return Path(dst) if r.returncode == 0 and Path(dst).exists() else Path(src)

def _box(frame, b, color, t=1):
    cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, t)

def process_video(session, src, out_dir, stride=2, max_seconds=15, progress=None):
    out_dir = Path(out_dir)
    snaps = out_dir / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Cannot open this video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, MAX_WIDTH / W0)
    W, H = int(W0 * scale), int(H0 * scale)
    eff_fps = fps / stride
    window = max(6, int(eff_fps * HISTORY_SECONDS))
    min_obs = max(3, int(eff_fps * MIN_EVIDENCE_SECONDS))
    max_frames = int(max_seconds * fps)

    raw = out_dir / "raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (W, H))
    tracker = IoUTracker(max_age=max(3, int(eff_fps)))
    hist = defaultdict(lambda: {"helmet": deque(maxlen=window), "vest": deque(maxlen=window)})
    reported, events = set(), []
    i = n_proc = 0

    while i < max_frames:
        if i % stride:
            if not cap.grab():
                break
            i += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (W, H))
        clean = frame.copy()
        det = detect(session, frame)
        persons = [b for b in det[PERSON]]
        ids = tracker.update(persons)
        heads, helmets, vests = det[HEAD], det[HELMET], det[VEST]

        for pbox, tid in zip(persons, ids):
            h = hist[tid]
            hs = [x for x in heads if inside(center(x), pbox)]
            if hs:
                head = min(hs, key=lambda x: x[1])
                h["helmet"].append(not head_has_helmet(head, helmets))
            h["vest"].append(not any(inside(center(v), pbox) for v in vests))

            flags = []
            for kind, ratio in (("helmet", NO_HELMET_RATIO), ("vest", NO_VEST_RATIO)):
                d = h[kind]
                if len(d) >= min_obs and sum(d) / len(d) >= ratio:
                    flags.append(kind)
                    if (tid, kind) not in reported:
                        reported.add((tid, kind))
                        name = f"id{tid}_no_{kind}_f{i}.jpg"
                        x1, y1, x2, y2 = [max(0, int(v)) for v in pbox]
                        crop = clean[y1:y2, x1:x2]
                        if crop.size:
                            cv2.imwrite(str(snaps / name), crop)
                        events.append({"time_s": round(i / fps, 2), "track_id": int(tid),
                                       "violation": f"no_{kind}",
                                       "snapshot": f"snapshots/{name}", "description": None})
            color = (0, 0, 255) if flags else (0, 200, 0)
            _box(frame, pbox, color, 2)
            label = f"ID{tid} " + " ".join(f"NO-{f.upper()}" for f in flags)
            cv2.putText(frame, label, (int(pbox[0]), max(15, int(pbox[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for b in heads:   _box(frame, b, (255, 200, 0))
        for b in helmets: _box(frame, b, (0, 255, 255))
        for b in vests:   _box(frame, b, (255, 0, 255))

        writer.write(frame)
        n_proc += 1
        i += 1
        if progress:
            progress(min(1.0, i / max_frames))

    cap.release()
    writer.release()
    final = to_h264(raw, out_dir / "annotated.mp4")
    if final.name == "annotated.mp4":
        raw.unlink(missing_ok=True)
    return {"video": final.name, "events": events, "frames": n_proc,
            "seconds": round(i / fps, 1), "stride": stride}