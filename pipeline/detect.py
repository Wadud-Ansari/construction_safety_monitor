# src/detect.py
import sys, json
from collections import defaultdict, deque
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

PERSON, HEAD, HELMET, VEST = 0, 1, 2, 3
WEIGHTS = r"D:\construction-safety-monitor\runs\ppe_yolo11n\weights\best.pt"
OUT_DIR = Path(r"D:\construction-safety-monitor\events")

# per-class confidence thresholds (vest is low because its recall is weak)
CLS_CONF = {PERSON: 0.40, HEAD: 0.35, HELMET: 0.30, VEST: 0.15}
PART_CONF_FLOOR = 0.10       # lowest confidence the part detector reports

# --- tuning (time values are in seconds, so they work at any frame rate) ---
HISTORY_SECONDS = 3.0        # how much history is kept per person
MIN_EVIDENCE_SECONDS = 1.5   # evidence needed before judging a person
NO_HELMET_RATIO = 0.70       # share of history with a bare head -> violation
NO_VEST_RATIO = 0.85         # stricter, because vest recall is low
MAX_WIDTH = 1280             # frames wider than this are downscaled

# --- restricted zone (off by default) ---
# Polygon in the coordinates of the resized frame (max 1280 px wide), e.g.:
# ZONE = [(100, 300), (500, 300), (500, 600), (100, 600)]
ZONE = None
ZONE_SECONDS = 1.0           # time a person's feet must stay inside the zone

def center(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
def inside(p, b): return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]
def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))

def head_has_helmet(head, helmets):
    for m in helmets:
        if inter(head, m) / max(area(head), 1) > 0.25 or inside(center(m), head):
            return True
    return False

def rect(frame, b, color, t=1):
    cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, t)

def main(src, weights=WEIGHTS, imgsz=640):
    OUT_DIR.mkdir(exist_ok=True)
    snap_dir = OUT_DIR / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    for old in snap_dir.glob("*.jpg"):      # start each run with a clean folder
        old.unlink()

    track_model = YOLO(weights)   # persons only, with ByteTrack
    part_model = YOLO(weights)    # head / helmet / vest, no tracking

    cap = cv2.VideoCapture(0 if src == "0" else src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, MAX_WIDTH / W)
    W, H = int(W * scale), int(H * scale)

    window = max(10, int(fps * HISTORY_SECONDS))
    min_obs = max(5, int(fps * MIN_EVIDENCE_SECONDS))
    zone_frames = max(1, int(fps * ZONE_SECONDS))
    zone_np = np.array(ZONE, dtype=np.int32) if ZONE else None

    writer = cv2.VideoWriter(str(OUT_DIR / "output.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    hist = defaultdict(lambda: {"helmet": deque(maxlen=window),
                                "vest": deque(maxlen=window)})
    zone_count = defaultdict(int)
    reported = set()
    log = open(OUT_DIR / "events.jsonl", "w", encoding="utf-8")
    n = 0

    def report(tid, kind, clean_frame, pbox):
        if (tid, kind) in reported:
            return
        reported.add((tid, kind))
        name = "restricted_zone" if kind == "zone" else f"no_{kind}"
        snap = snap_dir / f"id{tid}_{name}_f{n}.jpg"
        x1, y1, x2, y2 = [max(0, int(v)) for v in pbox]
        crop = clean_frame[y1:y2, x1:x2]
        if crop.size:
            cv2.imwrite(str(snap), crop)
        log.write(json.dumps({
            "time_s": round(n / fps, 2), "frame": n, "track_id": tid,
            "violation": name, "snapshot": str(snap),
            "description": None}) + "\n")
        log.flush()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (W, H))
        clean = frame.copy()          # unannotated copy, used for snapshots

        # 1) persons, tracked
        tr = track_model.track(frame, imgsz=imgsz, conf=CLS_CONF[PERSON],
                               classes=[PERSON], persist=True,
                               tracker="bytetrack.yaml", device=0, verbose=False)[0]
        if tr.boxes.id is not None:
            p_boxes = tr.boxes.xyxy.cpu().numpy()
            p_ids = tr.boxes.id.int().cpu().tolist()
        else:
            p_boxes, p_ids = [], []

        # 2) head / helmet / vest, plain detection
        res = part_model.predict(frame, imgsz=imgsz, conf=PART_CONF_FLOOR,
                                 classes=[HEAD, HELMET, VEST],
                                 device=0, verbose=False)[0]
        cls = res.boxes.cls.int().cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        xyxy = res.boxes.xyxy.cpu().numpy()
        good = np.array([c >= CLS_CONF[int(k)] for c, k in zip(conf, cls)], dtype=bool)
        cls, xyxy = cls[good], xyxy[good]
        heads, helmets, vests = xyxy[cls == HEAD], xyxy[cls == HELMET], xyxy[cls == VEST]

        for pbox, tid in zip(p_boxes, p_ids):
            h = hist[tid]

            # helmet evidence: topmost head inside this person's box
            hs = [x for x in heads if inside(center(x), pbox)]
            if hs:
                head = min(hs, key=lambda x: x[1])
                h["helmet"].append(not head_has_helmet(head, helmets))  # True = bare head
            # vest evidence: any vest centre inside this person's box
            h["vest"].append(not any(inside(center(v), pbox) for v in vests))  # True = no vest

            flags = []
            for kind, ratio in (("helmet", NO_HELMET_RATIO), ("vest", NO_VEST_RATIO)):
                d = h[kind]
                if len(d) >= min_obs and sum(d) / len(d) >= ratio:
                    flags.append(kind)
                    report(tid, kind, clean, pbox)

            # restricted zone: foot point (bottom-centre of the box) inside polygon
            if zone_np is not None:
                foot = (float((pbox[0] + pbox[2]) / 2), float(pbox[3]))
                if cv2.pointPolygonTest(zone_np, foot, False) >= 0:
                    zone_count[tid] += 1
                else:
                    zone_count[tid] = 0
                if zone_count[tid] >= zone_frames:
                    flags.append("zone")
                    report(tid, "zone", clean, pbox)

            color = (0, 0, 255) if flags else (0, 200, 0)
            rect(frame, pbox, color, 2)
            names = {"helmet": "NO-HELMET", "vest": "NO-VEST", "zone": "RESTRICTED-ZONE"}
            rh = sum(h["helmet"]) / max(1, len(h["helmet"]))
            rv = sum(h["vest"]) / max(1, len(h["vest"]))
            label = f"ID{tid} h{rh:.2f} v{rv:.2f} " + " ".join(names[f] for f in flags)
            cv2.putText(frame, label, (int(pbox[0]), max(15, int(pbox[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        for b in heads:   rect(frame, b, (255, 200, 0))
        for b in helmets: rect(frame, b, (0, 255, 255))
        for b in vests:   rect(frame, b, (255, 0, 255))
        if zone_np is not None:
            cv2.polylines(frame, [zone_np], True, (0, 165, 255), 2)

        writer.write(frame)
        n += 1
        if n % 100 == 0:
            print(f"{n} frames...")

    cap.release(); writer.release(); log.close()
    print(f"{n} frames processed, {len(reported)} violation events -> {OUT_DIR}")

if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else "0"
    w = sys.argv[2] if len(sys.argv) > 2 else WEIGHTS
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    main(video, w, size)