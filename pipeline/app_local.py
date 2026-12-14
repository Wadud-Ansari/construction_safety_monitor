# app.py
import json, subprocess, sys
from pathlib import Path
import streamlit as st

ROOT = Path(r"D:\construction-safety-monitor")
EV = ROOT / "events"

st.set_page_config(page_title="Construction Safety Monitor", layout="wide")
st.title("Construction Safety Monitor")
st.caption("YOLO11n detection + tracking, time-based violation logic, VLM incident descriptions")

def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "src" / script), *map(str, args)],
                       capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        return ["FAILED:"] + r.stderr.strip().splitlines()[-8:]
    return r.stdout.strip().splitlines()[-5:] or ["(finished, no output)"]

def to_h264():
    src, dst = EV / "output.mp4", EV / "output_h264.mp4"
    if not src.exists():
        return None
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(src),
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(dst)],
                       capture_output=True)
    return dst if dst.exists() else None

def load_events():
    raw, desc = EV / "events.jsonl", EV / "events_described.jsonl"
    path = desc if desc.exists() and raw.exists() and desc.stat().st_mtime >= raw.stat().st_mtime else raw
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

videos = sorted((ROOT / "data" / "test_videos").glob("*.mp4"))
with st.sidebar:
    st.header("Controls")
    choice = st.selectbox("Video", videos, format_func=lambda p: p.name) if videos else None
    if st.button("1. Run detection", disabled=choice is None):
        with st.spinner("Processing video (a few minutes)..."):
            st.code("\n".join(run("detect.py", choice)))
    if st.button("2. Describe events (VLM)"):
        with st.spinner("Running the VLM on flagged events..."):
            st.code("\n".join(run("vlm.py")))
    st.markdown("---")
    st.caption("Violation = bare head or no vest for most of the last 3 seconds. "
               "The VLM only describes what it sees and never decides.")

events = load_events()
left, right = st.columns([3, 2])

with left:
    st.subheader("Annotated video")
    vid = to_h264()
    if vid:
        st.video(str(vid))
    else:
        st.info("No output yet. Pick a video and press 'Run detection'.")

with right:
    st.subheader("Summary")
    a, b, c = st.columns(3)
    a.metric("Events", len(events))
    b.metric("No helmet", sum(e["violation"] == "no_helmet" for e in events))
    c.metric("No vest", sum(e["violation"] == "no_vest" for e in events))

st.subheader("Incidents")
if not events:
    st.success("No violations recorded.")
for e in events:
    col1, col2 = st.columns([1, 3])
    snap = Path(e["snapshot"])
    if snap.exists():
        col1.image(str(snap), width=160)
    col2.markdown(f"**{e['violation'].replace('_', ' ').upper()}** - person ID {e['track_id']} "
                  f"at {e['time_s']} s")
    col2.write(e.get("description") or "_Not described yet (press 'Describe events')_")
    if e.get("vlm_contradicts"):
        col2.warning("The VLM sees the item the detector says is missing - review before alerting.")
    st.divider()