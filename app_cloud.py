# app_cloud.py
import json, tempfile, time
from pathlib import Path
import streamlit as st
from engine import load_session, process_video

ROOT = Path(__file__).parent
MODELS = {"FP32 (10.7 MB)": ROOT / "models" / "ppe_fp32.onnx",
          "INT8 (4.5 MB)": ROOT / "models" / "ppe_int8.onnx"}
MODELS = {k: v for k, v in MODELS.items() if v.exists()}
MAX_UPLOAD_MB = 50

st.set_page_config(page_title="Construction Safety Monitor", layout="wide")
st.title("Construction Safety Monitor")
st.caption("YOLO11n (ONNX, CPU) + tracking + time-based PPE logic. "
           "Trained on SH17 (CC BY-NC-SA 4.0), for non-commercial demonstration only.")

@st.cache_resource
def get_session(path):
    return load_session(path)

def show_result(res, base):
    base = Path(base)
    left, right = st.columns([3, 2])
    left.video((base / res["video"]).read_bytes())
    ev = res["events"]
    a, b, c = right.columns(3)
    a.metric("Events", len(ev))
    b.metric("No helmet", sum(e["violation"] == "no_helmet" for e in ev))
    c.metric("No vest", sum(e["violation"] == "no_vest" for e in ev))
    right.caption(f"{res['seconds']} s analysed, every {res['stride']}th frame")
    st.subheader("Incidents")
    if not ev:
        st.success("No violations recorded.")
    for e in ev:
        c1, c2 = st.columns([1, 4])
        snap = base / e["snapshot"]
        if snap.exists():
            c1.image(str(snap), width=140)
        c2.markdown(f"**{e['violation'].replace('_', ' ').upper()}** - person ID "
                    f"{e['track_id']} at {e['time_s']} s")
        c2.write(e.get("description") or "_No VLM description (descriptions are only "
                 "generated offline for the sample clips)._")
        st.divider()

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODELS))
    stride = st.slider("Analyse every Nth frame", 1, 4, 2,
                       help="Higher = faster, but less evidence per second")
    st.caption("A violation needs a bare head or no vest for most of 3 seconds. "
               "The vest class is the weakest (mAP50 about 0.39), so expect some false alarms.")

tab_samples, tab_upload = st.tabs(["Sample clips", "Upload a video"])

with tab_samples:
    folders = sorted(p for p in (ROOT / "samples").glob("*") if (p / "events.json").exists())
    if not folders:
        st.info("No sample clips yet.")
    else:
        pick = st.selectbox("Clip", folders, format_func=lambda p: p.name.replace("_", " "))
        show_result(json.loads((pick / "events.json").read_text(encoding="utf-8")), pick)

with tab_upload:
    st.warning("Only upload footage you have the right to use. Do not upload videos "
               "showing identifiable people without their consent. Files are processed "
               "temporarily and not stored by this app.")
    ok = st.checkbox("I confirm I have the right to upload this video")
    up = st.file_uploader(f"Video (mp4, mov, avi; max {MAX_UPLOAD_MB} MB; first 15 s analysed)",
                          type=["mp4", "mov", "avi"])
    if up and ok:
        if up.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error("File too large.")
        elif st.button("Analyse"):
            work = Path(tempfile.mkdtemp())
            src = work / ("input" + Path(up.name).suffix)
            src.write_bytes(up.getbuffer())
            bar, t0 = st.progress(0.0, text="Analysing..."), time.time()
            try:
                res = process_video(get_session(str(MODELS[model_name])), src, work / "out",
                                    stride=stride, max_seconds=15,
                                    progress=lambda f: bar.progress(f, text=f"Analysing... {int(f*100)}%"))
                bar.empty()
                st.caption(f"Done in {time.time() - t0:.0f} s")
                show_result(res, work / "out")
            except Exception as ex:
                bar.empty()
                st.error(f"Could not process this video: {ex}")