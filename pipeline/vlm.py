# src/vlm.py
import json
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"
EVENTS = Path(r"D:\construction-safety-monitor\events\events.jsonl")
OUT = Path(r"D:\construction-safety-monitor\events\events_described.jsonl")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # use "cpu" while training is running

LABELS = {"no_helmet": "no helmet detected",
          "no_vest": "no high-visibility vest detected",
          "restricted_zone": "entered a restricted zone"}

# The prompt is deliberately neutral: it never mentions the violation.
PROMPT = ("Describe the person in this image in one complete sentence. "
          "Say what they are wearing on their head and on their upper body, "
          "and what they are doing. Describe only what is clearly visible.")

def main():
    dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=dtype).to(DEVICE)

    events = [json.loads(l) for l in EVENTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not events:
        print("No events to describe.")
        return
    with OUT.open("w", encoding="utf-8") as f:
        for ev in events:
            img = Image.open(ev["snapshot"]).convert("RGB")
            messages = [{"role": "user",
                         "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=text, images=[img], return_tensors="pt").to(DEVICE)
            out = model.generate(**inputs, min_new_tokens=15, max_new_tokens=60, do_sample=False)
            reply = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True)[0].strip()
            issue = LABELS.get(ev["violation"], ev["violation"])
            ev["description"] = reply
            ev["incident"] = f"[{ev['time_s']}s] Person ID {ev['track_id']}: {issue}. Scene: {reply}"
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            print(ev["incident"])
    print("wrote", OUT)

if __name__ == "__main__":
    main()