import json
import random

INPUT_PATH = "data/maven/train.jsonl"       # dataset ดั้งเดิม
OUTPUT_PATH = "data/maven/train_10types.json"  # dataset ใหม่
SELECTED_TYPES = [
    "Causation",
    "Process_start",
    "Attack",
    "Hostile_encounter",
    "Catastrophe",
    "Motion",
    "Competition",
    "Killing",
    "Process_end",
    "Social_event"
]

LIMIT_PER_TYPE = 20  # เก็บอย่างละ 20 ตัวอย่าง (รวม ~200)

subset = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        doc = json.loads(line)
        for ev in doc.get("events", []):
            ev_type = ev.get("type")
            if ev_type in SELECTED_TYPES:
                for mention in ev.get("mention", []):
                    sent_id = mention["sent_id"]
                    sentence = doc["content"][sent_id]["sentence"]
                    subset.append({
                        "input": sentence,
                        "target": f"[{ev_type}]"
                    })

# แบ่งตามประเภทและจำกัดจำนวน
grouped = {t: [] for t in SELECTED_TYPES}
for ex in subset:
    t = ex["target"][1:-1]
    if len(grouped[t]) < LIMIT_PER_TYPE:
        grouped[t].append(ex)

# รวมทุกหมวดเข้าด้วยกัน
final_data = []
for t in SELECTED_TYPES:
    final_data.extend(grouped[t])

random.shuffle(final_data)

print(f"✅ Extracted {len(final_data)} samples across {len(SELECTED_TYPES)} event types.")
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(final_data, f, ensure_ascii=False, indent=2)
print(f"💾 Saved to {OUTPUT_PATH}")
