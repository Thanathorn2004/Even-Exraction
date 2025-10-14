import json
from collections import Counter

INPUT_PATH = "data/maven/train.jsonl"
event_types = []

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        doc = json.loads(line)
        for ev in doc.get("events", []):
            event_types.append(ev["type"])

counter = Counter(event_types)
print(f"✅ Found {len(counter)} unique event types.")
print("\n=== Top 30 event types ===")
for ev_type, count in counter.most_common(30):
    print(f"{ev_type:<40} {count}")
