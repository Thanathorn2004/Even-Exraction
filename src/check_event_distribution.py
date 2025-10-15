import json
from collections import Counter

FILE = "data/maven/test_10types_balanced.json"

with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

counter = Counter([x["target"] for x in data])

print("\n📊 Event Type Distribution:")
for event, count in sorted(counter.items()):
    print(f"{event:20s} : {count}")

print(f"\n🔹 Total samples: {len(data)}")
