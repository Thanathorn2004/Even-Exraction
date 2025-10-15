import torch
import json
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from collections import defaultdict
import pandas as pd
import os

MODEL_DIR = "outputs/maven_t5_base_mini/maven_t5_10types_lr5e-4"
TEST_FILE = "data/maven/test_10types_balanced.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("🚀 Loading model...")
tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(DEVICE)
with open(TEST_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)
print(f"📦 Loaded {len(data)} samples from {TEST_FILE}")
results = defaultdict(lambda: {"preds": [], "refs": []})

for i, sample in enumerate(data):
    inp = sample["input"]
    tgt = sample["target"]
    input_ids = tokenizer.encode(inp, return_tensors="pt").to(DEVICE)
    outputs = model.generate(input_ids, max_length=64)
    pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
    results[tgt]["preds"].append(pred.strip())
    results[tgt]["refs"].append(tgt.strip())
rows = []
for event, group in results.items():
    preds = group["preds"]
    refs = group["refs"]
    preds_bin = [1 if p.lower() == r.lower() else 0 for p, r in zip(preds, refs)]
    refs_bin = [1] * len(preds_bin)
    precision = precision_score(refs_bin, preds_bin, zero_division=0)
    recall = recall_score(refs_bin, preds_bin, zero_division=0)
    f1 = f1_score(refs_bin, preds_bin, zero_division=0)
    acc = accuracy_score(refs_bin, preds_bin)
    rows.append({
        "Event Type": event,
        "Samples": len(refs),
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1 (%)": round(f1 * 100, 2),
        "Accuracy (%)": round(acc * 100, 2)
    })

df = pd.DataFrame(rows).sort_values(by="F1 (%)", ascending=False)
os.makedirs("results", exist_ok=True)
df.to_csv("results/event_difficulty_results.csv", index=False)
print("\n✅ Results saved to results/event_difficulty_results.csv\n")
print("=== 📊 Event Type Difficulty Ranking ===")
print(df.to_string(index=False))

import matplotlib.pyplot as plt
plt.figure(figsize=(10,5))
plt.barh(df["Event Type"], df["F1 (%)"])
plt.xlabel("F1 Score (%)")
plt.ylabel("Event Type")
plt.title("Event Type Difficulty (Higher F1 = Easier)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("results/event_f1_barplot.png")
plt.show()
