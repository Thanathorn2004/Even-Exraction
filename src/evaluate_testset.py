import os
import json
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sklearn.metrics import precision_score, recall_score, f1_score

# -------------------------------------------------------
# 🧩 CONFIG
# -------------------------------------------------------
MODEL_DIR = "outputs/maven_t5_base_mini/maven_t5_10types_lr5e-4"  # ✅ ใช้โมเดลที่ดีที่สุด
TEST_FILE = "data/maven/test_10types.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------
# 🚀 LOAD MODEL & TOKENIZER
# -------------------------------------------------------
print("🚀 Loading model and tokenizer...")

if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"❌ Model directory not found: {MODEL_DIR}")

tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(DEVICE)

# -------------------------------------------------------
# 📂 LOAD TEST DATA
# -------------------------------------------------------
if not os.path.exists(TEST_FILE):
    raise FileNotFoundError(f"❌ Test file not found: {TEST_FILE}")

with open(TEST_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"📦 Loaded {len(data)} test samples from {TEST_FILE}")

# -------------------------------------------------------
# 🔮 GENERATE PREDICTIONS
# -------------------------------------------------------
preds, refs = [], []
model.eval()

for i, sample in enumerate(data):
    inp = sample["input"]
    tgt = sample["target"]

    input_ids = tokenizer.encode(inp, return_tensors="pt").to(DEVICE)

    # ✅ generate output
    outputs = model.generate(
        input_ids,
        max_length=64,
        num_beams=4,
        early_stopping=True
    )

    pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
    preds.append(pred.strip())
    refs.append(tgt.strip())

    # แสดงตัวอย่างบางส่วน
    if i < 5:
        print(f"\n🧩 Input: {inp[:100]}...")
        print(f"🎯 Prediction: {pred}")
        print(f"✅ Target: {tgt}")
        print("-" * 60)

# -------------------------------------------------------
# 📊 COMPUTE METRICS
# -------------------------------------------------------
preds_bin = [1 if p.lower() == r.lower() else 0 for p, r in zip(preds, refs)]
refs_bin = [1] * len(preds_bin)

precision = precision_score(refs_bin, preds_bin, zero_division=0)
recall = recall_score(refs_bin, preds_bin, zero_division=0)
f1 = f1_score(refs_bin, preds_bin, zero_division=0)

# -------------------------------------------------------
# 🧾 DISPLAY RESULTS
# -------------------------------------------------------
print("\n=== 📊 Evaluation Metrics (F1 / Precision / Recall) ===")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print("✅ Done!")
