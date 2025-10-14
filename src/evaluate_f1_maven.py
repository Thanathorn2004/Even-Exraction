import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sklearn.metrics import precision_score, recall_score, f1_score
import json

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------
MODEL_DIR = "outputs/maven_t5_base_mini/maven_t5_10types_lr1e-4"
TEST_FILE = "data/maven/train_10types.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------
print("🚀 Loading model and tokenizer...")
tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(DEVICE)

# -------------------------------------------------------
# LOAD DATA
# -------------------------------------------------------
with open(TEST_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

preds, refs = [], []

# -------------------------------------------------------
# GENERATE OUTPUTS
# -------------------------------------------------------
for i, sample in enumerate(data[:200]):  # ใช้ 200 ตัวอย่าง
    inp = sample["input"]
    tgt = sample["target"]

    input_ids = tokenizer.encode(inp, return_tensors="pt").to(DEVICE)
    outputs = model.generate(input_ids, max_length=64)
    pred = tokenizer.decode(outputs[0], skip_special_tokens=True)

    preds.append(pred.strip())
    refs.append(tgt.strip())

# -------------------------------------------------------
# CONVERT TO MATCHED FORMAT
# -------------------------------------------------------
preds_bin = [1 if p.lower() == r.lower() else 0 for p, r in zip(preds, refs)]
refs_bin = [1] * len(preds_bin)

precision = precision_score(refs_bin, preds_bin, zero_division=0)
recall = recall_score(refs_bin, preds_bin, zero_division=0)
f1 = f1_score(refs_bin, preds_bin, zero_division=0)

# -------------------------------------------------------
# SHOW RESULTS
# -------------------------------------------------------
print("\n=== 📊 Evaluation Metrics (F1 / Precision / Recall) ===")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print("✅ Done!")
