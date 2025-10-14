import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import json
from evaluate import load  # ✅ ใช้ evaluate แทน datasets.load_metric
import numpy as np

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------
MODEL_DIR = "outputs/maven_t5_base_mini/maven_t5_10types_mini"  # ✅ ตรวจให้ตรงกับโฟลเดอร์ที่คุณเทรน
TEST_FILE = "data/maven/train_10types.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------
print("🚀 Loading model and tokenizer...")
tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(DEVICE)
print("✅ Model and tokenizer loaded successfully.")

# -------------------------------------------------------
# LOAD DATA
# -------------------------------------------------------
with open(TEST_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# -------------------------------------------------------
# LOAD METRICS
# -------------------------------------------------------
rouge = load("rouge")
bleu = load("bleu")

predictions, references = [], []

# -------------------------------------------------------
# GENERATE PREDICTIONS
# -------------------------------------------------------
print("🔹 Running inference for evaluation (first 50 samples)...\n")

for i, sample in enumerate(data[:50]):
    input_text = sample["input"]
    target_text = sample["target"]

    # Encode and predict
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(DEVICE)
    outputs = model.generate(input_ids, max_length=64)
    pred = tokenizer.decode(outputs[0], skip_special_tokens=True)

    predictions.append(pred)
    references.append(target_text)

    # แสดงผลบางส่วนให้ดู
    print(f"{i+1}.")
    print("🧩 Input:", input_text)
    print("🎯 Prediction:", pred)
    print("✅ Target:", target_text)
    print("-" * 80)

# -------------------------------------------------------
# COMPUTE METRICS
# -------------------------------------------------------
print("\n📊 Computing metrics...")
rouge_result = rouge.compute(predictions=predictions, references=references)
bleu_result = bleu.compute(predictions=predictions, references=references)

# -------------------------------------------------------
# SHOW RESULTS
# -------------------------------------------------------
print("\n=== 📈 Evaluation Results (50 samples) ===")
print(f"ROUGE-1: {rouge_result['rouge1']:.4f}")
print(f"ROUGE-L: {rouge_result['rougeL']:.4f}")
print(f"BLEU: {bleu_result['bleu']:.4f}")
print("✅ Done!")
