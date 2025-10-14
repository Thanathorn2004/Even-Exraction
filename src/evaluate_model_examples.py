import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import pandas as pd

# ========== CONFIG ==========
MODEL_PATH = "outputs/maven_t5_base_mini_mini"  # path โมเดล mini ของคุณ
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========== LOAD MODEL ==========
tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)

# ========== TEST SENTENCES ==========
examples = [
    ("A massive earthquake hit Indonesia yesterday.", "Catastrophe"),
    ("Two people were killed in a car accident.", "Life.Die"),
    ("The president warned citizens about the storm.", "Warning"),
    ("The plane arrived safely at the airport.", "Arriving"),
    ("The fire caused serious damage to the building.", "Causation"),
    ("The army launched a surprise attack.", "Conflict.Attack"),
    ("Scientists discovered water on Mars.", "Know"),
    ("The company sent letters to all clients.", "Sending"),
    ("The teacher placed the books on the desk.", "Placing"),
    ("The explosion destroyed several houses.", "Destroying")
]

# ========== RUN INFERENCE ==========
results = []
for text, label in examples:
    input_ids = tokenizer.encode(text, return_tensors="pt").to(DEVICE)
    output = model.generate(input_ids, max_length=64)
    pred = tokenizer.decode(output[0], skip_special_tokens=True)
    results.append({
        "Input Sentence": text,
        "Predicted Event": pred.strip(),
        "Expected Event": label,
        "Match": "✅" if label.lower() in pred.lower() else "❌"
    })

# ========== EVALUATION ==========
df = pd.DataFrame(results)
accuracy = (df["Match"] == "✅").mean() * 100

# ========== DISPLAY ==========
print("=== 🧪 MODEL EVALUATION RESULTS ===\n")
print(df.to_string(index=False))
print("\n✅ Accuracy (approx.): {:.2f}%".format(accuracy))
