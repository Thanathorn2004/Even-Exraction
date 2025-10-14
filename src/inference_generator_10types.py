import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import json
import os

# -------------------------------------------------------
# ✅ CONFIG
# -------------------------------------------------------
CONFIG_PATH = "config/config_maven_seq2seq.json"
MODEL_DIR = "outputs/maven_t5_base_mini/maven_t5_10types_mini"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------
# ✅ LOAD MODEL
# -------------------------------------------------------
def load_model():
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(f"❌ Model not found at: {MODEL_DIR}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"🚀 Loading model from {MODEL_DIR} ...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(DEVICE)
    print("✅ Model and tokenizer loaded successfully.")
    return tokenizer, model

# -------------------------------------------------------
# ✅ PREDICTION FUNCTION
# -------------------------------------------------------
def predict_event(sentence, tokenizer, model):
    if not sentence.strip():
        return "⚠️ Please enter a valid sentence."

    input_text = sentence.strip()
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(DEVICE)

    output = model.generate(
        input_ids,
        max_length=64,
        num_beams=4,
        early_stopping=True
    )

    prediction = tokenizer.decode(output[0], skip_special_tokens=True)
    return prediction

# -------------------------------------------------------
# ✅ MAIN LOOP
# -------------------------------------------------------
if __name__ == "__main__":
    tokenizer, model = load_model()
    print("\n==============================================")
    print("🧩 MAVEN Event Extraction — 10 Types (Inference)")
    print("==============================================")
    print("💬 Type a sentence (or type 'exit' to quit)\n")

    while True:
        text = input("📝 Input: ").strip()
        if text.lower() in ["exit", "quit", "q"]:
            print("👋 Exiting inference mode.")
            break

        result = predict_event(text, tokenizer, model)
        print(f"🎯 Prediction: {result}")
        print("----------------------------------------------")
