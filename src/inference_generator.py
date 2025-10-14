import argparse
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from colorama import Fore, Style, init
import os

# ✅ Initialize color output (for Windows PowerShell)
init(autoreset=True)

def load_model(model_dir):
    print(Fore.CYAN + f"🚀 Loading model from {model_dir}")
    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir)
    return tokenizer, model

def predict_event(sentence, model_dir):
    tokenizer, model = load_model(model_dir)
    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=128, num_beams=4)

    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return prediction.strip()

def colorful_output(sentence, prediction):
    print()
    print(Fore.CYAN + "🧩 Input:" + Style.RESET_ALL, sentence)
    print()
    print(Fore.GREEN + "🎯 Prediction:" + Style.RESET_ALL)

    # 💡 Try to highlight trigger and event
    pred = prediction
    pred = pred.replace("<|triggerword|>", Fore.YELLOW + "⚡ Trigger → " + Style.RESET_ALL)
    pred = pred.replace("[", Fore.MAGENTA + "[" + Style.RESET_ALL)
    pred = pred.replace("]", Fore.MAGENTA + "]" + Style.RESET_ALL)

    # Add emojis for fun readability
    if "fire" in sentence.lower():
        pred += " 🔥"
    elif "explosion" in sentence.lower():
        pred += " 💥"
    elif "attack" in sentence.lower():
        pred += " ⚔️"
    elif "earthquake" in sentence.lower():
        pred += " 🌎"
    elif "flood" in sentence.lower():
        pred += " 💧"

    print("   " + pred)
    print()
    print(Fore.YELLOW + "✨ Done! Model prediction complete.")

def main(config_path, sentence):
    # 🧠 Use mini model if exists
    model_dir = "outputs/maven_t5_base_mini_mini"
    if not os.path.exists(model_dir):
        model_dir = "outputs/maven_t5_base_mini"

    prediction = predict_event(sentence, model_dir)
    colorful_output(sentence, prediction)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sentence", required=True)
    args = parser.parse_args()
    main(args.config, args.sentence)
