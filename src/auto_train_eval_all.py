import os
import json
import torch
import csv
import logging
import random
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from sklearn.metrics import precision_score, recall_score, f1_score

# -------------------------------------------------------
# 🧩 CONFIG
# -------------------------------------------------------
CONFIG_PATH = r"config/config_maven_seq2seq.json"
DATA_PATH = r"data/maven/train_10types.json"
FINETUNE_DIR = r"outputs/maven_t5_base_mini"
RESULTS_CSV = "results_auto.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 3 พารามิเตอร์ที่ต้องการทดลอง
LR_LIST = [1e-4, 3e-4, 5e-4]
BATCH_SIZE = 4
EPOCHS = 2
TRAIN_LIMIT = 180
DEV_LIMIT = 20
TEST_LIMIT = 50

# -------------------------------------------------------
# 🧠 Logging
# -------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# -------------------------------------------------------
# 🧩 LOAD DATASET
# -------------------------------------------------------
def load_json_dataset(file_path, limit=None):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if limit:
        random.shuffle(data)
        data = data[:limit]
    return Dataset.from_list(data)

# -------------------------------------------------------
# 🧩 TOKENIZATION
# -------------------------------------------------------
def tokenize_function(examples, tokenizer, config):
    inputs = tokenizer(
        examples["input"],
        max_length=config.get("max_length", 128),
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        examples["target"],
        max_length=config.get("generation_max_length", 64),
        truncation=True,
        padding="max_length"
    )
    inputs["labels"] = labels["input_ids"]
    return inputs

# -------------------------------------------------------
# 🧩 TRAIN + EVAL
# -------------------------------------------------------
def train_and_eval(lr_value):
    logger.info(f"🚀 Training with learning_rate={lr_value}")

    # Load config
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    tokenizer = T5Tokenizer.from_pretrained(config["model_name"])
    model = T5ForConditionalGeneration.from_pretrained(config["model_name"])

    # Load dataset
    train_data = load_json_dataset(DATA_PATH, TRAIN_LIMIT)
    dev_data = load_json_dataset(DATA_PATH, DEV_LIMIT)
    test_data = load_json_dataset(DATA_PATH, TEST_LIMIT)

    tokenized_train = train_data.map(lambda x: tokenize_function(x, tokenizer, config))
    tokenized_dev = dev_data.map(lambda x: tokenize_function(x, tokenizer, config))
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # Save directory
    save_dir = os.path.join(FINETUNE_DIR, f"maven_t5_10types_lr{lr_value}")
    os.makedirs(save_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=save_dir,
        learning_rate=lr_value,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_dev,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Train
    trainer.train()
    logger.info("✅ Training complete!")

    # Save model
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # -------------------------------------------------------
    # 🔍 EVALUATE (F1)
    # -------------------------------------------------------
    model.to(DEVICE)
    preds, refs = [], []

    for i, sample in enumerate(test_data):
        inp = sample["input"]
        tgt = sample["target"]

        input_ids = tokenizer.encode(inp, return_tensors="pt").to(DEVICE)
        outputs = model.generate(input_ids, max_length=64)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)

        preds.append(pred.strip())
        refs.append(tgt.strip())

    preds_bin = [1 if p.lower() == r.lower() else 0 for p, r in zip(preds, refs)]
    refs_bin = [1] * len(preds_bin)

    precision = precision_score(refs_bin, preds_bin, zero_division=0)
    recall = recall_score(refs_bin, preds_bin, zero_division=0)
    f1 = f1_score(refs_bin, preds_bin, zero_division=0)

    logger.info(f"📊 LR={lr_value} | Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    return lr_value, precision, recall, f1

# -------------------------------------------------------
# 🧩 MAIN
# -------------------------------------------------------
if __name__ == "__main__":
    results = []

    for lr in LR_LIST:
        lr_value, precision, recall, f1 = train_and_eval(lr)
        results.append([lr_value, precision, recall, f1])

    # Save results
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Learning Rate", "Precision", "Recall", "F1 Score"])
        writer.writerows(results)

    print("\n=== 📊 FINAL RESULTS ===")
    print(f"{'Learning Rate':<15} {'Precision':<12} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 50)
    for lr, p, r, f in results:
        print(f"{lr:<15} {p*100:<12.2f} {r*100:<10.2f} {f*100:<10.2f}")
    print("✅ Done! Results saved to results_auto.csv")
