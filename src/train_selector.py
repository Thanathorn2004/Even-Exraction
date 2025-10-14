import os
import json
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_processed_data(split_path):
    """โหลดข้อมูล processed และสร้าง label"""
    with open(split_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    # ใช้ event_type เป็น label แปลงเป็นตัวเลข
    event_labels = sorted(list(set([d["event"] for d in data])))
    label2id = {lbl: i for i, lbl in enumerate(event_labels)}
    for d in data:
        d["label"] = label2id[d["event"]]
    return Dataset.from_list(data), label2id

def tokenize_function(examples, tokenizer, config):
    return tokenizer(
        examples["input"],
        truncation=True,
        padding="max_length",
        max_length=config["max_length"]
    )

def main(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    model_name = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=50)

    # โหลด processed data
    train_data, label2id = load_processed_data("data/processed/train.json")
    dev_data, _ = load_processed_data("data/processed/dev.json")

    logger.info(f"📦 Loaded data: train={len(train_data)}, dev={len(dev_data)}, labels={len(label2id)}")

    # Tokenize
    tokenized_train = train_data.map(lambda x: tokenize_function(x, tokenizer, config))
    tokenized_dev = dev_data.map(lambda x: tokenize_function(x, tokenizer, config))

    training_args = TrainingArguments(
        output_dir=os.path.join(config["finetune_dir"], "selector"),
        evaluation_strategy="epoch",
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        num_train_epochs=config["num_train_epochs"],
        weight_decay=config["weight_decay"],
        logging_steps=config.get("logging_steps", 100),
        save_total_limit=1,
        save_strategy="epoch"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_dev,
        tokenizer=tokenizer
    )

    logger.info("🚀 Start training selector model...")
    trainer.train()

    out_dir = os.path.join(config["finetune_dir"], "selector")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    logger.info(f"✅ Selector model saved at: {out_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
