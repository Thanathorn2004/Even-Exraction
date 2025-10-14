import os
import json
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

# -------------------------------------------------------
# ✅ LOGGING CONFIG
# -------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# -------------------------------------------------------
# ✅ LOAD DATASET
# -------------------------------------------------------
def load_json_dataset(file_path, limit=None):
    """โหลด dataset จากไฟล์ JSON (list)"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ ไม่พบไฟล์: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if limit:
        random.shuffle(data)
        data = data[:limit]

    logger.info(f"📦 Loaded {len(data)} samples from {file_path}")
    return Dataset.from_list(data)

# -------------------------------------------------------
# ✅ TOKENIZATION FUNCTION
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
# ✅ MAIN TRAINING FUNCTION
# -------------------------------------------------------
def main(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    logger.info(f"🚀 Loaded config from {config_path}")

    model_name = config["model_name"]
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    # -------------------------------------------------------
    # ✅ LOAD DATA (ใช้ dataset ใหม่ 10 types)
    # -------------------------------------------------------
    train_path = "data/maven/train_10types.json"
    dev_path = "data/maven/train_10types.json"  # ใช้ชุดเดียวกันเป็น dev (เพราะข้อมูลมีน้อย)

    train_data = load_json_dataset(train_path, limit=180)
    dev_data = load_json_dataset(dev_path, limit=20)

    # -------------------------------------------------------
    # ✅ TOKENIZE DATA
    # -------------------------------------------------------
    tokenized_train = train_data.map(lambda x: tokenize_function(x, tokenizer, config))
    tokenized_dev = dev_data.map(lambda x: tokenize_function(x, tokenizer, config))
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # -------------------------------------------------------
    # ✅ TRAINING SETUP
    # -------------------------------------------------------
    save_dir = os.path.join(config["finetune_dir"], "maven_t5_10types_lr1e-4")
    os.makedirs(save_dir, exist_ok=True)

    # ❗ ลบ evaluation_strategy ออก (เวอร์ชัน 4.57.0 ยังไม่รองรับ)
    training_args = TrainingArguments(
        output_dir=save_dir,
        learning_rate=1e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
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

    # -------------------------------------------------------
    # ✅ TRAIN
    # -------------------------------------------------------
    logger.info("🚀 Starting fine-tuning on 10 event types...")
    trainer.train()
    logger.info("✅ Training complete!")

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    logger.info(f"💾 Model saved at: {save_dir}")

# -------------------------------------------------------
# ✅ ENTRY POINT
# -------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file (e.g., config/config_maven_seq2seq.json)"
    )
    args = parser.parse_args()
    main(args.config)
