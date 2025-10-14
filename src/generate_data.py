import os
import json
import logging
import random
import torch
from transformers import T5Tokenizer
from src.maven_template import event_template_generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def read_jsonl(file_path):
    """อ่านไฟล์ .jsonl แล้วแปลงเป็น list ของ object"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ ไม่พบไฟล์: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def generate_data(dataset, vocab, config):
    """สร้างข้อมูล input/output สำหรับฝึก T5"""
    input_style = config.get("input_style", ["triggerword", "template"])
    output_style = config.get("output_style", ["argument"])
    tokenizer = T5Tokenizer.from_pretrained(config["model_name"])

    inputs, targets, events = [], [], []

    for data in dataset:
        tokens = data.get("tokens", [])
        triggers = data.get("events", [])
        roles = []  # MAVEN ไม่มี roles แยก

        # ✅ ตรงนี้คือจุดที่เราแก้ไข: ตัด argument "arguments" ออก
        template = event_template_generator(tokens, triggers, roles, input_style, output_style, vocab, "en")

        instance_results = template.get_training_data()
        for inp, tgt, evt_type, _, role_type in instance_results:
            if inp.strip() and tgt.strip():
                inputs.append(inp)
                targets.append(tgt)
                events.append(evt_type)

    logger.info(f"✅ Generated {len(inputs)} pairs from dataset.")
    return inputs, targets, events

def save_dataset(split, dataset, vocab, config):
    """บันทึกข้อมูลที่ generate แล้วเป็นไฟล์ JSON"""
    logger.info(f"🚀 Generating {split} set...")

    inputs, targets, events = generate_data(dataset, vocab, config)

    save_dir = os.path.join("data", "processed")
    os.makedirs(save_dir, exist_ok=True)

    output_path = os.path.join(save_dir, f"{split}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        for i in range(len(inputs)):
            json.dump({
                "input": inputs[i],
                "target": targets[i],
                "event": events[i]
            }, f, ensure_ascii=False)
            f.write("\n")

    logger.info(f"✅ Saved processed {split} set to {output_path}")

def main(config):
    logger.info(config)

    # โหลด dataset
    train_set = read_jsonl(config["train_file"])
    dev_set = read_jsonl(config["dev_file"])
    test_set = read_jsonl(config["test_file"])

    logger.info(f"📦 Train={len(train_set)}, Dev={len(dev_set)}, Test={len(test_set)}")

    # โหลด vocab (หรือจะใช้ tokenizer vocab ก็ได้)
    vocab = {"PAD": 0, "UNK": 1}

    # Generate และบันทึก
    save_dataset("train", train_set, vocab, config)
    save_dataset("dev", dev_set, vocab, config)
    save_dataset("test", test_set, vocab, config)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    main(config)
