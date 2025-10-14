import os
import json
import logging
import argparse
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)
from torch.utils.data import Dataset
from src.dataset_maven import MAVENDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Seq2SeqDataset(Dataset):
    def __init__(self, tokenizer, input_file, target_file, max_length=512):
        with open(input_file, "r", encoding="utf-8") as f:
            self.inputs = json.load(f)
        with open(target_file, "r", encoding="utf-8") as f:
            self.targets = json.load(f)

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        input_enc = self.tokenizer(
            self.inputs[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        target_enc = self.tokenizer(
            self.targets[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": input_enc["input_ids"].squeeze(),
            "attention_mask": input_enc["attention_mask"].squeeze(),
            "labels": target_enc["input_ids"].squeeze(),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fp:
        config = argparse.Namespace(**json.load(fp))

    logger.info(f"Config: {json.dumps(vars(config), indent=4)}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, cache_dir=config.cache_dir)

    train_dataset = Seq2SeqDataset(tokenizer,
                                   os.path.join(config.finetune_dir, "train_input.json"),
                                   os.path.join(config.finetune_dir, "train_target.json"),
                                   max_length=config.max_length)
    dev_dataset = Seq2SeqDataset(tokenizer,
                                 os.path.join(config.finetune_dir, "dev_input.json"),
                                 os.path.join(config.finetune_dir, "dev_target.json"),
                                 max_length=config.max_length)

    model = AutoModelForSeq2SeqLM.from_pretrained(config.model_name, cache_dir=config.cache_dir)

    training_args = Seq2SeqTrainingArguments(
        output_dir=config.finetune_dir,
        evaluation_strategy="steps",
        save_strategy="steps",
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        logging_dir=os.path.join(config.finetune_dir, "logs"),
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        predict_with_generate=True,
        generation_max_length=config.generation_max_length,
        generation_num_beams=config.generation_num_beams,
        load_best_model_at_end=True,
        report_to="none",
        seed=config.seed
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if config.do_train else None,
        eval_dataset=dev_dataset if config.do_eval else None,
        tokenizer=tokenizer,
    )

    if config.do_train:
        trainer.train()
        trainer.save_model(config.finetune_dir)

    if config.do_eval:
        eval_results = trainer.evaluate()
        logger.info(f"Eval results: {eval_results}")

    if config.do_predict:
        test_dataset = Seq2SeqDataset(tokenizer,
                                      os.path.join(config.finetune_dir, "test_input.json"),
                                      os.path.join(config.finetune_dir, "test_target.json"),
                                      max_length=config.max_length)
        preds = trainer.predict(test_dataset)
        logger.info(f"Prediction done! {len(preds.predictions)} samples")


if __name__ == "__main__":
    main()
