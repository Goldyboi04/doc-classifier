"""Fine-tune distilbert-base-uncased for 16-way document classification on
the OCR'd RVL-CDIP text. Tuned for a 6GB-VRAM GPU (batch 16, max_length 256,
fp16) -- lower BATCH_SIZE if you hit an out-of-memory error.

Usage:
    python train_distilbert.py
"""
import os
import time

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

import config
from common import load_ocr_data, save_results

MODEL_NAME = "distilbert"
BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 3


def main():
    train_df, test_df = load_ocr_data()
    print(f"train={len(train_df)} test={len(test_df)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    if device == "cpu":
        print("WARNING: no GPU detected, fine-tuning DistilBERT on CPU will be very slow")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    train_ds = Dataset.from_pandas(
        train_df[["text", "label"]].rename(columns={"label": "labels"}), preserve_index=False
    )
    test_ds = Dataset.from_pandas(
        test_df[["text", "label"]].rename(columns={"label": "labels"}), preserve_index=False
    )
    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=config.NUM_CLASSES
    ).to(device)

    output_dir = os.path.join(config.MODELS_DIR, MODEL_NAME)
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=2e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        seed=config.RANDOM_SEED,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": (preds == labels).mean()}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved model -> {output_dir}")

    start = time.time()
    pred_output = trainer.predict(test_ds)
    infer_seconds_per_doc = (time.time() - start) / max(len(test_ds), 1)
    y_pred = np.argmax(pred_output.predictions, axis=-1)

    save_results(
        MODEL_NAME,
        test_df["label"].tolist(),
        list(y_pred),
        test_df["image_path"].tolist(),
        train_seconds,
        infer_seconds_per_doc,
    )


if __name__ == "__main__":
    main()
