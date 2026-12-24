"""Fast LoRA personal-voice adaptation on top of our Epoch 3 Whisper-small model.

Trains a lightweight LoRA adapter (r=8 on q_proj/v_proj) on ~80% of my_data/
and evaluates before vs after on the held-out ~20% clips (WER & CER), then
merges and exports a CTranslate2 int8 model.
"""

import argparse
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List

import jiwer
import numpy as np
import pandas as pd
import torch
from datasets import Audio, Dataset, Features, Value
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from kurdish_text import normalize_for_eval, normalize_kurdish

SAMPLE_RATE = 16000
SEED = 42


@dataclass
class WhisperCollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio = [f["audio"]["array"] for f in features]
        batch = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        )
        label_batch = self.processor.tokenizer(
            [f["sentence"] for f in features],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=448,
        )
        labels = label_batch["input_ids"].masked_fill(
            label_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def eval_model(model, processor, dev_df, device="cuda"):
    model.eval()
    dtype = next(model.parameters()).dtype
    preds = []
    for path in dev_df["audio"]:
        from faster_whisper.audio import decode_audio

        wav = decode_audio(path, sampling_rate=SAMPLE_RATE)
        feats = processor.feature_extractor(
            [wav], sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device=device, dtype=dtype)
        with torch.no_grad():
            ids = model.generate(feats, max_length=225)
        txt = processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        preds.append(txt)
    refs = [normalize_for_eval(s) for s in dev_df["sentence"]]
    norm_preds = [normalize_for_eval(p) for p in preds]
    return (
        100 * jiwer.wer(refs, norm_preds),
        100 * jiwer.cer(refs, norm_preds),
        preds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, help="Epoch 3 HF checkpoint dir")
    parser.add_argument("--data-dir", default="my_data", help="dir with metadata.tsv + clips/")
    parser.add_argument("--out-dir", default="/content/adapted-ckb")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--test-count", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_csv(f"{args.data_dir}/metadata.tsv", sep="\t", dtype=str).dropna(
        subset=["path", "sentence"]
    )
    df["audio"] = args.data_dir + "/" + df["path"]
    df["sentence"] = df["sentence"].map(normalize_kurdish)

    rng = np.random.default_rng(SEED)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    test_idx = set(idx[: args.test_count].tolist())
    dev_df = df.iloc[sorted(test_idx)].reset_index(drop=True)
    train_df = df.iloc[sorted(set(idx.tolist()) - test_idx)].reset_index(drop=True)
    print(f"split: {len(train_df)} train / {len(dev_df)} held-out test", flush=True)

    features = Features(
        {"audio": Audio(sampling_rate=SAMPLE_RATE), "sentence": Value("string")}
    )
    train_ds = Dataset.from_dict(
        {"audio": train_df.audio.tolist(), "sentence": train_df.sentence.tolist()},
        features=features,
    )
    dev_ds = Dataset.from_dict(
        {"audio": dev_df.audio.tolist(), "sentence": dev_df.sentence.tolist()},
        features=features,
    )

    processor = WhisperProcessor.from_pretrained(
        args.base_model, language="fa", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.float32
    )
    model.generation_config.language = "fa"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    base_wer, base_cer, base_preds = eval_model(model, processor, dev_df, device)
    print(f"\nBEFORE (Epoch 3) on {len(dev_df)} held-out clips: WER={base_wer:.2f}% | CER={base_cer:.2f}%", flush=True)

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def compute_metrics(pred):
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        preds = processor.tokenizer.batch_decode(
            pred.predictions.tolist(), skip_special_tokens=True
        )
        refs = processor.tokenizer.batch_decode(
            label_ids.tolist(), skip_special_tokens=True
        )
        return {
            "wer": 100 * jiwer.wer([normalize_for_eval(r) for r in refs], [normalize_for_eval(p) for p in preds]),
            "cer": 100 * jiwer.cer([normalize_for_eval(r) for r in refs], [normalize_for_eval(p) for p in preds]),
        }

    train_args = Seq2SeqTrainingArguments(
        output_dir=f"{args.out_dir}/ckpt",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=args.lr,
        warmup_steps=5,
        num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(),
        predict_with_generate=True,
        generation_max_length=225,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=5,
        remove_unused_columns=False,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        seed=SEED,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=WhisperCollator(processor),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    merged = trainer.model.merge_and_unload()
    merged.to(device)
    after_wer, after_cer, after_preds = eval_model(merged, processor, dev_df, device)

    print("\n================ BEFORE vs AFTER (held-out clips) ================", flush=True)
    print(f"BEFORE (Epoch 3): WER {base_wer:.2f}% | CER {base_cer:.2f}%", flush=True)
    print(f"AFTER  (LoRA)   : WER {after_wer:.2f}% | CER {after_cer:.2f}%", flush=True)
    print(f"CHANGE          : WER {base_wer - after_wer:+.2f} pts | CER {base_cer - after_cer:+.2f} pts", flush=True)
    for i, row in dev_df.iterrows():
        print(f"\n[{i}] {row['path']}")
        print(f"  REF   : {row['sentence']}")
        print(f"  BEFORE: {base_preds[i]}")
        print(f"  AFTER : {after_preds[i]}")

    hf_out = f"{args.out_dir}/hf"
    ct2_out = f"{args.out_dir}/ct2"
    merged.save_pretrained(hf_out)
    processor.save_pretrained(hf_out)
    subprocess.run(
        [
            "ct2-transformers-converter",
            "--model", hf_out,
            "--quantization", "int8",
            "--output_dir", ct2_out,
        ],
        check=True,
    )
    print(f"\nExported CT2 model to: {ct2_out}", flush=True)


if __name__ == "__main__":
    main()
