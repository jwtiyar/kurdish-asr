"""Fine-tune Whisper-small for Central Kurdish (ckb) on Common Voice 28.

Warm start: razhan/whisper-small-ckb (already speaks Sorani, CV15).
Runs on one Kaggle T4. No vocab changes, language forced to "fa".

Kaggle setup:
  1. Settings -> Accelerator: GPU T4 x2, Internet: On
  2. Add-ons -> Secrets: MDC_API_KEY (Mozilla Data Collective API key)
  3. pip install -U datacollective transformers datasets accelerate evaluate jiwer ctranslate2
  4. python train_ckb.py
"""

import argparse
import glob
import inspect
import os
import re
import shutil
import subprocess

# With 2 visible T4s Trainer wraps the model in nn.DataParallel, which runs each
# replica in a thread where fp16 autocast is off -> fp32 inputs hit fp16 weights.
# One GPU avoids it; both need `accelerate launch --num_processes 2`.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import jiwer
import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass
from typing import Any, Dict, List

from datasets import Audio, Dataset, Features, Value
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

INPUT_DIR = "/kaggle/input/whisper-central-kurdish-cv28"   # what you uploaded
SCRATCH_DIR = "/kaggle/temp/cv28"                  # unzipped copy, if needed
DATASET_ID = "cmxnw6w8100e106mn1gyvz32j"           # CV 28.0 Central Kurdish
# https://mozilladatacollective.com/datasets/cmxnw6w8100e106mn1gyvz32j
WORK_DIR = "/kaggle/working"
BASE_MODEL = "razhan/whisper-small-ckb"
OUT_DIR = f"{WORK_DIR}/whisper-small-ckb"
SAMPLE_RATE = 16000
DEV_SPEAKER_FRACTION = 0.05
DEV_EVAL_SAMPLES = 500      # full dev generation every epoch is too slow
SEED = 42


def prepare_data() -> str:
    """Return a directory holding validated.tsv and clips/ side by side.

    Uses the uploaded Kaggle dataset if present, otherwise downloads the
    archive straight from Mozilla (no upload needed). Needs MDC_API_KEY.
    """
    global INPUT_DIR
    if not os.path.isdir(INPUT_DIR):
        if not os.environ.get("MDC_API_KEY"):
            # On Kaggle the key lives in Add-ons -> Secrets, not the env.
            from kaggle_secrets import UserSecretsClient

            os.environ["MDC_API_KEY"] = UserSecretsClient().get_secret("MDC_API_KEY")

        from datacollective import download_dataset

        dl_dir = "/kaggle/temp" if os.path.isdir("/kaggle") else "/content/cv28"
        os.makedirs(dl_dir, exist_ok=True)
        print("downloading from Mozilla Data Collective ...", flush=True)
        INPUT_DIR = str(
            download_dataset(
                DATASET_ID, download_directory=dl_dir, extract=True
            )
        )

    # The archive may nest the real root one or two levels down.
    for d in [INPUT_DIR, *glob.glob(f"{INPUT_DIR}/*"), *glob.glob(f"{INPUT_DIR}/*/*")]:
        if os.path.isfile(f"{d}/validated.tsv") and os.path.isdir(f"{d}/clips"):
            return d

    os.makedirs(SCRATCH_DIR, exist_ok=True)
    if not os.path.isdir(f"{SCRATCH_DIR}/clips"):
        print("unzipping clips.zip ...")
        subprocess.run(
            ["unzip", "-q", f"{INPUT_DIR}/clips.zip", "-d", SCRATCH_DIR], check=True
        )
    tsv = f"{SCRATCH_DIR}/validated.tsv"
    if not os.path.exists(tsv):
        shutil.copy(f"{INPUT_DIR}/validated.tsv", tsv)
    return SCRATCH_DIR


# ---------------------------------------------------------------- data
def load_frames(data_dir):
    df = pd.read_csv(
        f"{data_dir}/validated.tsv", sep="\t", quoting=3, dtype=str
    ).dropna(subset=["path", "sentence", "client_id"])
    df["audio"] = data_dir + "/clips/" + df["path"]

    # Split by speaker, not randomly: same voice must never be in both sides.
    speakers = sorted(df["client_id"].unique())
    rng = np.random.default_rng(SEED)
    rng.shuffle(speakers)
    n_dev = max(1, int(len(speakers) * DEV_SPEAKER_FRACTION))
    dev = set(speakers[:n_dev])

    train_df = df[~df["client_id"].isin(dev)].reset_index(drop=True)
    dev_df = df[df["client_id"].isin(dev)].reset_index(drop=True)

    # Filter Arabic-keyboard ه-for-ە rows BEFORE normalizing training labels;
    # keep dev_df raw so WER stays comparable across runs.
    corrupted = train_df["sentence"].map(is_arabic_keyboard_corrupted)
    n_dropped = int(corrupted.sum())
    if n_dropped:
        pct = 100.0 * n_dropped / len(train_df)
        print(f"dropped {n_dropped} Arabic-keyboard train clips ({pct:.2f}%)")
        train_df = train_df[~corrupted].reset_index(drop=True)
    train_df["sentence"] = train_df["sentence"].map(normalize_kurdish)

    print(f"train: {len(train_df)} clips, {train_df.client_id.nunique()} speakers")
    print(f"dev:   {len(dev_df)} clips, {dev_df.client_id.nunique()} speakers")
    return train_df, dev_df


def to_dataset(frame):
    features = Features(
        {"audio": Audio(sampling_rate=SAMPLE_RATE), "sentence": Value("string")}
    )
    return Dataset.from_dict(
        {"audio": frame.audio.tolist(), "sentence": frame.sentence.tolist()},
        features=features,
    )


# ------------------------------------------------------------- collator
@dataclass
class WhisperCollator:
    """Mel + tokenise per batch. Keeps features out of the arrow cache."""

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
            max_length=448,     # Whisper's decoder limit
        )
        labels = label_batch["input_ids"].masked_fill(
            label_batch.attention_mask.ne(1), -100
        )
        # Whisper's decoder input starts with <|startoftranscript|>; the labels
        # must not repeat it.
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# ------------------------------------------------------------------ wer
try:
    from kurdish_text import (
        is_arabic_keyboard_corrupted,
        normalize_for_eval as normalize,
        normalize_kurdish,
    )
except ImportError:
    _ARABIC_KB_PARTICLES = frozenset({"به", "له", "که"})
    _EDGE_PUNCT = ".,!?;:،؛؟\"'()[]{}«»"
    _WORD_INITIAL_HEH = re.compile(r"(?<!\w)\u0647")
    _PRE_VOWEL_HEH = re.compile(r"\u0647(?=[\u06d5\u0627\u06c6\u0648\u06ce\u06cc])")
    _WORD_FINAL_HEH = re.compile(r"\u0647(?!\w)")

    def _normalize_base(text: str) -> str:
        text = text.replace("\u064a", "\u06cc")   # ي -> ی
        text = text.replace("\u0643", "\u06a9")   # ك -> ک
        text = text.replace("\u0640", "")         # tatweel
        text = re.sub(r"[\u064b-\u0652]", "", text)  # Arabic diacritics
        return " ".join(text.split())

    def normalize(text: str) -> str:
        return _normalize_base(text.replace("\u06be", "\u0647"))

    def normalize_kurdish(text: str) -> str:
        text = _normalize_base(text)
        text = _WORD_INITIAL_HEH.sub("\u06be", text)
        text = _PRE_VOWEL_HEH.sub("\u06be", text)
        text = _WORD_FINAL_HEH.sub("\u06d5", text)
        return text

    def is_arabic_keyboard_corrupted(text: str) -> bool:
        norm = normalize(text)
        words = [w.strip(_EDGE_PUNCT) for w in norm.split()]
        if any(w in _ARABIC_KB_PARTICLES for w in words):
            return True
        return len(words) >= 3 and "\u06d5" not in norm and norm.count("\u0647") >= 2


def make_compute_metrics(processor):
    def compute(pred):
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        preds = processor.tokenizer.batch_decode(
            pred.predictions.tolist(), skip_special_tokens=True
        )
        refs = processor.tokenizer.batch_decode(
            label_ids.tolist(), skip_special_tokens=True
        )
        norm_preds = [normalize(p) for p in preds]
        norm_refs = [normalize(r) for r in refs]
        return {
            "wer": 100 * jiwer.wer(norm_refs, norm_preds),
            "cer": 100 * jiwer.cer(norm_refs, norm_preds),
        }

    return compute


# ---------------------------------------------------------------- train
def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper-small on Central Kurdish CV28.")
    parser.add_argument(
        "--base-model",
        default=BASE_MODEL,
        help="HF model ID or local checkpoint directory to warm-start from",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="number of training epochs (~4.8 h/epoch on one T4)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="learning rate (use 5e-6 when continuing from an already fine-tuned checkpoint)",
    )
    parser.add_argument(
        "--work-dir",
        default=WORK_DIR,
        help="directory for checkpoints and exported models",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="save checkpoint every N steps (useful on Colab for disconnect safety; 0 = per epoch)",
    )
    cli_args = parser.parse_args()

    work_dir = cli_args.work_dir
    out_dir = f"{work_dir}/whisper-small-ckb"
    os.makedirs(work_dir, exist_ok=True)

    data_dir = prepare_data()
    train_df, dev_df = load_frames(data_dir)
    train_ds = to_dataset(train_df)
    dev_ds = to_dataset(dev_df).select(range(min(DEV_EVAL_SAMPLES, len(dev_df))))

    try:
        processor = WhisperProcessor.from_pretrained(
            cli_args.base_model, language="fa", task="transcribe"
        )
    except Exception as exc:
        print(
            f"Processor load from {cli_args.base_model} failed ({exc}); "
            f"falling back to {BASE_MODEL} (tokenizer is unchanged).",
            flush=True,
        )
        processor = WhisperProcessor.from_pretrained(
            BASE_MODEL, language="fa", task="transcribe"
        )
    collator = WhisperCollator(processor)

    # The razhan checkpoint declares torch_dtype float16; AMP needs fp32 weights.
    model = WhisperForConditionalGeneration.from_pretrained(
        cli_args.base_model, torch_dtype=torch.float32
    )
    model.generation_config.language = "fa"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False          # required with gradient checkpointing
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05

    # transformers renamed evaluation_strategy -> eval_strategy; pick whichever
    # this version accepts.
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_kw = "eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"

    use_step_saves = cli_args.save_steps > 0
    save_kwargs = (
        {"save_strategy": "steps", "save_steps": cli_args.save_steps, "load_best_model_at_end": False}
        if use_step_saves
        else {
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": "wer",
            "greater_is_better": False,
        }
    )

    args = Seq2SeqTrainingArguments(
        output_dir=f"{work_dir}/ckpt",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=1,
        learning_rate=cli_args.lr,
        warmup_steps=500,
        num_train_epochs=cli_args.epochs,  # ~4.8 h/epoch on one T4; 3 would miss the 12 h cap
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=True,                      # T4 has no bf16
        predict_with_generate=True,
        generation_max_length=225,
        save_total_limit=2,
        logging_steps=50,
        dataloader_num_workers=min(4, os.cpu_count() or 2),
        remove_unused_columns=False,    # collator reads "audio" and "sentence"
        report_to="none",
        seed=SEED,
        **{eval_kw: "epoch"},
        **save_kwargs,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
    )

    # Resume after a disconnect instead of restarting from zero.
    ckpts = sorted(
        glob.glob(f"{work_dir}/ckpt/checkpoint-*"),
        key=lambda p: int(p.rsplit("-", 1)[-1]),
    )
    trainer.train(resume_from_checkpoint=ckpts[-1] if ckpts else None)

    trainer.save_model(out_dir)
    processor.save_pretrained(out_dir)
    print("saved:", out_dir)
    metrics = trainer.evaluate()
    print("dev WER:", metrics["eval_wer"])
    print("dev CER:", metrics["eval_cer"])

    # Quantised copy for the laptop (~250 MB instead of ~490 MB).
    subprocess.run(
        [
            "ct2-transformers-converter",
            "--model", out_dir,
            "--quantization", "int8",
            "--output_dir", out_dir + "-ct2",
        ],
        check=True,
    )
    print("ct2:", out_dir + "-ct2")


if __name__ == "__main__":
    main()
