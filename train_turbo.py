"""LoRA fine-tune Whisper large-v3-turbo for Central Kurdish (ckb) on Common Voice 28.

Base model: openai/whisper-large-v3-turbo (809M params, 32 enc / 4 dec, 128 mel bins).
No vocabulary surgery; language forced to "fa", task "transcribe".
Designed for Kaggle T4 (1x) or T4 x2 (`accelerate launch --num_processes 2`).

Kaggle setup:
  1. Settings -> Accelerator: GPU T4 x2 (or GPU T4), Internet: On
  2. Add-ons -> Secrets: MDC_API_KEY (Mozilla Data Collective API key)
  3. pip install -U datacollective transformers datasets accelerate peft jiwer ctranslate2
  4. python train_turbo.py --prepare-only
  5. accelerate launch --num_processes 2 --mixed_precision fp16 --dynamo_backend no train_turbo.py
     (or `python train_turbo.py` on a single T4)
"""

import argparse
import glob
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# With 2 visible T4s, plain `python` causes Trainer to wrap in nn.DataParallel,
# which breaks fp16 autocast. Pin to GPU 0 unless launched via accelerate/torchrun
# or explicitly configured by the caller.
if "LOCAL_RANK" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import jiwer
import numpy as np
import pandas as pd
import torch
from datasets import Audio, Dataset, Features, Value
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

INPUT_DIR = "/kaggle/input/whisper-central-kurdish-cv28"
SCRATCH_DIR = "/kaggle/temp/cv28"
DATASET_ID = "cmxnw6w8100e106mn1gyvz32j"  # CV 28.0 Central Kurdish
WORK_DIR = "/kaggle/working"
BASE_MODEL = "openai/whisper-large-v3-turbo"
MODEL_SLUG = "whisper-large-v3-turbo-ckb"
SAMPLE_RATE = 16000
DEV_SPEAKER_FRACTION = 0.05
DEV_EVAL_SAMPLES = 500
SEED = 42


# ------------------------------------------------------------ kurdish text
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
        text = text.replace("\u064a", "\u06cc")  # ي -> ی
        text = text.replace("\u0643", "\u06a9")  # ك -> ک
        text = text.replace("\u0640", "")        # tatweel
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


# -------------------------------------------------------------------- data
def _scan_cv28_root(roots: List[str]) -> Optional[str]:
    """Search candidate roots up to 3 levels deep for validated.tsv + clips/."""
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        candidates = [
            root,
            *glob.glob(f"{root}/*"),
            *glob.glob(f"{root}/*/*"),
            *glob.glob(f"{root}/*/*/*"),
        ]
        for d in candidates:
            if os.path.isfile(f"{d}/validated.tsv") and os.path.isdir(f"{d}/clips"):
                return d
    return None


def _scan_cv28_zip(roots: List[str]) -> Optional[str]:
    """Return a directory holding validated.tsv + clips.zip if present."""
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        candidates = [
            root,
            *glob.glob(f"{root}/*"),
            *glob.glob(f"{root}/*/*"),
            *glob.glob(f"{root}/*/*/*"),
        ]
        for d in candidates:
            if os.path.isfile(f"{d}/validated.tsv") and os.path.isfile(f"{d}/clips.zip"):
                return d
    return None


def prepare_data(data_dir: Optional[str] = None) -> str:
    """Return a directory holding validated.tsv and clips/ side by side.

    Scans existing locations before downloading so DDP workers never race.
    """
    roots = [
        data_dir,
        INPUT_DIR,
        "/kaggle/temp",
        "/content/cv28",
    ]
    found = _scan_cv28_root([r for r in roots if r])
    if found:
        return found

    zipped = _scan_cv28_zip([r for r in roots if r])
    if zipped:
        os.makedirs(SCRATCH_DIR, exist_ok=True)
        if not os.path.isdir(f"{SCRATCH_DIR}/clips"):
            print(f"unzipping {zipped}/clips.zip -> {SCRATCH_DIR} ...", flush=True)
            subprocess.run(
                ["unzip", "-q", f"{zipped}/clips.zip", "-d", SCRATCH_DIR], check=True
            )
        tsv = f"{SCRATCH_DIR}/validated.tsv"
        if not os.path.exists(tsv):
            shutil.copy(f"{zipped}/validated.tsv", tsv)
        return SCRATCH_DIR

    if not os.environ.get("MDC_API_KEY"):
        from kaggle_secrets import UserSecretsClient

        os.environ["MDC_API_KEY"] = UserSecretsClient().get_secret("MDC_API_KEY")

    from datacollective import download_dataset

    dl_dir = "/kaggle/temp" if os.path.isdir("/kaggle") else "/content/cv28"
    os.makedirs(dl_dir, exist_ok=True)
    print("downloading CV28 from Mozilla Data Collective ...", flush=True)
    extracted = str(
        download_dataset(DATASET_ID, download_directory=dl_dir, extract=True)
    )
    found = _scan_cv28_root([extracted, dl_dir])
    if found:
        return found

    zipped = _scan_cv28_zip([extracted, dl_dir])
    if zipped:
        os.makedirs(SCRATCH_DIR, exist_ok=True)
        if not os.path.isdir(f"{SCRATCH_DIR}/clips"):
            print(f"unzipping {zipped}/clips.zip -> {SCRATCH_DIR} ...", flush=True)
            subprocess.run(
                ["unzip", "-q", f"{zipped}/clips.zip", "-d", SCRATCH_DIR], check=True
            )
        tsv = f"{SCRATCH_DIR}/validated.tsv"
        if not os.path.exists(tsv):
            shutil.copy(f"{zipped}/validated.tsv", tsv)
        return SCRATCH_DIR

    raise FileNotFoundError(
        f"Could not find validated.tsv and clips/ under {extracted} or {dl_dir}"
    )


def load_frames(data_dir: str):
    df = pd.read_csv(
        f"{data_dir}/validated.tsv", sep="\t", quoting=3, dtype=str
    ).dropna(subset=["path", "sentence", "client_id"])
    df["audio"] = data_dir + "/clips/" + df["path"]

    # Same speaker-disjoint split as train_ckb.py for apples-to-apples dev WER/CER.
    speakers = sorted(df["client_id"].unique())
    rng = np.random.default_rng(SEED)
    rng.shuffle(speakers)
    n_dev = max(1, int(len(speakers) * DEV_SPEAKER_FRACTION))
    dev = set(speakers[:n_dev])

    train_df = df[~df["client_id"].isin(dev)].reset_index(drop=True)
    dev_df = df[df["client_id"].isin(dev)].reset_index(drop=True)

    # Filter Arabic-keyboard ه-for-ە rows BEFORE normalizing training labels;
    # keep dev_df raw so WER/CER stay comparable across runs.
    corrupted = train_df["sentence"].map(is_arabic_keyboard_corrupted)
    n_dropped = int(corrupted.sum())
    if n_dropped:
        pct = 100.0 * n_dropped / len(train_df)
        print(f"dropped {n_dropped} Arabic-keyboard train clips ({pct:.2f}%)", flush=True)
        train_df = train_df[~corrupted].reset_index(drop=True)
    train_df["sentence"] = train_df["sentence"].map(normalize_kurdish)

    print(
        f"train: {len(train_df)} clips, {train_df.client_id.nunique()} speakers",
        flush=True,
    )
    print(
        f"dev:   {len(dev_df)} clips, {dev_df.client_id.nunique()} speakers",
        flush=True,
    )
    return train_df, dev_df


def to_dataset(frame: pd.DataFrame) -> Dataset:
    features = Features(
        {"audio": Audio(sampling_rate=SAMPLE_RATE), "sentence": Value("string")}
    )
    return Dataset.from_dict(
        {"audio": frame.audio.tolist(), "sentence": frame.sentence.tolist()},
        features=features,
    )


# ---------------------------------------------------------------- collator
@dataclass
class WhisperCollator:
    """Mel + tokenize per batch. Keeps features out of the arrow cache."""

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


# ----------------------------------------------------------------- metrics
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


# ------------------------------------------------------------- wall clock
class TimeBudgetCallback(TrainerCallback):
    """Stop DDP/single-GPU training cleanly before Kaggle's 12 h hard cap."""

    def __init__(self, max_hours: float):
        self.max_seconds = max_hours * 3600.0
        self.start = time.monotonic()
        self.stopped_early = False

    def on_step_end(self, args, state, control, **kwargs):
        if self.max_seconds <= 0:
            return control

        dist_ready = torch.distributed.is_available() and torch.distributed.is_initialized()
        is_rank0 = (not dist_ready) or (torch.distributed.get_rank() == 0)

        should_stop = 0
        if is_rank0 and (time.monotonic() - self.start) >= self.max_seconds:
            should_stop = 1

        if dist_ready:
            backend = torch.distributed.get_backend()
            if backend == "nccl" and torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                device = torch.device("cpu")
            flag = torch.tensor([should_stop], dtype=torch.int32, device=device)
            torch.distributed.broadcast(flag, src=0)
            should_stop = int(flag.item())

        if should_stop:
            self.stopped_early = True
            control.should_save = True
            control.should_training_stop = True
            if is_rank0:
                elapsed_h = (time.monotonic() - self.start) / 3600.0
                print(
                    f"[TimeBudgetCallback] elapsed {elapsed_h:.2f} h >= budget "
                    f"({self.max_seconds / 3600.0:.2f} h); saving checkpoint and stopping at step {state.global_step}.",
                    flush=True,
                )
        return control


# ------------------------------------------------------------------ export
def _ensure_tokenizer_json(merged_dir: str, base_model: str) -> None:
    """Guarantee tokenizer.json exists in merged_dir without overwriting processor config."""
    dst = os.path.join(merged_dir, "tokenizer.json")
    if os.path.isfile(dst):
        return
    with tempfile.TemporaryDirectory() as tmp_dir:
        fast_tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        fast_tok.save_pretrained(tmp_dir)
        src = os.path.join(tmp_dir, "tokenizer.json")
        if not os.path.isfile(src):
            raise FileNotFoundError(
                f"AutoTokenizer for {base_model} did not write tokenizer.json"
            )
        shutil.copy2(src, dst)


def _export_models(
    unwrapped_model,
    processor,
    base_model: str,
    work_dir: str,
) -> Dict[str, str]:
    lora_dir = os.path.join(work_dir, f"{MODEL_SLUG}-lora")
    merged_dir = os.path.join(work_dir, MODEL_SLUG)
    ct2_dir = os.path.join(work_dir, f"{MODEL_SLUG}-ct2")

    unwrapped_model.save_pretrained(lora_dir)
    processor.save_pretrained(lora_dir)
    print("saved LoRA adapter:", lora_dir, flush=True)

    merged = unwrapped_model.merge_and_unload()
    merged.config.use_cache = True
    merged.generation_config.language = "fa"
    merged.generation_config.task = "transcribe"
    merged.generation_config.forced_decoder_ids = None
    merged.generation_config.use_cache = True
    merged = merged.to(torch.float16)

    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    _ensure_tokenizer_json(merged_dir, base_model)
    print("saved merged HF model:", merged_dir, flush=True)

    subprocess.run(
        [
            "ct2-transformers-converter",
            "--model",
            merged_dir,
            "--quantization",
            "int8",
            "--copy_files",
            "tokenizer.json",
            "preprocessor_config.json",
            "--force",
            "--output_dir",
            ct2_dir,
        ],
        check=True,
    )

    for required in ("model.bin", "tokenizer.json", "preprocessor_config.json"):
        path = os.path.join(ct2_dir, required)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CT2 export missing required file: {path}")

    if getattr(merged.config, "num_mel_bins", None) == 128:
        preproc_path = os.path.join(ct2_dir, "preprocessor_config.json")
        with open(preproc_path, "r", encoding="utf-8") as f:
            preproc = json.load(f)
        feat_size = preproc.get("feature_size")
        if feat_size != 128:
            raise ValueError(
                f"Expected feature_size=128 in {preproc_path}, got {feat_size!r}"
            )

    print("saved CT2 int8 model:", ct2_dir, flush=True)
    return {"lora_dir": lora_dir, "merged_dir": merged_dir, "ct2_dir": ct2_dir}


# ------------------------------------------------------------------- train
def parse_args():
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune Whisper large-v3-turbo on Central Kurdish CV28."
    )
    parser.add_argument(
        "--base-model",
        default=BASE_MODEL,
        help="HF model ID or local checkpoint directory",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="optional directory containing validated.tsv and clips/",
    )
    parser.add_argument(
        "--work-dir",
        default=WORK_DIR,
        help="directory for checkpoints, run_state.json, and exported models",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=0,
        help="gradient accumulation steps (0 = auto for effective batch size 16)",
    )
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument(
        "--lora-targets",
        default="q_proj,k_proj,v_proj,out_proj,fc1,fc2",
        help="comma-separated LoRA target module names",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=1500,
        help="save mid-epoch checkpoint every N steps",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=10.5,
        help="stop and save cleanly after this many wall-clock hours",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume-checkpoint",
        default=None,
        help="resume an interrupted mid-epoch Trainer checkpoint directory",
    )
    resume_group.add_argument(
        "--resume-adapter",
        default=None,
        help="warm-start a new epoch from a saved LoRA adapter directory",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="download/extract CV28 and pre-cache base HF model/processor, then exit",
    )
    return parser.parse_args()


def main():
    cli_args = parse_args()

    if cli_args.prepare_only:
        data_dir = prepare_data(cli_args.data_dir)
        print("CV28 ready at:", data_dir, flush=True)
        WhisperProcessor.from_pretrained(
            cli_args.base_model, language="fa", task="transcribe"
        )
        AutoTokenizer.from_pretrained(cli_args.base_model, use_fast=True)
        WhisperForConditionalGeneration.from_pretrained(
            cli_args.base_model, torch_dtype=torch.float32
        )
        print("HF model/processor cached:", cli_args.base_model, flush=True)
        return

    work_dir = cli_args.work_dir
    ckpt_dir = os.path.join(work_dir, "ckpt")
    os.makedirs(work_dir, exist_ok=True)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    grad_accum = (
        cli_args.grad_accum
        if cli_args.grad_accum > 0
        else max(1, 16 // max(1, cli_args.batch_size * world_size))
    )
    num_workers = min(4, max(2, (os.cpu_count() or 2) // max(1, world_size)))

    data_dir = prepare_data(cli_args.data_dir)
    train_df, dev_df = load_frames(data_dir)
    train_ds = to_dataset(train_df)
    dev_ds = to_dataset(dev_df).select(range(min(DEV_EVAL_SAMPLES, len(dev_df))))

    processor = WhisperProcessor.from_pretrained(
        cli_args.base_model, language="fa", task="transcribe"
    )
    collator = WhisperCollator(processor)

    # Load frozen base weights in fp32 + fp16 AMP (~8.6 GB VRAM on T4 at bs=8
    # with gradient checkpointing); avoids mixed-dtype bugs in generate/merge/AMP.
    model = WhisperForConditionalGeneration.from_pretrained(
        cli_args.base_model, torch_dtype=torch.float32
    )
    model.generation_config.language = "fa"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.use_cache = True
    model.config.use_cache = False  # required with gradient checkpointing
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05

    # get_input_embeddings() only hooks decoder embeddings, not frozen encoder conv1.
    model.enable_input_require_grads()

    def _conv1_require_grad_hook(_module, _inputs, output):
        if (
            torch.is_grad_enabled()
            and isinstance(output, torch.Tensor)
            and not output.requires_grad
        ):
            output.requires_grad_(True)
        return output

    conv1_hook = model.model.encoder.conv1.register_forward_hook(
        _conv1_require_grad_hook
    )

    lora_targets = [t.strip() for t in cli_args.lora_targets.split(",") if t.strip()]
    resume_arg: Optional[str] = None
    effective_lora_r = cli_args.lora_r

    if cli_args.resume_checkpoint:
        adapter_cfg_path = os.path.join(cli_args.resume_checkpoint, "adapter_config.json")
        if os.path.isfile(adapter_cfg_path):
            lora_cfg = LoraConfig.from_pretrained(cli_args.resume_checkpoint)
            effective_lora_r = int(lora_cfg.r)
        else:
            lora_cfg = LoraConfig(
                r=cli_args.lora_r,
                lora_alpha=cli_args.lora_r * 2,
                lora_dropout=0.05,
                target_modules=lora_targets,
            )
        model = get_peft_model(model, lora_cfg)
        resume_arg = cli_args.resume_checkpoint
        print(f"Resuming Trainer checkpoint: {resume_arg}", flush=True)
    elif cli_args.resume_adapter:
        model = PeftModel.from_pretrained(
            model, cli_args.resume_adapter, is_trainable=True
        )
        effective_lora_r = int(model.peft_config["default"].r)
        print(f"Warm-starting from LoRA adapter: {cli_args.resume_adapter}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=cli_args.lora_r,
            lora_alpha=cli_args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=lora_targets,
        )
        model = get_peft_model(model, lora_cfg)

    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
    assert all(
        p.dtype == torch.float32 for p in model.parameters() if p.requires_grad
    ), "All trainable LoRA parameters must be float32 for fp16 AMP GradScaler"

    if int(os.environ.get("RANK", "0")) == 0:
        model.print_trainable_parameters()
        print(
            f"world_size={world_size} batch_size={cli_args.batch_size} "
            f"grad_accum={grad_accum} effective_batch={cli_args.batch_size * grad_accum * world_size} "
            f"num_workers={num_workers} lr={cli_args.lr}",
            flush=True,
        )

    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_kw = "eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"
    eval_strategy = "epoch" if cli_args.epochs > 1 else "no"

    train_args = Seq2SeqTrainingArguments(
        output_dir=ckpt_dir,
        per_device_train_batch_size=cli_args.batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=grad_accum,
        learning_rate=cli_args.lr,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        warmup_steps=cli_args.warmup_steps,
        num_train_epochs=cli_args.epochs,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        fp16=True,
        predict_with_generate=True,
        generation_max_length=225,
        save_strategy="steps",
        save_steps=cli_args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=False,
        logging_steps=50,
        dataloader_num_workers=num_workers,
        remove_unused_columns=False,
        report_to="none",
        seed=SEED,
        **{eval_kw: eval_strategy},
    )

    time_budget_cb = TimeBudgetCallback(cli_args.max_hours)
    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
        callbacks=[time_budget_cb],
    )

    trainer.train(resume_from_checkpoint=resume_arg)
    completed = not time_budget_cb.stopped_early

    # Run evaluation on ALL ranks to avoid DDP gather deadlocks.
    eval_wer: Optional[float] = None
    eval_cer: Optional[float] = None
    if cli_args.epochs == 1 or time_budget_cb.stopped_early:
        metrics = trainer.evaluate()
        eval_wer = metrics.get("eval_wer")
        eval_cer = metrics.get("eval_cer")
    else:
        for entry in reversed(trainer.state.log_history):
            if "eval_wer" in entry:
                eval_wer = entry.get("eval_wer")
                eval_cer = entry.get("eval_cer")
                break
        if eval_wer is None:
            metrics = trainer.evaluate()
            eval_wer = metrics.get("eval_wer")
            eval_cer = metrics.get("eval_cer")

    trainer.accelerator.wait_for_everyone()
    conv1_hook.remove()

    if trainer.is_world_process_zero():
        print(f"completed={completed} dev WER={eval_wer} dev CER={eval_cer}", flush=True)
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        _export_models(
            unwrapped_model=unwrapped,
            processor=processor,
            base_model=cli_args.base_model,
            work_dir=work_dir,
        )

        state = {
            "completed": completed,
            "epoch": float(trainer.state.epoch)
            if trainer.state.epoch is not None
            else None,
            "global_step": int(trainer.state.global_step),
            "max_steps": int(trainer.state.max_steps),
            "eval_wer": float(eval_wer) if eval_wer is not None else None,
            "eval_cer": float(eval_cer) if eval_cer is not None else None,
            "base_model": cli_args.base_model,
            "lora_r": effective_lora_r,
            "lr": float(cli_args.lr),
        }
        state_path = os.path.join(work_dir, "run_state.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        print("saved run_state.json:", state_path, flush=True)

        if completed and os.path.isdir(ckpt_dir):
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            print("cleaned up completed checkpoints:", ckpt_dir, flush=True)


if __name__ == "__main__":
    main()
