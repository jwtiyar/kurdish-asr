"""Compare razhan/whisper-small-ckb (original) with the fine-tuned model.

Default: WER on the same 500 held-out clips used during training.
  - razhan/whisper-small-ckb via transformers, same generation settings as training
  - the fine-tuned model via faster-whisper, if a ct2-ckb/ folder is attached
    (Kaggle input dataset, /content/ct2-ckb, or ./ct2-ckb)

Single clip:  python compare_models.py --file path/to/clip.wav

Setup:
  Kaggle: Settings -> GPU T4 x1, Internet On; Add-ons -> Secrets -> attach MDC_API_KEY
  Colab:  Runtime -> GPU; Secrets (key icon) -> MDC_API_KEY
  pip install datacollective jiwer faster-whisper "av<19" "transformers<5"

For a quick same-clip check (no WER, no dataset), the private Kaggle notebook
https://www.kaggle.com/code/jwtiyarnariman/same-voice-compare does the same
with both models already wired up; upload a clip and Run All.
"""

import argparse
import glob
import os
import re
import sys
import time

import jiwer
import numpy as np
import pandas as pd
import torch

BASE_MODEL = "razhan/whisper-small-ckb"
DATASET_ID = "cmxnw6w8100e106mn1gyvz32j"  # Common Voice 28.0 Central Kurdish
SAMPLE_RATE = 16000
SEED = 42
DEV_SPEAKER_FRACTION = 0.05
DEV_EVAL_SAMPLES = 500
TRAIN_WER = 20.36  # fine-tuned model on these 500 clips, measured during training
BEAM_SIZE = 5


try:
    from kurdish_text import normalize_for_eval as normalize
except ImportError:
    def normalize(text: str) -> str:
        text = text.replace("\u06be", "\u0647")  # ھ -> ه
        text = text.replace("\u064a", "\u06cc")  # ي -> ی
        text = text.replace("\u0643", "\u06a9")  # ك -> ک
        text = text.replace("\u0640", "")  # tatweel
        text = re.sub(r"[\u064b-\u0652]", "", text)  # Arabic diacritics
        return " ".join(text.split())


# ------------------------------------------------------------------- data
def find_dataset_root(start: str):
    """Folder holding validated.tsv and clips/, at start or one/two levels down."""
    for d in [start, *glob.glob(f"{start}/*"), *glob.glob(f"{start}/*/*")]:
        if os.path.isfile(f"{d}/validated.tsv") and os.path.isdir(f"{d}/clips"):
            return d
    return None


def get_data_dir(explicit=None) -> str:
    candidates = [explicit] if explicit else []
    candidates += [
        "/kaggle/input/whisper-central-kurdish-cv28",
        "/kaggle/temp/cv28",
        "/content/cv28",
        "cv28",
        "data",
    ]
    for base in candidates:
        if base and os.path.isdir(base):
            root = find_dataset_root(base)
            if root:
                return root
    for base in glob.glob("/kaggle/input/*"):
        root = find_dataset_root(base)
        if root:
            return root

    if not os.environ.get("MDC_API_KEY"):
        try:
            from kaggle_secrets import UserSecretsClient

            os.environ["MDC_API_KEY"] = UserSecretsClient().get_secret("MDC_API_KEY")
        except Exception:
            pass
    if not os.environ.get("MDC_API_KEY"):
        sys.exit(
            "No dataset found and MDC_API_KEY is not set. "
            "Attach the secret, or pass --data-dir with validated.tsv + clips/."
        )

    from datacollective import download_dataset

    dest = (
        "/kaggle/temp"
        if os.path.isdir("/kaggle")
        else ("/content" if os.path.isdir("/content") else ".")
    )
    os.makedirs(dest, exist_ok=True)
    print("downloading Common Voice 28.0 Central Kurdish from Mozilla ...", flush=True)
    path = str(download_dataset(DATASET_ID, download_directory=dest, extract=True))
    root = find_dataset_root(path)
    if not root:
        sys.exit(f"Downloaded to {path}, but no validated.tsv + clips/ found there.")
    return root


def load_dev(data_dir: str, limit: int = DEV_EVAL_SAMPLES) -> pd.DataFrame:
    df = pd.read_csv(
        f"{data_dir}/validated.tsv", sep="\t", quoting=3, dtype=str
    ).dropna(subset=["path", "sentence", "client_id"])
    df["audio"] = data_dir + "/clips/" + df["path"]

    # Same speaker split as train_ckb.py, so these are the training dev clips.
    speakers = sorted(df["client_id"].unique())
    rng = np.random.default_rng(SEED)
    rng.shuffle(speakers)
    n_dev = max(1, int(len(speakers) * DEV_SPEAKER_FRACTION))
    dev = set(speakers[:n_dev])
    dev_df = df[df["client_id"].isin(dev)].reset_index(drop=True)
    return dev_df.head(min(limit, len(dev_df))).reset_index(drop=True)


def decode(path: str) -> np.ndarray:
    from faster_whisper.audio import decode_audio

    return decode_audio(path, sampling_rate=SAMPLE_RATE)


# ----------------------------------------------------------------- razhan
def load_razhan():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(
        BASE_MODEL, language="fa", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model = model.to(
        device=device, dtype=torch.float16 if device == "cuda" else torch.float32
    ).eval()
    model.generation_config.language = "fa"  # Whisper has no Kurdish token
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    return model, processor, device


def razhan_transcribe(model, processor, device, audios, batch_size=4, max_length=225):
    dtype = next(model.parameters()).dtype
    texts = []
    for start in range(0, len(audios), batch_size):
        chunk = audios[start : start + batch_size]
        feats = processor.feature_extractor(
            chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device=device, dtype=dtype)
        with torch.no_grad():
            ids = model.generate(feats, max_length=max_length)
        texts.extend(processor.tokenizer.batch_decode(ids, skip_special_tokens=True))
    return [t.strip() for t in texts]


def eval_razhan(dev_df, batch_size=4):
    model, processor, device = load_razhan()
    audios = [decode(p) for p in dev_df.audio]
    preds = []
    started = time.time()
    for start in range(0, len(audios), batch_size):
        preds.extend(
            razhan_transcribe(
                model, processor, device, audios[start : start + batch_size], batch_size
            )
        )
        done = min(start + batch_size, len(audios))
        print(f"  razhan {done}/{len(audios)}  ({time.time() - started:.0f}s)", flush=True)
    return preds


# ------------------------------------------------------------ fine-tuned
def find_ct2(explicit=None):
    if explicit:
        return explicit if os.path.isfile(f"{explicit}/model.bin") else None
    candidates = ["./ct2-ckb", "/content/ct2-ckb", "/kaggle/working/ct2-ckb"]
    candidates += glob.glob("/kaggle/input/*/ct2-ckb")
    candidates += glob.glob("/kaggle/input/*/*/ct2-ckb")
    candidates += glob.glob("/content/*/ct2-ckb")
    for c in candidates:
        if os.path.isfile(f"{c}/model.bin"):
            return c
    for root in glob.glob("/kaggle/input/*") + glob.glob("/content/*"):
        if os.path.isfile(f"{root}/model.bin") and os.path.isfile(f"{root}/vocabulary.json"):
            return root
    for model_bin in glob.glob("/kaggle/input/**/model.bin", recursive=True):
        folder = os.path.dirname(model_bin)
        if os.path.isfile(os.path.join(folder, "vocabulary.json")):
            return folder
    return None


class CT2Model:
    """Fine-tuned CT2 model with the same settings as dictate_gui.py."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = self._load(self.device)
        except Exception as exc:
            if self.device != "cuda":
                raise
            print("  CTranslate2 CUDA unavailable, using CPU:", exc, flush=True)
            self.device = "cpu"
            self.model = self._load("cpu")

    def _load(self, device):
        from faster_whisper import WhisperModel

        if device == "cuda":
            return WhisperModel(self.model_dir, device="cuda", compute_type="float16")
        return WhisperModel(
            self.model_dir,
            device="cpu",
            compute_type="int8",
            cpu_threads=os.cpu_count() or 4,
        )

    def _run(self, audio):
        segments, _ = self.model.transcribe(
            audio,
            language="fa",
            beam_size=BEAM_SIZE,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    def transcribe(self, audio):
        try:
            return self._run(audio)
        except Exception as exc:
            if self.device != "cuda":
                raise
            print("  CUDA transcription failed, switching to CPU:", exc, flush=True)
            self.device = "cpu"
            self.model = self._load("cpu")
            return self._run(audio)


def eval_ct2(ct2_dir, dev_df):
    engine = CT2Model(ct2_dir)
    preds = []
    started = time.time()
    for i, path in enumerate(dev_df.audio):
        preds.append(engine.transcribe(decode(path)))
        if (i + 1) % 25 == 0 or i + 1 == len(dev_df):
            print(f"  fine-tuned {i + 1}/{len(dev_df)}  ({time.time() - started:.0f}s)", flush=True)
    return preds


# ------------------------------------------------------------------ modes
def compare_file(path: str, ct2_dir=None):
    audio = decode(path)
    print(f"audio: {path} ({len(audio) / SAMPLE_RATE:.1f}s)")
    model, processor, device = load_razhan()
    razhan_text = razhan_transcribe(model, processor, device, [audio], batch_size=1)[0]
    print("razhan:     ", razhan_text)
    found = find_ct2(ct2_dir)
    if found:
        print("fine-tuned: ", CT2Model(found).transcribe(audio))
    else:
        print("fine-tuned:  (ct2-ckb/ not found; attach it or pass --ct2-dir)")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--file", help="transcribe one audio file with both models")
    parser.add_argument("--data-dir", help="folder with validated.tsv and clips/")
    parser.add_argument("--ct2-dir", help="folder with the fine-tuned CT2 model")
    parser.add_argument("--samples", type=int, default=DEV_EVAL_SAMPLES)
    parser.add_argument("--show", type=int, default=5, help="example transcripts to print")
    parser.add_argument("--batch-size", type=int, default=4, help="razhan generation batch")
    args = parser.parse_args()

    if args.file:
        compare_file(args.file, args.ct2_dir)
        return

    data_dir = get_data_dir(args.data_dir)
    dev_df = load_dev(data_dir, args.samples)
    print(f"dev clips: {len(dev_df)}  ({data_dir})", flush=True)

    print(f"loading {BASE_MODEL} ...", flush=True)
    razhan_preds = eval_razhan(dev_df, args.batch_size)
    refs = [normalize(s) for s in dev_df.sentence]
    razhan_norm = [normalize(p) for p in razhan_preds]
    razhan_wer = 100 * jiwer.wer(refs, razhan_norm)
    razhan_cer = 100 * jiwer.cer(refs, razhan_norm)
    print(f"\nrazhan/whisper-small-ckb WER: {razhan_wer:.2f}%  CER: {razhan_cer:.2f}%", flush=True)

    ct2_dir = find_ct2(args.ct2_dir)
    ours_preds = None
    ours_wer = None
    ours_cer = None
    if ct2_dir:
        print(f"\nfine-tuned CT2 model: {ct2_dir}", flush=True)
        ours_preds = eval_ct2(ct2_dir, dev_df)
        ours_norm = [normalize(p) for p in ours_preds]
        ours_wer = 100 * jiwer.wer(refs, ours_norm)
        ours_cer = 100 * jiwer.cer(refs, ours_norm)
        print(
            f"fine-tuned WER (app settings): {ours_wer:.2f}%  CER: {ours_cer:.2f}%",
            flush=True,
        )
    else:
        print(
            "fine-tuned ct2-ckb/ not attached; training eval WER was "
            f"{TRAIN_WER:.2f}% on the same 500 clips",
            flush=True,
        )

    print("\n--- summary (lower is better) ---")
    print(f"razhan base (this run)  : WER {razhan_wer:.2f}%  | CER {razhan_cer:.2f}%")
    if ours_wer is not None:
        print(
            f"fine-tuned (this run)   : WER {ours_wer:.2f}%  | CER {ours_cer:.2f}%  "
            f"(beam={BEAM_SIZE}, no hotwords)"
        )
        print(
            f"change vs razhan (run)  : WER {razhan_wer - ours_wer:+.2f} pts | "
            f"CER {razhan_cer - ours_cer:+.2f} pts (positive = ours better)"
        )
    if args.samples == DEV_EVAL_SAMPLES:
        print(f"fine-tuned (training)   : WER {TRAIN_WER:.2f}%")
        print(f"change vs razhan (train): WER {razhan_wer - TRAIN_WER:+.2f} pts")

    for i in range(min(args.show, len(dev_df))):
        print(f"\n[{i}] REF:    {dev_df.sentence[i]}")
        print(f"    razhan: {razhan_preds[i]}")
        if ours_preds is not None:
            print(f"    ours:   {ours_preds[i]}")


if __name__ == "__main__":
    main()
