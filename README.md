# Central Kurdish ASR — Whisper-small (`ckb`)

Fine-tuning scripts, Sorani text normalization, LoRA adaptation, and benchmarks for **Central Kurdish (Sorani, `ckb`)** speech recognition built on `openai/whisper-small`.

## Pretrained Models

| Format | Repo | Size | Best for |
|---|---|---:|---|
| Hugging Face (`transformers`) + CTranslate2 (`ct2/`) | [`jwtiyar/whisper-small-ckb`](https://huggingface.co/jwtiyar/whisper-small-ckb) | ~922 MB / ~238 MB | Python inference, `faster-whisper`, fine-tuning |
| GGUF (`Q8_0`, standalone) | [`jwtiyar/whisper-small-ckb-gguf`](https://huggingface.co/jwtiyar/whisper-small-ckb-gguf) | ~258 MB | [Hex](https://github.com/anomalyco/hex) and [`transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) |

Whisper has no native Kurdish (`ckb`) language token. Always decode with `language="fa"` and `task="transcribe"`.

## Use the Published Models

### Hex / `transcribe.cpp` (`Q8_0` GGUF)

This GGUF targets `transcribe.cpp` and Hex, not apps expecting legacy `whisper.cpp` `.bin` files.

```bash
hf download jwtiyar/whisper-small-ckb-gguf whisper-small-ckb-Q8_0.gguf --local-dir .
hex model import ./whisper-small-ckb-Q8_0.gguf --name "Sorani Kurdish (Whisper Small)"
hex model use --language fa <imported-model-id>
```

Replace `<imported-model-id>` with the `custom-...` ID printed by `hex model import`.

For direct CLI decoding:

```bash
transcribe-cli --model ./whisper-small-ckb-Q8_0.gguf -l fa --timestamps none sample.wav
```

### `faster-whisper` (CPU `int8`, `ct2/` subfolder)

```python
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel

ct2_dir = snapshot_download(
    repo_id="jwtiyar/whisper-small-ckb",
    allow_patterns="ct2/*",
)
model = WhisperModel(f"{ct2_dir}/ct2", device="cpu", compute_type="int8")
segments, _ = model.transcribe("sample.wav", language="fa", beam_size=5, vad_filter=True)
print(" ".join(s.text.strip() for s in segments))
```

## Notes & Limits

- Trained on public **Mozilla Common Voice 28.0 Central Kurdish** read speech. No private or personal audio is included in the published Hugging Face weights.
- Fine-tuned without timestamp tokens or silence clips. Use VAD (built into Hex dictation; `vad_filter=True` in `faster-whisper`) or `--timestamps none` when transcribing raw files with long silence.
- Output uses formal Sorani Unicode: `ھ` (`U+06BE`) for `/h/`, `ە` (`U+06D5`) for `/æ/`, `ی`/`ک` normalized, tatweel and Arabic diacritics removed.
- Mixed-in English dev terms (`prompt`, `commit`, `API`) are a known weak spot. Decoding keeps `BEAM_SIZE = 5` with no English `hotwords` (hotwords hurt pure Kurdish suffixes such as `دەنگوباست`). `TECH_TERM_REPLACEMENTS` in `kurdish_text.py` maps phonetic Sorani spellings to Latin terms after decoding.
- On this laptop's CPU (`int8`), expect ~2–3 s per 6-second command.

## Train on Kaggle

### 1. Prepare data

`train_ckb.py` downloads **Common Voice 28.0 Central Kurdish** (CC0) directly from Mozilla Data Collective when no uploaded dataset is attached:

1. Copy your API key from https://mozilladatacollective.com/api-reference (Profile → API).
2. On the dataset page, click Download once and accept the terms.
3. In Kaggle, open **Add-ons → Secrets**, add `MDC_API_KEY`, and attach it to the notebook.

If you prefer uploading manually, attach `validated.tsv` and `clips/` (or `clips.zip`, created with `zip -0 -q -r clips.zip clips/`) as a private Dataset at `/kaggle/input/whisper-central-kurdish-cv28/`.

### 2. Run training

Create a Kaggle notebook with **Accelerator: GPU T4 x2** and **Internet: On**, then run:

```bash
pip install -U datacollective transformers datasets accelerate evaluate jiwer ctranslate2
python train_ckb.py
```

Key behavior:

- Warm-starts from `razhan/whisper-small-ckb`. Pass `--base-model <path-or-hf-id> --epochs 1` to resume from an earlier checkpoint.
- Splits 95/5 by `client_id` so speakers never overlap between train and dev.
- Normalizes training labels to formal Sorani (`ھ`/`ە`, `ي`→`ی`, `ك`→`ک`) and drops Arabic-keyboard `ه`-for-`ە` rows from train while keeping dev raw for fair comparison.
- Trains in `fp16` with batch size 16, `lr=1e-5`, SpecAugment, and gradient checkpointing.
- Saves a checkpoint each epoch and writes `/kaggle/working/whisper-small-ckb` and `whisper-small-ckb-ct2`.

Runtime is ~4.8 h per epoch on one T4 (115k clips), so 2 epochs take ~10 h inside Kaggle's 12 h cap. Using both T4s requires `accelerate launch --num_processes 2 train_ckb.py`.

## Local CLI & Personal LoRA

Place a downloaded CTranslate2 checkpoint at `ct2-ckb/`, then run:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install faster-whisper sounddevice numpy pyperclip "av<19"
python dictate.py              # terminal push-to-talk check
python test_kurdish_text.py    # Unicode & cleanup unit tests
```

Pin `av<19`: `faster-whisper` 1.2 calls `av.open(metadata_errors=...)`, which newer PyAV removed.

For personal-voice LoRA adaptation (`my_data/metadata.tsv` + `my_data/clips/`), run `adapt_lora.py` on a GPU VM (Colab or Kaggle T4). Do not publish private clips or personal-adapted checkpoints.

## Benchmarks

Evaluated on the same **500 speaker-disjoint Common Voice 28 dev clips** (`SEED = 42`, `DEV_SPEAKER_FRACTION = 0.05`, identical `normalize()` and `jiwer.wer` in `compare_models.py`):

| Model | Dev WER (lower is better) | Notes |
|---|---:|---|
| `razhan/whisper-small-ckb` (baseline) | **62.90%** | Colab T4 run (`105 s`, 500/500). Frequent Arabic `ه`/`ی` for `ە`/`ێ`, boundary errors, repetition loops. |
| CV28 fine-tune, epoch 1 | 25.18% | Kaggle eval. |
| CV28 fine-tune, epoch 2 | 20.36% | Kaggle eval (+42.54 WER pts vs `razhan`). |
| CV28 fine-tune, epoch 3 (published) | **20.15%** | Cleaned labels (`2,566` Arabic-kb rows dropped, `31,426` unified to `ھ`/`ە`), `lr=5e-6`. **CER: 7.59%**. Emits `U+06BE` (`ھ`). |
| Epoch 3 + LoRA, 45 clips *(private)* | 23.21% *(10-clip)* | `r=16`, `lr=5e-4`, epoch 2: 25.89% → 23.21% WER on 10 held-out clips. |
| Epoch 3 + LoRA, 83 clips *(private, local `ct2-ckb/`)* | **32.88%** *(20-clip)* | `r=16`, `lr=5e-4`, epoch 2: 42.92% → 32.88% WER (+10.05 pts) and 14.53% → 10.16% CER (+4.37 pts) on 20 held-out clips. |

`razhan`'s model card reports `6.13%` on its own Common Voice 15 test split (2022), which is not comparable to unseen CV28 speakers.

### Real-voice side-by-side (Kaggle CPU, `same-voice-compare` v4)

- **`samples/clip1.wav` (10.0 s)** — reference: `سڵاو چۆنی باشی؟ سوپاستەکەم، دەنگوباست چۆنە؟`
  - `razhan`: `سڵاو چۆنی باشی سوپاستەکەم، دنگوباس چۆنە؟` (10.6 s)
  - ours (`beam=5`): `سڵاو، چۆنی باشی سوپاس دەکەم، دەنگوباست چۆنە؟` (6.4 s) — fixed `دەنگوباست`; normalized spoken `سوپاستەکەم` → formal `سوپاس دەکەم`.
- **`samples/clip2.wav` (10.0 s)**
  - `razhan`: `من باشم زۆر سوپاس دەکەم، ئهگر تۆ باش بیت، هیچ کاریەکم نییە هیوادارم تۆش باش بیت، بەڵام ئەم کارانه بکە.` (9.7 s)
  - ours (`beam=5`): `من باشم زۆر سوپاس دەکەم ئەگەر تۆ باش بیت. هیچ کارێکم نییە هیوادارم تۆش باش بیت، بەڵام ئەم کارانە بکە.` (9.0 s) — fixed `ئهگر` → `ئەگەر`, `کاریەکم` → `کارێکم`, `کارانه` → `کارانە`.

## License

- **Code:** [MIT](LICENSE) (`Copyright (c) 2026 Jutyar Ali Nariman`).
- **Model weights:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) (matching `razhan/whisper-small-ckb`; built on `openai/whisper-small`, MIT).
- **Dataset:** Mozilla Common Voice 28.0 Central Kurdish (CC0).
