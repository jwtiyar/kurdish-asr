# Central Kurdish ASR with Whisper-small

This repository contains fine-tuning scripts, Sorani Unicode normalization, LoRA adaptation, and benchmarks for Central Kurdish (`ckb`) speech recognition based on `openai/whisper-small`.

## Pretrained models

| Format | Repository | Size | Use |
|---|---|---|---|
| Hugging Face (`transformers`) and CTranslate2 (`ct2/`) | [`jwtiyar/whisper-small-ckb`](https://huggingface.co/jwtiyar/whisper-small-ckb) | ~922 MB and ~238 MB | Python inference, `faster-whisper`, fine-tuning |
| GGUF (`Q8_0`, standalone) | [`jwtiyar/whisper-small-ckb-gguf`](https://huggingface.co/jwtiyar/whisper-small-ckb-gguf) | ~258 MB | [Hex](https://github.com/anomalyco/hex) and [`transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) |

Whisper has no native Kurdish (`ckb`) language token. Decode with `language="fa"` and `task="transcribe"`.

## Use the published models

### Hex and `transcribe.cpp`

This GGUF file works with `transcribe.cpp` and Hex. It does not work with apps that expect `whisper.cpp` `.bin` files.

```bash
hf download jwtiyar/whisper-small-ckb-gguf whisper-small-ckb-Q8_0.gguf --local-dir .
hex model import ./whisper-small-ckb-Q8_0.gguf --name "Sorani Kurdish (Whisper Small)"
hex model use --language fa <imported-model-id>
```

Replace `<imported-model-id>` with the `custom-...` ID printed by `hex model import`.

Run the CLI directly with this command:

```bash
transcribe-cli --model ./whisper-small-ckb-Q8_0.gguf -l fa --timestamps none sample.wav
```

### `faster-whisper`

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

## Notes and limits

- Training used public Mozilla Common Voice 28.0 Central Kurdish read speech. Published Hugging Face weights contain no private or personal audio.
- Training labels had no timestamp tokens or silence clips. Use VAD (built into Hex dictation, or `vad_filter=True` in `faster-whisper`), or pass `--timestamps none` on files with long silence.
- Output uses formal Sorani Unicode. The consonant `/h/` is `ھ` (`U+06BE`), the vowel `/æ/` is `ە` (`U+06D5`), `ي` becomes `ی`, `ك` becomes `ک`, and tatweel and Arabic diacritics are removed.
- Mixed-in English dev terms (`prompt`, `commit`, `API`) are a weak spot. Decoding uses `BEAM_SIZE = 5` without English `hotwords` because English hotwords hurt pure Kurdish suffixes such as `دەنگوباست`. `TECH_TERM_REPLACEMENTS` in `kurdish_text.py` maps phonetic Sorani spellings to Latin terms after decoding.
- On the development laptop CPU (`int8`), a 6-second command takes about 2 to 3 seconds.

## Train on Kaggle

### Prepare data

`train_ckb.py` downloads Common Voice 28.0 Central Kurdish (CC0) from Mozilla Data Collective when no uploaded dataset is present.

1. Copy your API key from https://mozilladatacollective.com/api-reference under Profile and API.
2. Open the dataset page, click Download once, and accept the terms.
3. In Kaggle, open Add-ons and Secrets, add `MDC_API_KEY`, and attach it to the notebook.

To upload the dataset manually instead, place `validated.tsv` and `clips/` (or `clips.zip`, created with `zip -0 -q -r clips.zip clips/`) in a private dataset at `/kaggle/input/whisper-central-kurdish-cv28/`.

### Run training

Create a Kaggle notebook with GPU T4 x2 and Internet enabled, then run:

```bash
pip install -U datacollective transformers datasets accelerate evaluate jiwer ctranslate2
python train_ckb.py
```

`train_ckb.py` does the following:

- Warm-starts from `razhan/whisper-small-ckb`. Pass `--base-model <path-or-hf-id> --epochs 1` to resume from an earlier checkpoint.
- Splits 95/5 by `client_id` so speakers never appear in both train and dev.
- Normalizes training labels to formal Sorani (`ھ` and `ە`, `ي` to `ی`, `ك` to `ک`) and drops Arabic-keyboard `ه`-for-`ە` rows from train while keeping dev raw.
- Trains in `fp16` with batch size 16, `lr=1e-5`, SpecAugment, and gradient checkpointing.
- Saves a checkpoint after each epoch and writes `/kaggle/working/whisper-small-ckb` and `/kaggle/working/whisper-small-ckb-ct2`.

One epoch on one T4 takes about 4.8 hours for 115k clips, so 2 epochs take about 10 hours inside Kaggle's 12-hour limit. Using both T4 GPUs requires `accelerate launch --num_processes 2 train_ckb.py`.

## Local CLI and personal LoRA

Place a downloaded CTranslate2 checkpoint at `ct2-ckb/`, then run:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install faster-whisper sounddevice numpy pyperclip "av<19"
python dictate.py
python test_kurdish_text.py
```

`av<19` is required because `faster-whisper` 1.2 calls `av.open(metadata_errors=...)`, which newer PyAV versions removed.

For personal-voice LoRA adaptation (`my_data/metadata.tsv` and `my_data/clips/`), run `adapt_lora.py` on a Colab or Kaggle T4 GPU. Do not publish private clips or personal-adapted checkpoints.

## Benchmarks

All scores below come from the same 500 speaker-disjoint Common Voice 28 dev clips (`SEED = 42`, `DEV_SPEAKER_FRACTION = 0.05`) using `normalize()` and `jiwer.wer` in `compare_models.py`:

| Model | Dev WER (lower is better) | Notes |
|---|---:|---|
| `razhan/whisper-small-ckb` (baseline) | 62.90% | Colab T4 run (`105 s`, 500/500). Uses Arabic `ه` and `ی` for `ە` and `ێ`, with word-boundary errors and repetition loops. |
| CV28 fine-tune, epoch 1 | 25.18% | Kaggle eval. |
| CV28 fine-tune, epoch 2 | 20.36% | Kaggle eval, 42.54 WER points below `razhan`. |
| CV28 fine-tune, epoch 3 (published) | 20.15% | Cleaned labels with 2,566 Arabic-keyboard rows dropped and 31,426 unified to `ھ` and `ە`, `lr=5e-6`. CER is 7.59%. Emits `U+06BE` (`ھ`). |
| Epoch 3 with LoRA, 45 clips (private) | 23.21% (10-clip) | `r=16`, `lr=5e-4`, epoch 2. Moved from 25.89% to 23.21% WER on 10 held-out clips. |
| Epoch 3 with LoRA, 83 clips (private, local `ct2-ckb/`) | 32.88% (20-clip) | `r=16`, `lr=5e-4`, epoch 2. Moved from 42.92% to 32.88% WER and from 14.53% to 10.16% CER on 20 held-out clips. |

`razhan`'s model card reports 6.13% on its Common Voice 15 test split from 2022. That number is not comparable to unseen CV28 speakers.

### Real-voice side-by-side

Measured on Kaggle CPU (`same-voice-compare` v4):

- `samples/clip1.wav` (10.0 s). Reference text is `سڵاو چۆنی باشی؟ سوپاستەکەم، دەنگوباست چۆنە؟`.
  - `razhan` returned `سڵاو چۆنی باشی سوپاستەکەم، دنگوباس چۆنە؟` in 10.6 s.
  - This model (`beam=5`) returned `سڵاو، چۆنی باشی سوپاس دەکەم، دەنگوباست چۆنە؟` in 6.4 s. It got `دەنگوباست` right and normalized spoken `سوپاستەکەم` to formal `سوپاس دەکەم`.
- `samples/clip2.wav` (10.0 s).
  - `razhan` returned `من باشم زۆر سوپاس دەکەم، ئهگر تۆ باش بیت، هیچ کاریەکم نییە هیوادارم تۆش باش بیت، بەڵام ئەم کارانه بکە.` in 9.7 s.
  - This model (`beam=5`) returned `من باشم زۆر سوپاس دەکەم ئەگەر تۆ باش بیت. هیچ کارێکم نییە هیوادارم تۆش باش بیت، بەڵام ئەم کارانە بکە.` in 9.0 s. It fixed `ئهگر` to `ئەگەر`, `کاریەکم` to `کارێکم`, and `کارانه` to `کارانە`.

## License

- Code is licensed under [MIT](LICENSE), copyright 2026 Jutyar Ali Nariman.
- Model weights are licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), matching `razhan/whisper-small-ckb` and built on `openai/whisper-small` (MIT).
- Dataset is Mozilla Common Voice 28.0 Central Kurdish (CC0).
