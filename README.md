# Central Kurdish dictation — Whisper-small fine-tune

Two pieces: a Kaggle training run, and a laptop dictation script.

## 1. Get the data

Download from Mozilla Data Collective (needs your login — the API is auth-only):

- Common Voice 27.0 Central Kurdish, 3.9 GB, CC0
- Unpack it. You need `validated.tsv` and `clips/` side by side.

Upload that folder to Kaggle as a **private Dataset**. It becomes
`/kaggle/input/whisper-central-kurdish-cv28/`.

If the Kaggle UI only lets you upload single files, zip the clips instead:

```bash
zip -0 -q -r clips.zip clips/
```

Upload `clips.zip` + `validated.tsv`. `train_ckb.py` unzips it into
`/kaggle/temp/cv28` on its own — no extra notebook cell.

## 2. Train on Kaggle

New notebook → Settings → Accelerator **GPU T4 x2**, Internet **On**.

**No upload needed.** The script pulls the archive from Mozilla itself, so a
phone is enough to set this up:

1. Open https://mozilladatacollective.com/api-reference while signed in, copy
   your API key (Profile → API).
2. On the dataset page, click Download once and accept the terms — the API
   refuses to serve datasets whose terms you haven't accepted.
3. In Kaggle: **Add-ons → Secrets**, add `MDC_API_KEY`, attach it to the
   notebook.

Then run (the script reads the secret itself — no extra cell):

```bash
pip install -U datacollective transformers datasets accelerate evaluate jiwer ctranslate2
python train_ckb.py
```

If you *did* upload a dataset, `prepare_data()` uses it and skips the download.

What it does:

- warm-starts from `razhan/whisper-small-ckb` (already speaks Sorani); pass
  `--base-model <path-or-hf-id> --epochs 1` to continue training from a previous
  checkpoint
- 95/5 split by `client_id`, so no speaker is in both train and dev
- cleans training labels (`ھ`→`ه`, `ي`→`ی`, `ك`→`ک`, strips tatweel/diacritics)
  and drops Arabic-keyboard `ه`-for-`ە` corrupted rows from the training split
  while leaving dev untouched for apples-to-apples WER comparison
- 2 epochs, lr 1e-5, fp16, batch 16, SpecAugment, gradient checkpointing
- saves a checkpoint at the end of each epoch and resumes if the session dies
- writes `/kaggle/working/whisper-small-ckb` and `whisper-small-ckb-ct2`

Runtime: roughly 5 h per epoch on one T4 (measured: 4.8 h for 115k clips),
so 2 epochs ≈ 10 h, near Kaggle's 12 h cap. Both T4s need `accelerate launch
--num_processes 2 train_ckb.py` from a `.py` file; one card is simpler.

## 3. Run on the laptop

Download the `whisper-small-ckb-ct2` folder from the Kaggle output (~250 MB),
put it next to `dictate.py` as `ct2-ckb/`.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install faster-whisper sounddevice numpy pyperclip "av<19" PySide6-Essentials
python dictate_gui.py     # desktop window
python dictate.py         # terminal version
```

`av<19` matters: faster-whisper 1.2 calls `av.open(metadata_errors=...)`, which
newer PyAV removed, and decoding fails with a `TypeError` without the pin.

### Desktop window (`dictate_gui.py`)

Click **Record**, speak, click **Stop** (or press `Ctrl+Shift+Space` while the
window is focused). `Ctrl+Space` is not used because Hyprland on this laptop
already binds it to Hex. The transcript appears right-to-left in the box, is
copied to the clipboard automatically, and can be edited before pressing
**Copy** again. **Save Sample** saves the last recording (`my_data/clips/0001.wav`,
16 kHz mono WAV) plus your edited transcript into `my_data/metadata.tsv` for
personal voice adaptation. **Clear** empties the box.

`kurdish-dictation.desktop` in `~/.local/share/applications/` adds a
**Kurdish Dictation** entry to the app launcher, so no terminal is needed.

`tests/sample.wav` is a synthetic English clip (not Kurdish) used only to check
the pipeline. Run the GUI checks with:

```bash
.venv/bin/python test_kurdish_text.py
.venv/bin/python test_gui.py
```

It clicks the real buttons on an offscreen window with a fake recorder, checks
mic-error, too-short, silence, transcription, Copy and Clear, and saves
screenshots to `/tmp/opencode/dictate_gui*.png`.

## What this model is and isn't

- Trained on read speech from volunteers. Your spontaneous commands will score
  worse than the dev WER suggests.
- Whisper has no Kurdish token, so `language="fa"` is forced. Sorani letters
  (ە ۆ ێ ڵ ڕ) come from byte-level tokens — they decode correctly, but the
  tokenizer never saw them as single symbols.
- Mixed-in English words ("prompt", "commit", "API") are the weak spot.
  Decoding defaults to `BEAM_SIZE = 5` with no `hotwords` (injecting English
  hotwords hurt pure Kurdish suffixes like `دەنگوباست`). `TECH_TERM_REPLACEMENTS`
  maps phonetic Sorani spellings (`ئەیپی ئایی`, `کۆمید`, etc.) to Latin dev
  terms safely after decoding, and `dictate_gui.py` provides an opt-in
  **English / dev hotwords** checkbox (off by default).
- Expect ~2–3 s per 6-second command on this laptop's CPU at int8.

## 4. Evaluation & comparison results

Measured on the exact same **500 speaker-disjoint Common Voice 28 dev clips**
(`SEED = 42`, `DEV_SPEAKER_FRACTION = 0.05`, same `normalize()` and `jiwer.wer`
via `compare_models.py`):

| Model | Dev WER (lower is better) | Notes |
|---|---:|---|
| `razhan/whisper-small-ckb` (original) | **62.90%** | Colab T4 run (`105 s`, 500/500). Frequent Arabic `ه`/`ی` instead of Sorani `ە`/`ێ`, word-boundary errors, and repetition loops (e.g. `[5]` repeating `کەکی`). |
| **ours** (CV28 fine-tune, epoch 1) | 25.18% | Training eval on Kaggle. |
| **ours** (CV28 fine-tune, epoch 2) | 20.36% | Training eval on Kaggle (+42.54 points better than `razhan` on the same 500 clips). |
| **ours** (CV28 fine-tune, epoch 3) | **20.15%** | Cleaned formal Sorani labels (`2,566` Arabic-keyboard rows dropped, `31,426` unified to `ھ`/`ە`), `lr=5e-6`. **CER: 7.59%** (~92.4% character accuracy). Natively emits `U+06BE` (`ھ`) with zero `U+0647` (`ه`). |
| **ours** (Epoch 3 + LoRA, 45 clips) | 23.21% *(10-clip)* | LoRA (`r=16`, `lr=5e-4`, best epoch 2) on 45 personal clips: **25.89% → 23.21% WER** (+2.68 pts) on 10 held-out clips. |
| **ours** (Epoch 3 + LoRA, 83 clips, active) | **32.88%** *(20-clip)* | LoRA (`r=16`, `lr=5e-4`, best epoch 2) on 83 personal clips (103 total): **42.92% → 32.88% WER** (**+10.05 pts**) and **14.53% → 10.16% CER** (**+4.37 pts**) on 20 held-out clips. Saved as `ct2-ckb/`. |

*Note:* `razhan`'s model card reports `6.13%` on its own Common Voice 15 test
split (2022), which is not comparable to unseen CV28 speakers.

### Real-voice side-by-side (Kaggle CPU, `same-voice-compare` v4)

- **`samples/clip1.wav` (10.0 s)** — real speech: `سڵاو چۆنی باشی؟ سوپاستەکەم، دەنگوباست چۆنە؟`
  - `razhan` (original): `سڵاو چۆنی باشی سوپاستەکەم، دنگوباس چۆنە؟` (10.6 s)
  - ours (`beam=5`, no hotwords): `سڵاو، چۆنی باشی سوپاس دەکەم، دەنگوباست چۆنە؟` (6.4 s) — nailed `دەنگوباست`; normalized spoken `سوپاستەکەم` → formal `سوپاس دەکەم`.
- **`samples/clip2.wav` (10.0 s)**
  - `razhan` (original): `من باشم زۆر سوپاس دەکەم، ئهگر تۆ باش بیت، هیچ کاریەکم نییە هیوادارم تۆش باش بیت، بەڵام ئەم کارانه بکە.` (9.7 s)
  - ours (`beam=5`, no hotwords): `من باشم زۆر سوپاس دەکەم ئەگەر تۆ باش بیت. هیچ کارێکم نییە هیوادارم تۆش باش بیت، بەڵام ئەم کارانە بکە.` (9.0 s) — fixed `ئهگر` → `ئەگەر`, `کاریەکم` → `کارێکم`, `کارانه` → `کارانە`.

## If it's too slow

Convert `small` → `base` (`openai/whisper-base`) and retrain. Same script,
one line changed. Roughly 2× faster, noticeably less accurate.
