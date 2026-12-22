"""Audit Common Voice 28 Central Kurdish training labels before Epoch 3.

Checks how many training rows are dropped by `is_arabic_keyboard_corrupted()`,
how many are normalized by `normalize_kurdish()`, and prints concrete examples
so we can verify zero false positives before spending GPU time.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from kurdish_text import is_arabic_keyboard_corrupted, normalize_kurdish

DATASET_ID = "cmxnw6w8100e106mn1gyvz32j"
SEED = 42
DEV_SPEAKER_FRACTION = 0.05


def find_dataset_root(start: str):
    for d in [start, *glob.glob(f"{start}/*"), *glob.glob(f"{start}/*/*")]:
        if os.path.isfile(f"{d}/validated.tsv"):
            return d
    return None


def get_data_dir(explicit: str | None = None) -> str:
    candidates = [explicit] if explicit else []
    candidates += ["/content/cv28", "/kaggle/temp/cv28", "cv28", "data"]
    for c in candidates:
        if c and os.path.isdir(c):
            root = find_dataset_root(c)
            if root:
                return root

    if not os.environ.get("MDC_API_KEY"):
        sys.exit("MDC_API_KEY is not set and no local validated.tsv found.")

    from datacollective import download_dataset

    dest = "/content" if os.path.isdir("/content") else "/tmp/cv28_audit"
    os.makedirs(dest, exist_ok=True)
    print("downloading Common Voice 28 Central Kurdish ...", flush=True)
    path = str(download_dataset(DATASET_ID, download_directory=dest, extract=True))
    root = find_dataset_root(path)
    if not root:
        sys.exit(f"Downloaded to {path}, but validated.tsv not found.")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="folder containing validated.tsv")
    parser.add_argument("--show", type=int, default=15, help="examples per category")
    args = parser.parse_args()

    data_dir = get_data_dir(args.data_dir)
    df = pd.read_csv(
        f"{data_dir}/validated.tsv", sep="\t", quoting=3, dtype=str
    ).dropna(subset=["path", "sentence", "client_id"])

    speakers = sorted(df["client_id"].unique())
    rng = np.random.default_rng(SEED)
    rng.shuffle(speakers)
    n_dev = max(1, int(len(speakers) * DEV_SPEAKER_FRACTION))
    dev = set(speakers[:n_dev])

    train_df = df[~df["client_id"].isin(dev)].reset_index(drop=True)
    dev_df = df[df["client_id"].isin(dev)].reset_index(drop=True)
    print(f"train: {len(train_df)} clips, {train_df.client_id.nunique()} speakers")
    print(f"dev:   {len(dev_df)} clips, {dev_df.client_id.nunique()} speakers")

    corrupted_mask = train_df["sentence"].map(is_arabic_keyboard_corrupted)
    dropped = train_df[corrupted_mask]
    kept = train_df[~corrupted_mask].copy()

    print(
        f"\n--- Dropped by is_arabic_keyboard_corrupted: "
        f"{len(dropped)} / {len(train_df)} ({100.0 * len(dropped) / len(train_df):.2f}%) ---"
    )
    for s in dropped["sentence"].drop_duplicates().head(args.show):
        print("  DROP:", s)

    kept["cleaned"] = kept["sentence"].map(normalize_kurdish)
    changed = kept[kept["sentence"] != kept["cleaned"]]
    print(
        f"\n--- Modified by normalize_kurdish: "
        f"{len(changed)} / {len(kept)} ({100.0 * len(changed) / len(kept):.2f}%) ---"
    )
    for _, row in changed.drop_duplicates(subset=["sentence"]).head(args.show).iterrows():
        print("  RAW:  ", row["sentence"])
        print("  CLEAN:", row["cleaned"])

    remaining_heh = kept[kept["cleaned"].str.contains("\u0647", regex=False)]
    print(
        f"\n--- Remaining U+0647 (ه) in cleaned train rows: "
        f"{len(remaining_heh)} / {len(kept)} ({100.0 * len(remaining_heh) / len(kept):.2f}%) ---"
    )
    for s in remaining_heh["cleaned"].drop_duplicates().head(args.show):
        print("  REM: ", s)


if __name__ == "__main__":
    main()
