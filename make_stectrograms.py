import pandas as pd

from pathlib import Path
from typing import Literal
import csv

import numpy as np
import librosa
import argparse

ROOT = Path(__file__).resolve().parent / "corpus"

N_FRAMES = 50
N_MEL = 21
WIN_LENGTH_MS = 10
BATCH_SIZE = 1000
import shutil


def clear_output_directory(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    for item in directory.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    print(f"Cleared output directory: {directory}")


def get_occurrence_id(directory, start, end):
    relative_path = Path(directory).relative_to(ROOT)

    gender, speaker_id, recording_id = relative_path.parts[:3]

    start_str = f"{start:.3f}".replace(".", "")
    end_str = f"{end:.3f}".replace(".", "")

    return f"{gender}_{speaker_id}_{recording_id}_" f"{start_str}_{end_str}"


def load_top_words(n=100):

    csv_file = ROOT / f"top_{n}_words_only.csv"

    if not csv_file.exists():
        raise FileNotFoundError(f"Top words file not found: {csv_file}")

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        return {row["word"].strip().casefold() for row in reader if row.get("word")}


def determine_hop(wav, win, T):
    if len(wav) < win + T - 1:
        wav = np.pad(wav, (0, win + T - 1 - len(wav)), mode="constant")

    return max(1, (len(wav) - win) // (T - 1))


def make_vhops(
    wav,
    sr,
    win_length_ms=10,
    T=50,
    n_mel=21,
    strategy: Literal["pad", "truncate"] = "truncate",
):
    eps = np.finfo(float).eps

    win = int(win_length_ms / 1000 * sr)

    min_length = win + (T - 1)

    if len(wav) < min_length:
        wav = np.pad(wav, (0, min_length - len(wav)), mode="constant")

    hop = determine_hop(wav, win, T)

    melspec = librosa.feature.melspectrogram(
        y=wav,
        n_fft=win,
        win_length=win,
        hop_length=hop,
        n_mels=n_mel,
        sr=sr,
        center=False,
        fmax=sr // 2,
    )

    melspec = np.log10(melspec + eps)

    if melspec.shape[1] > T:
        melspec = melspec[:, :T]

    elif melspec.shape[1] < T:
        melspec = np.pad(melspec, ((0, 0), (0, T - melspec.shape[1])), mode="constant")

    assert melspec.shape == (n_mel, T)

    return melspec, hop


def read_word_occurrences(words_file, selected_words):

    occurrences = []
    previous_timestamp = 0.0

    with open(words_file, "r", encoding="utf-8", errors="replace") as f:

        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith(
                (
                    "signal ",
                    "type ",
                    "comment ",
                    "color ",
                    "font ",
                    "separator ",
                    "nfields ",
                )
            ):
                continue

            parts = line.split(None, 2)

            if len(parts) < 3:
                continue

            try:
                end_timestamp = float(parts[0])
            except ValueError:
                continue

            word = parts[2].split(";", 1)[0].strip()

            if word.casefold() in selected_words:
                occurrences.append(
                    {
                        "word": word,
                        "start_timestamp": previous_timestamp,
                        "end_timestamp": end_timestamp,
                    }
                )

            previous_timestamp = end_timestamp

    return occurrences


class SpectrogramBatchWriter:
    """
    Collect spectrograms and save them in batches.

    Each file contains up to BATCH_SIZE occurrences.
    """

    def __init__(self, output_dir, batch_size=1000):
        self.index_records = []
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.batch_size = batch_size
        self.buffer = []
        self.total_saved = 0

        # Avoid overwriting batches from previous runs
        existing_batches = list(self.output_dir.glob("batch_*.npz"))

        if existing_batches:
            indices = [
                int(p.stem.split("_")[1])
                for p in existing_batches
                if p.stem.split("_")[1].isdigit()
            ]
            self.batch_index = max(indices, default=-1) + 1
        else:
            self.batch_index = 0

    def add(self, occurrence):
        self.buffer.append(occurrence)

        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self):

        if not self.buffer:
            return

        ids = [item["id"] for item in self.buffer]
        words = [item["word"] for item in self.buffer]

        starts = [item["start_timestamp"] for item in self.buffer]

        ends = [item["end_timestamp"] for item in self.buffer]

        spectrograms = np.stack([item["spectrogram"] for item in self.buffer]).astype(
            np.float32
        )

        hops = [item["hop"] for item in self.buffer]

        wav_files = [item["wav_file"] for item in self.buffer]

        output_file = self.output_dir / f"batch_{self.batch_index:05d}.npz"

        np.savez_compressed(
            output_file,
            ids=np.asarray(ids, dtype=str),
            words=np.asarray(words, dtype=str),
            starts=np.asarray(starts, dtype=np.float64),
            ends=np.asarray(ends, dtype=np.float64),
            spectrograms=spectrograms,
            hops=np.asarray(hops, dtype=np.int32),
            wav_files=np.asarray(wav_files, dtype=str),
        )

        print(f"Saved {output_file.name}: " f"{len(self.buffer)} occurrences")

        self.total_saved += len(self.buffer)
        self.batch_index += 1

        for i, item in enumerate(self.buffer):
            self.index_records.append(
                {
                    "occurrence_id": item["id"],
                    "word": item["word"],
                    "batch_file": output_file.name,
                    "index": i,
                    "start_timestamp": item["start_timestamp"],
                    "end_timestamp": item["end_timestamp"],
                    "wav_file": item["wav_file"],
                }
            )
        self.buffer.clear()

    def save_index(self):
        index_file = self.output_dir / "spectrogram_index.csv"

        new_index = pd.DataFrame(self.index_records)

        if index_file.exists():
            old_index = pd.read_csv(index_file)
            new_index = pd.concat([old_index, new_index], ignore_index=True)

        new_index.drop_duplicates(subset=["occurrence_id"], keep="last", inplace=True)

        new_index.to_csv(index_file, index=False)

        print(f"Saved metadata index: {index_file}")

    def close(self):
        self.flush()
        self.save_index()

        print(f"\nTotal spectrograms saved: {self.total_saved}")
        print(f"Total batch files: {self.batch_index}")


def process_words_file(words_file, selected_words, writer):

    wav_file = words_file.with_suffix(".wav")

    if not wav_file.exists():
        print(f"Missing WAV: {wav_file}")
        return 0

    occurrences = read_word_occurrences(words_file, selected_words)

    if not occurrences:
        return 0

    wav, sr = librosa.load(str(wav_file), sr=None)

    saved = 0

    for occurrence in occurrences:

        word = occurrence["word"]
        start = occurrence["start_timestamp"]
        end = occurrence["end_timestamp"]

        if end <= start:
            continue

        start_sample = int(round(start * sr))
        end_sample = int(round(end * sr))

        word_audio = wav[start_sample:end_sample]

        if len(word_audio) == 0:
            continue

        spec, hop = make_vhops(
            word_audio,
            sr,
            win_length_ms=WIN_LENGTH_MS,
            T=N_FRAMES,
            n_mel=N_MEL,
            strategy="truncate",
        )

        occurrence_id = get_occurrence_id(words_file.parent, start, end)

        writer.add(
            {
                "id": occurrence_id,
                "word": word,
                "start_timestamp": start,
                "end_timestamp": end,
                "spectrogram": spec,
                "hop": hop,
                "wav_file": str(wav_file),
            }
        )

        saved += 1

    return saved


def save_all_batches_to_csv(output_dir):

    output_dir = Path(output_dir)
    csv_file = output_dir / "spectrograms.csv"

    batch_files = sorted(output_dir.glob("batch_*.npz"))

    if not batch_files:
        print("No spectrogram batches found.")
        return

    first_batch = True
    total_saved = 0

    for batch_file in batch_files:

        print(f"Reading {batch_file.name}...")

        with np.load(batch_file) as data:

            ids = data["ids"]
            spectrograms = data["spectrograms"]

            # Flatten each (21, 50) spectrogram into 1050 values
            flattened = spectrograms.reshape(len(ids), -1)

            # Create dataframe
            df = pd.DataFrame(flattened)

            # Add occurrence IDs
            df.insert(0, "id", ids)

            # Append to CSV
            df.to_csv(
                csv_file,
                mode="w" if first_batch else "a",
                header=first_batch,
                index=False,
            )

            first_batch = False
            total_saved += len(ids)

    print(f"\nSaved combined spectrograms: {total_saved}")
    print(f"Matrix shape: {df.shape}")
    print(f"Output: {csv_file}")


def main(n=100):

    selected_words = load_top_words(n)

    print(f"Loaded {len(selected_words)} selected words from top_{n}_words_only.csv.")

    words_files = list(ROOT.rglob("*.words"))

    print(f"Found {len(words_files)} .words files.")

    output_dir = ROOT / "spectograms"

    clear_output_directory(output_dir)

    writer = SpectrogramBatchWriter(output_dir, batch_size=BATCH_SIZE)

    total_occurrences = 0

    try:
        for i, words_file in enumerate(words_files, 1):

            print(f"[{i}/{len(words_files)}] " f"Processing: {words_file}")

            try:
                saved = process_words_file(words_file, selected_words, writer)

                total_occurrences += saved

            except Exception as e:
                print(f"Error processing {words_file}: {e}")

    finally:
        writer.close()
        save_all_batches_to_csv(output_dir)

    print("\nFinished!")
    print(f"Total occurrences processed: {total_occurrences}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate batched mel spectrograms.")

    parser.add_argument(
        "-n",
        "--n",
        type=int,
        default=100,
        help="Number of top frequent words to process (default: 100).",
    )

    args = parser.parse_args()

    main(args.n)
