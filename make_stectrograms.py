#
# from pathlib import Path
# from typing import Literal
# import csv
#
# import numpy as np
# import librosa
#
#
# ROOT = Path(__file__).resolve().parent / "corpus"
#
# N_FRAMES = 50
# N_MEL = 21
# WIN_LENGTH_MS = 10
#
#
# def load_top_words():
#     """Load selected words from CSV."""
#
#     csv_file = ROOT / "top_100_words_only.csv"
#
#     with open(csv_file, "r", encoding="utf-8") as f:
#         reader = csv.DictReader(f)
#         return {
#             row["word"].strip().casefold()
#             for row in reader
#             if row.get("word")
#         }
#
#
# def determine_hop(wav, win, T):
#     """
#     Determine hop length so that at least T frames
#     can be extracted with center=False.
#     """
#
#     if len(wav) < win + T - 1:
#         wav = np.pad(
#             wav,
#             (0, win + T - 1 - len(wav)),
#             mode="constant"
#         )
#
#     hop = max(1, (len(wav) - win) // (T - 1))
#
#     return hop
#
#
# def make_vhops(
#     wav,
#     sr,
#     win_length_ms=10,
#     T=50,
#     n_mel=21,
#     strategy: Literal["pad", "truncate"] = "truncate"
# ):
#     """
#     Create a time-normalized mel spectrogram.
#
#     Returns:
#         values: flattened spectrogram array (1050 values)
#         hop: hop length used
#     """
#
#     eps = np.finfo(float).eps
#
#     win = int(win_length_ms / 1000 * sr)
#
#     # Ensure enough audio to generate T frames
#     min_length = win + (T - 1)
#
#     if len(wav) < min_length:
#         wav = np.pad(
#             wav,
#             (0, min_length - len(wav)),
#             mode="constant"
#         )
#
#     hop = determine_hop(wav, win, T)
#
#     melspec = librosa.feature.melspectrogram(
#         y=wav,
#         n_fft=win,
#         win_length=win,
#         hop_length=hop,
#         n_mels=n_mel,
#         sr=sr,
#         center=False,
#         fmax=sr // 2
#     )
#
#     melspec = np.log10(melspec + eps)
#
#     if strategy == "truncate":
#         if melspec.shape[1] > T:
#             melspec = melspec[:, :T]
#
#     elif strategy == "pad":
#         if melspec.shape[1] < T:
#             melspec = np.pad(
#                 melspec,
#                 ((0, 0), (0, T - melspec.shape[1])),
#                 mode="constant"
#             )
#
#         elif melspec.shape[1] > T:
#             melspec = melspec[:, :T]
#
#     else:
#         raise ValueError(f"Unknown strategy: {strategy}")
#
#     assert melspec.shape == (n_mel, T)
#
#     values = melspec.ravel()
#
#     return values, hop
#
#
# def read_word_occurrences(words_file, selected_words):
#     """
#     Find all selected word occurrences in a .words file.
#
#     Each timestamp represents the END of an interval.
#     The previous timestamp represents its START.
#     """
#
#     occurrences = []
#     previous_timestamp = 0.0
#
#     with open(
#         words_file,
#         "r",
#         encoding="utf-8",
#         errors="replace"
#     ) as f:
#
#         for line in f:
#             line = line.strip()
#
#             if not line or line.startswith("#"):
#                 continue
#
#             if line.startswith((
#                 "signal ", "type ", "comment ", "color ",
#                 "font ", "separator ", "nfields "
#             )):
#                 continue
#
#             parts = line.split(None, 2)
#
#             if len(parts) < 3:
#                 continue
#
#             try:
#                 end_timestamp = float(parts[0])
#             except ValueError:
#                 continue
#
#             word = parts[2].split(";", 1)[0].strip()
#
#             if word.casefold() in selected_words:
#
#                 occurrences.append({
#                     "word": word,
#                     "start_timestamp": previous_timestamp,
#                     "end_timestamp": end_timestamp
#                 })
#
#             previous_timestamp = end_timestamp
#
#     return occurrences
#
#
# def process_words_file(words_file, selected_words):
#     """
#     Process one .words file and its corresponding .wav file.
#     """
#
#     wav_file = words_file.with_suffix(".wav")
#
#     if not wav_file.exists():
#         print(f"Missing WAV file: {wav_file}")
#         return []
#
#     # Find selected word occurrences
#     occurrences = read_word_occurrences(
#         words_file,
#         selected_words
#     )
#
#     if not occurrences:
#         return []
#
#     # Load audio only once per recording
#     wav, sr = librosa.load(
#         str(wav_file),
#         sr=None
#     )
#
#     spectrograms = []
#
#     for occurrence in occurrences:
#
#         word = occurrence["word"]
#         start = occurrence["start_timestamp"]
#         end = occurrence["end_timestamp"]
#
#         if end <= start:
#             continue
#
#         # Convert timestamps to sample indices
#         start_sample = int(round(start * sr))
#         end_sample = int(round(end * sr))
#
#         # Extract word audio
#         word_audio = wav[start_sample:end_sample]
#
#         if len(word_audio) == 0:
#             continue
#
#         # Generate time-normalized spectrogram
#         values, hop = make_vhops(
#             word_audio,
#             sr,
#             win_length_ms=WIN_LENGTH_MS,
#             T=N_FRAMES,
#             n_mel=N_MEL,
#             strategy="truncate"
#         )
#
#         spectrograms.append({
#             "word": word,
#             "start_timestamp": start,
#             "end_timestamp": end,
#             "spectrogram": values,
#             "hop": hop,
#             "wav_file": str(wav_file)
#         })
#
#     return spectrograms
#
#
# def main():
#
#     selected_words = load_top_words()
#
#     print(f"Loaded {len(selected_words)} selected words.")
#
#     words_files = list(ROOT.rglob("*.words"))
#
#     print(f"Found {len(words_files)} .words files.")
#
#     all_spectrograms = []
#
#     for words_file in words_files:
#
#         print(f"Processing: {words_file}")
#
#         try:
#             results = process_words_file(
#                 words_file,
#                 selected_words
#             )
#
#             all_spectrograms.extend(results)
#
#             print(f"  Generated {len(results)} spectrograms.")
#
#         except Exception as e:
#             print(f"  Error processing {words_file}: {e}")
#
#     print("\nFinished!")
#     print(f"Total spectrograms: {len(all_spectrograms)}")
#
#     return all_spectrograms
#
# import numpy as np
# import matplotlib.pyplot as plt
#
#
# def visualize_spectrogram(spectrogram, title="Mel Spectrogram"):
#     """
#     Visualize a time-normalized mel spectrogram.
#
#     Args:
#         spectrogram: Flattened array (1050 values) or matrix (21, 50).
#         title: Plot title.
#     """
#
#     spectrogram = np.asarray(spectrogram)
#
#     if spectrogram.ndim == 1:
#         if spectrogram.size != 21 * 50:
#             raise ValueError(
#                 f"Expected 1050 values, got {spectrogram.size}"
#             )
#         spectrogram = spectrogram.reshape(21, 50)
#
#     elif spectrogram.shape != (21, 50):
#         raise ValueError(
#             f"Expected shape (21, 50), got {spectrogram.shape}"
#         )
#
#     plt.figure(figsize=(12, 5))
#
#     plt.imshow(
#         spectrogram,
#         aspect="auto",
#         origin="lower",
#         interpolation="nearest",
#         cmap="viridis"
#     )
#
#     plt.xlabel("Normalized time (frames)")
#     plt.ylabel("Mel frequency band")
#     plt.title(title)
#
#     plt.xticks(np.arange(0, 50, 5))
#     plt.yticks(np.arange(0, 21, 2))
#
#     plt.colorbar(label="Log mel energy")
#
#     plt.tight_layout()
#     plt.show()
#
# if __name__ == "__main__":
#     spectrograms = main()
#     # import pdb;pdb.set_trace()
#     # visualize_spectrogram(
#     #     spectrograms[0]["spectrogram"],
#     #     title=f"Word: {spectrograms[0]['word']}"
#     # )
#     # print("1")

#
# from pathlib import Path
# from typing import Literal
# import csv
#
# import numpy as np
# import librosa
#
#
# ROOT = Path(__file__).resolve().parent / "corpus"
#
# N_FRAMES = 50
# N_MEL = 21
# WIN_LENGTH_MS = 10
#
#
# def get_occurrence_id(directory, start, end):
#     """
#     Generate a unique ID:
#     {gender}_{speaker_id}_{recording_id}_{start}_{end}
#     """
#
#     relative_path = Path(directory).relative_to(ROOT)
#
#     gender, speaker_id, recording_id = relative_path.parts[:3]
#
#     start_str = f"{start:.3f}".replace(".", "")
#     end_str = f"{end:.3f}".replace(".", "")
#
#     return (
#         f"{gender}_{speaker_id}_{recording_id}_"
#         f"{start_str}_{end_str}"
#     )
#
#
# def load_top_words():
#     csv_file = ROOT / "top_100_words_only.csv"
#
#     with open(csv_file, "r", encoding="utf-8") as f:
#         reader = csv.DictReader(f)
#
#         return {
#             row["word"].strip().casefold()
#             for row in reader
#             if row.get("word")
#         }
#
#
# def determine_hop(wav, win, T):
#     if len(wav) < win + T - 1:
#         wav = np.pad(
#             wav,
#             (0, win + T - 1 - len(wav)),
#             mode="constant"
#         )
#
#     return max(1, (len(wav) - win) // (T - 1))
#
#
# def make_vhops(
#     wav,
#     sr,
#     win_length_ms=10,
#     T=50,
#     n_mel=21,
#     strategy: Literal["pad", "truncate"] = "truncate"
# ):
#
#     eps = np.finfo(float).eps
#
#     win = int(win_length_ms / 1000 * sr)
#
#     min_length = win + (T - 1)
#
#     if len(wav) < min_length:
#         wav = np.pad(
#             wav,
#             (0, min_length - len(wav)),
#             mode="constant"
#         )
#
#     hop = determine_hop(wav, win, T)
#
#     melspec = librosa.feature.melspectrogram(
#         y=wav,
#         n_fft=win,
#         win_length=win,
#         hop_length=hop,
#         n_mels=n_mel,
#         sr=sr,
#         center=False,
#         fmax=sr // 2
#     )
#
#     melspec = np.log10(melspec + eps)
#
#     if melspec.shape[1] > T:
#         melspec = melspec[:, :T]
#
#     elif melspec.shape[1] < T:
#         melspec = np.pad(
#             melspec,
#             ((0, 0), (0, T - melspec.shape[1])),
#             mode="constant"
#         )
#
#     assert melspec.shape == (n_mel, T)
#
#     return melspec, hop
#
#
# def read_word_occurrences(words_file, selected_words):
#
#     occurrences = []
#     previous_timestamp = 0.0
#
#     with open(
#         words_file,
#         "r",
#         encoding="utf-8",
#         errors="replace"
#     ) as f:
#
#         for line in f:
#             line = line.strip()
#
#             if not line or line.startswith("#"):
#                 continue
#
#             if line.startswith((
#                 "signal ", "type ", "comment ", "color ",
#                 "font ", "separator ", "nfields "
#             )):
#                 continue
#
#             parts = line.split(None, 2)
#
#             if len(parts) < 3:
#                 continue
#
#             try:
#                 end_timestamp = float(parts[0])
#             except ValueError:
#                 continue
#
#             word = parts[2].split(";", 1)[0].strip()
#
#             if word.casefold() in selected_words:
#                 occurrences.append({
#                     "word": word,
#                     "start_timestamp": previous_timestamp,
#                     "end_timestamp": end_timestamp
#                 })
#
#             previous_timestamp = end_timestamp
#
#     return occurrences
#
#
# def process_words_file(words_file, selected_words):
#
#     wav_file = words_file.with_suffix(".wav")
#
#     if not wav_file.exists():
#         print(f"Missing WAV: {wav_file}")
#         return []
#
#     occurrences = read_word_occurrences(
#         words_file,
#         selected_words
#     )
#
#     if not occurrences:
#         return []
#
#     wav, sr = librosa.load(
#         str(wav_file),
#         sr=None
#     )
#
#     # Create output directory
#     output_dir = ROOT / "spectograms"
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     spectrograms = []
#
#     for occurrence in occurrences:
#
#         word = occurrence["word"]
#         start = occurrence["start_timestamp"]
#         end = occurrence["end_timestamp"]
#
#         if end <= start:
#             continue
#
#         start_sample = int(round(start * sr))
#         end_sample = int(round(end * sr))
#
#         word_audio = wav[start_sample:end_sample]
#
#         if len(word_audio) == 0:
#             continue
#
#         # Generate spectrogram
#         spec, hop = make_vhops(
#             word_audio,
#             sr,
#             win_length_ms=WIN_LENGTH_MS,
#             T=N_FRAMES,
#             n_mel=N_MEL,
#             strategy="truncate"
#         )
#
#         # Generate the same ID used by mock_scores_tmp
#         occurrence_id = get_occurrence_id(
#             words_file.parent,
#             start,
#             end
#         )
#
#         # Save spectrogram
#         output_file = output_dir / f"{occurrence_id}.npy"
#
#         np.save(output_file, spec)
#
#         spectrograms.append({
#             "id": occurrence_id,
#             "word": word,
#             "start_timestamp": start,
#             "end_timestamp": end,
#             "spectrogram": spec,
#             "hop": hop,
#             "wav_file": str(wav_file),
#             "spectrogram_file": str(output_file)
#         })
#
#     return spectrograms
#
#
# def main():
#
#     selected_words = load_top_words()
#
#     print(f"Loaded {len(selected_words)} selected words.")
#
#     words_files = list(ROOT.rglob("*.words"))
#
#     print(f"Found {len(words_files)} .words files.")
#
#     all_spectrograms = []
#
#     for words_file in words_files:
#
#         print(f"Processing: {words_file}")
#
#         try:
#             results = process_words_file(
#                 words_file,
#                 selected_words
#             )
#
#             all_spectrograms.extend(results)
#
#             print(f"  Saved {len(results)} spectrograms.")
#
#         except Exception as e:
#             print(f"  Error processing {words_file}: {e}")
#
#     print("\nFinished!")
#     print(f"Total spectrograms: {len(all_spectrograms)}")
#
#     return all_spectrograms
#
#
# if __name__ == "__main__":
#     spectrograms = main()
import pandas as pd

from pathlib import Path
from typing import Literal
import csv

import numpy as np
import librosa


ROOT = Path(__file__).resolve().parent / "corpus"

N_FRAMES = 50
N_MEL = 21
WIN_LENGTH_MS = 10
BATCH_SIZE = 1000


def get_occurrence_id(directory, start, end):
    relative_path = Path(directory).relative_to(ROOT)

    gender, speaker_id, recording_id = relative_path.parts[:3]

    start_str = f"{start:.3f}".replace(".", "")
    end_str = f"{end:.3f}".replace(".", "")

    return (
        f"{gender}_{speaker_id}_{recording_id}_"
        f"{start_str}_{end_str}"
    )


def load_top_words():
    csv_file = ROOT / "top_100_words_only.csv"

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        return {
            row["word"].strip().casefold()
            for row in reader
            if row.get("word")
        }


def determine_hop(wav, win, T):
    if len(wav) < win + T - 1:
        wav = np.pad(
            wav,
            (0, win + T - 1 - len(wav)),
            mode="constant"
        )

    return max(1, (len(wav) - win) // (T - 1))


def make_vhops(
    wav,
    sr,
    win_length_ms=10,
    T=50,
    n_mel=21,
    strategy: Literal["pad", "truncate"] = "truncate"
):
    eps = np.finfo(float).eps

    win = int(win_length_ms / 1000 * sr)

    min_length = win + (T - 1)

    if len(wav) < min_length:
        wav = np.pad(
            wav,
            (0, min_length - len(wav)),
            mode="constant"
        )

    hop = determine_hop(wav, win, T)

    melspec = librosa.feature.melspectrogram(
        y=wav,
        n_fft=win,
        win_length=win,
        hop_length=hop,
        n_mels=n_mel,
        sr=sr,
        center=False,
        fmax=sr // 2
    )

    melspec = np.log10(melspec + eps)

    if melspec.shape[1] > T:
        melspec = melspec[:, :T]

    elif melspec.shape[1] < T:
        melspec = np.pad(
            melspec,
            ((0, 0), (0, T - melspec.shape[1])),
            mode="constant"
        )

    assert melspec.shape == (n_mel, T)

    return melspec, hop


def read_word_occurrences(words_file, selected_words):

    occurrences = []
    previous_timestamp = 0.0

    with open(
        words_file,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as f:

        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith((
                "signal ", "type ", "comment ", "color ",
                "font ", "separator ", "nfields "
            )):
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
                occurrences.append({
                    "word": word,
                    "start_timestamp": previous_timestamp,
                    "end_timestamp": end_timestamp
                })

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
        existing_batches = list(
            self.output_dir.glob("batch_*.npz")
        )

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

        starts = [
            item["start_timestamp"]
            for item in self.buffer
        ]

        ends = [
            item["end_timestamp"]
            for item in self.buffer
        ]

        spectrograms = np.stack([
            item["spectrogram"]
            for item in self.buffer
        ]).astype(np.float32)

        hops = [
            item["hop"]
            for item in self.buffer
        ]

        wav_files = [
            item["wav_file"]
            for item in self.buffer
        ]

        output_file = (
            self.output_dir /
            f"batch_{self.batch_index:05d}.npz"
        )

        np.savez_compressed(
            output_file,
            ids=np.asarray(ids, dtype=str),
            words=np.asarray(words, dtype=str),
            starts=np.asarray(starts, dtype=np.float64),
            ends=np.asarray(ends, dtype=np.float64),
            spectrograms=spectrograms,
            hops=np.asarray(hops, dtype=np.int32),
            wav_files=np.asarray(wav_files, dtype=str)
        )

        print(
            f"Saved {output_file.name}: "
            f"{len(self.buffer)} occurrences"
        )

        self.total_saved += len(self.buffer)
        self.batch_index += 1

        for i, item in enumerate(self.buffer):
            self.index_records.append({
                "occurrence_id": item["id"],
                "word": item["word"],
                "batch_file": output_file.name,
                "index": i,
                "start_timestamp": item["start_timestamp"],
                "end_timestamp": item["end_timestamp"],
                "wav_file": item["wav_file"]
            })
        self.buffer.clear()

    def save_index(self):
            index_file = self.output_dir / "spectrogram_index.csv"

            new_index = pd.DataFrame(self.index_records)

            if index_file.exists():
                old_index = pd.read_csv(index_file)
                new_index = pd.concat(
                    [old_index, new_index],
                    ignore_index=True
                )

            new_index.drop_duplicates(
                subset=["occurrence_id"],
                keep="last",
                inplace=True
            )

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

    occurrences = read_word_occurrences(
        words_file,
        selected_words
    )

    if not occurrences:
        return 0

    wav, sr = librosa.load(
        str(wav_file),
        sr=None
    )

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
            strategy="truncate"
        )

        occurrence_id = get_occurrence_id(
            words_file.parent,
            start,
            end
        )

        writer.add({
            "id": occurrence_id,
            "word": word,
            "start_timestamp": start,
            "end_timestamp": end,
            "spectrogram": spec,
            "hop": hop,
            "wav_file": str(wav_file)
        })

        saved += 1

    return saved


def main():

    selected_words = load_top_words()

    print(f"Loaded {len(selected_words)} selected words.")

    words_files = list(ROOT.rglob("*.words"))

    print(f"Found {len(words_files)} .words files.")

    output_dir = ROOT / "spectograms"

    writer = SpectrogramBatchWriter(
        output_dir,
        batch_size=BATCH_SIZE
    )

    total_occurrences = 0

    try:
        for i, words_file in enumerate(words_files, 1):

            print(
                f"[{i}/{len(words_files)}] "
                f"Processing: {words_file}"
            )

            try:
                saved = process_words_file(
                    words_file,
                    selected_words,
                    writer
                )

                total_occurrences += saved

            except Exception as e:
                print(f"Error processing {words_file}: {e}")

    finally:
        writer.close()

    print("\nFinished!")
    print(f"Total occurrences processed: {total_occurrences}")


if __name__ == "__main__":
    main()
