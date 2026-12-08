from pathlib import Path
import pandas as pd
import numpy as np
import parselmouth
import numpy as np

# Cache audio analysis to avoid recalculating pitch and intensity
_audio_cache = {}

ROOT = Path(__file__).resolve().parent / "corpus"
N_FRAMES = 50
import csv
import panphon

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "corpus"
IPA_DICTIONARY = Path(__file__).resolve().parent / "words_ipa.csv"
N_FRAMES = 50
FEATURE_NAMES = [
    "syl",
    "son",
    "cons",
    "cont",
    "delrel",
    "lat",
    "nas",
    "strid",
    "voi",
    "sg",
    "cg",
    "ant",
    "cor",
    "distr",
    "lab",
    "hi",
    "lo",
    "back",
    "round",
    "tense",
    "feature_0",
    "feature_1",
    "feature_2",
    "feature_3",
]

# These four features will be removed after constructing the dataframe
FEATURES_TO_DROP = ["feature_0", "feature_1", "feature_2", "feature_3"]


# Load IPA dictionary once
def load_dictionary(filename):
    ipa_dict = {}

    with open(filename, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")

        for row in reader:
            if len(row) >= 3:
                word = row[1].strip().lower()
                pronunciations = row[2].strip()
                ipa_dict[word] = pronunciations.split(",")

    return ipa_dict


IPA_DICT = load_dictionary(IPA_DICTIONARY)
FEATURE_TABLE = panphon.FeatureTable()


def word_to_ipa(word):
    """Return the first IPA pronunciation of a word."""

    pronunciations = IPA_DICT.get(word.lower())

    if not pronunciations:
        return None

    return pronunciations[0].strip()


def word_to_vector(word):
    """Return PanPhon feature vectors for each IPA segment."""

    ipa = word_to_ipa(word)

    if not ipa:
        return None, None

    vectors = FEATURE_TABLE.word_to_vector_list(ipa)

    return ipa, vectors


def log_mismatch(word, phonemes, ipa, reason):
    """Append pronunciation mismatches to ptout.txt."""

    log_file = Path(__file__).resolve().parent / "ptout.txt"

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"Word: {word}\n")
        f.write(f"Phonemes: {phonemes}\n")
        f.write(f"IPA: {ipa}\n")
        f.write(f"Reason: {reason}\n")
        f.write("-" * 60 + "\n")


def interpolate_missing_f0(f0_values):
    """
    Replace None/NaN F0 values using the closest valid values
    on the left and right.

    If both neighbors exist, use their mean.
    If only one exists, use that one.
    If no valid values exist, use 0.
    """

    f0_values = np.array(f0_values, dtype=float)

    valid_indices = np.where(~np.isnan(f0_values))[0]

    # All values are missing
    if len(valid_indices) == 0:
        return np.zeros_like(f0_values)

    processed = f0_values.copy()

    for i in np.where(np.isnan(f0_values))[0]:

        # Closest valid value to the left
        left_indices = valid_indices[valid_indices < i]

        # Closest valid value to the right
        right_indices = valid_indices[valid_indices > i]

        left_value = f0_values[left_indices[-1]] if len(left_indices) > 0 else None

        right_value = f0_values[right_indices[0]] if len(right_indices) > 0 else None

        if left_value is not None and right_value is not None:
            processed[i] = (left_value + right_value) / 2

        elif left_value is not None:
            processed[i] = left_value

        elif right_value is not None:
            processed[i] = right_value

    return processed


def get_intensity_and_f0(
    word: str,
    start_timestamp: float,
    end_timestamp: float,
    directory,
    process_missing_f0: bool = True,
):
    """
    Extract F0 and intensity for a given word occurrence.

    Args:
        word: The word being pronounced.
        start_timestamp: Word start time in seconds.
        end_timestamp: Word end time in seconds.
        directory: Directory containing the corresponding .wav file.
                   Also used to determine gender (male/female).

    Returns:
        f0_values: NumPy array of 50 F0 values.
        intensity_values: NumPy array of 50 intensity values.
    """

    directory = Path(directory)

    # Determine gender from directory structure
    if "female" in [p.lower() for p in directory.parts]:
        pitch_floor = 75
        pitch_ceiling = 400

    elif "male" in [p.lower() for p in directory.parts]:
        pitch_floor = 50
        pitch_ceiling = 300

    else:
        raise ValueError(f"Cannot determine gender from directory: {directory}")

    # Find corresponding WAV file
    wav_files = list(directory.glob("*.wav"))

    if not wav_files:
        raise FileNotFoundError(f"No WAV file found in {directory}")

    if len(wav_files) == 1:
        wav_file = wav_files[0]
    else:
        # Prefer WAV matching the annotation filename
        matching_files = [
            f
            for f in wav_files
            if f.stem in {p.stem for p in directory.glob("*.words")}
        ]

        if len(matching_files) != 1:
            raise ValueError(f"Cannot uniquely identify WAV file in {directory}")

        wav_file = matching_files[0]

    # Load and analyze audio only once per recording
    cache_key = (str(wav_file), pitch_floor, pitch_ceiling)

    if cache_key not in _audio_cache:

        sound = parselmouth.Sound(str(wav_file))

        pitch = sound.to_pitch(
            time_step=0.01, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling
        )

        intensity = sound.to_intensity(
            time_step=None, minimum_pitch=100.0, subtract_mean=True
        )

        _audio_cache[cache_key] = (pitch, intensity)

    else:
        pitch, intensity = _audio_cache[cache_key]

    # Generate exactly 50 time points
    point_num = 50

    time_points = np.linspace(start_timestamp, end_timestamp, point_num)

    f0_values = np.array([pitch.get_value_at_time(t) for t in time_points], dtype=float)

    if process_missing_f0:
        f0_values = interpolate_missing_f0(f0_values)

    intensity_values = np.array([intensity.get_value(time=t) for t in time_points])

    return f0_values, intensity_values


def read_phones_file(phones_file):
    """
    Read .phones file and return phoneme intervals.

    Each timestamp represents the END of a phoneme.
    The start is the previous timestamp (or 0).
    """

    phones = []
    previous_timestamp = 0.0

    with open(phones_file, "r", encoding="utf-8", errors="replace") as f:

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

            phoneme = parts[2].strip()

            phones.append(
                {"phoneme": phoneme, "start": previous_timestamp, "end": end_timestamp}
            )

            previous_timestamp = end_timestamp

    return phones


def get_word_phonemes(phones, word_start, word_end):
    """
    Find all phonemes overlapping a word occurrence.

    Returns phonemes with their clipped durations
    inside the word boundaries.
    """

    word_phonemes = []

    for phone in phones:

        start = max(phone["start"], word_start)
        end = min(phone["end"], word_end)

        duration = end - start

        if duration > 0:

            word_phonemes.append(
                {
                    "phoneme": phone["phoneme"],
                    "start": start,
                    "end": end,
                    "duration": duration,
                }
            )

    return word_phonemes


def distribute_phonemes(word_phonemes, feature_vectors, n_frames=50):
    """
    Distribute phonemes and their feature vectors
    across exactly n_frames.

    Uses the largest remainder method.
    """

    if not word_phonemes:
        return None

    if len(word_phonemes) != len(feature_vectors):
        return None

    total_duration = sum(phone["duration"] for phone in word_phonemes)

    if total_duration <= 0:
        return None

    exact_counts = [
        phone["duration"] / total_duration * n_frames for phone in word_phonemes
    ]

    counts = [int(x) for x in exact_counts]

    remaining = n_frames - sum(counts)

    remainders = [exact_counts[i] - counts[i] for i in range(len(counts))]

    order = sorted(range(len(remainders)), key=lambda i: remainders[i], reverse=True)

    for i in order[:remaining]:
        counts[i] += 1

    # Construct frame-level data
    frames = []

    for phone, vector, count in zip(word_phonemes, feature_vectors, counts):

        for _ in range(count):

            frame = {
                "phoneme": phone["phoneme"],
                "phone_start_timestamp": phone["start"],
                "phone_end_timestamp": phone["end"],
            }

            for feature_name, feature_value in zip(FEATURE_NAMES, vector):
                frame[feature_name] = feature_value

            frames.append(frame)

    return frames


def process_directory(directory):

    durations_file = directory / "words_durations.csv"

    phones_files = list(directory.glob("*.phones"))

    if not phones_files:
        print(f"No .phones file found in {directory}")
        return []

    if len(phones_files) > 1:
        raise ValueError(f"Multiple .phones files in {directory}")

    phones = read_phones_file(phones_files[0])
    word_data = pd.read_csv(durations_file)

    occurrence_dataframes = []

    for _, row in word_data.iterrows():

        word = row["word"]
        word_start = float(row["start_timestamp"])
        word_end = float(row["end_timestamp"])

        if word_end <= word_start:
            continue

        # Find phonemes belonging to this word
        word_phonemes = get_word_phonemes(phones, word_start, word_end)

        if not word_phonemes:
            continue

        # Get IPA and PanPhon features
        ipa, feature_vectors = word_to_vector(word)

        phoneme_labels = [p["phoneme"] for p in word_phonemes]

        # Skip missing IPA
        if feature_vectors is None:
            log_mismatch(word, phoneme_labels, ipa, "No IPA pronunciation found")
            continue

        # Check number of IPA segments vs phonemes
        if len(feature_vectors) != len(word_phonemes):

            log_mismatch(
                word,
                phoneme_labels,
                ipa,
                f"IPA segments: {len(feature_vectors)}, "
                f"phonemes: {len(word_phonemes)}",
            )
            continue

        # Check feature vector dimensions
        if any(len(v) != len(FEATURE_NAMES) for v in feature_vectors):

            log_mismatch(
                word, phoneme_labels, ipa, "Unexpected PanPhon feature vector length"
            )
            continue

        # Distribute phonemes and features across 50 frames
        frames = distribute_phonemes(word_phonemes, feature_vectors, N_FRAMES)

        if frames is None or len(frames) != N_FRAMES:
            continue

        # Extract F0 and intensity
        f0_values, intensity_values = get_intensity_and_f0(
            word, word_start, word_end, directory
        )

        if len(f0_values) != N_FRAMES:
            raise ValueError(f"Incorrect F0 length for {word}")

        if len(intensity_values) != N_FRAMES:
            raise ValueError(f"Incorrect intensity length for {word}")

        # Create dataframe
        df = pd.DataFrame(frames)

        df["f0"] = f0_values
        df["intensity"] = intensity_values

        # Drop unwanted PanPhon features
        df.drop(columns=FEATURES_TO_DROP, inplace=True)
        relative_path = directory.relative_to(ROOT)

        gender, speaker_id, recording_id = relative_path.parts[:3]

        occurrence_id = (
            f"{gender}_{speaker_id}_{recording_id}_" f"{word_start:.3f}_{word_end:.3f}"
        ).replace(".", "")

        occurrence_dataframes.append(
            {
                "id": occurrence_id,
                "word": word,
                "start_timestamp": word_start,
                "end_timestamp": word_end,
                "dataframe": df,
            }
        )

    return occurrence_dataframes


def save_occurrences(occurrences, directory):
    output_dir = ROOT / "mock_scores_tmp"
    output_dir.mkdir(parents=True, exist_ok=True)

    directory = Path(directory)

    # Extract metadata from directory structure
    gender = directory.parts[-3]
    speaker_id = directory.parts[-2]
    recording_id = directory.parts[-1]

    for occurrence in occurrences:

        start = occurrence["start_timestamp"]
        end = occurrence["end_timestamp"]

        occurrence_id = (
            f"{gender}_{speaker_id}_{recording_id}_"
            f"{start:.3f}_{end:.3f}".replace(".", "")
        )

        filename = f"{occurrence_id}.csv"

        output_file = output_dir / filename

        occurrence["dataframe"].to_csv(output_file, index=False)


def save_flattened_occurrences(all_occurrences):

    output_file = ROOT / "mock_scores.npz"
    csv_file = ROOT / "mock_scores.csv"

    flattened_rows = []
    occurrence_ids = []

    for occurrence in all_occurrences:

        flattened = occurrence["dataframe"].to_numpy().flatten()

        flattened_rows.append(flattened)
        occurrence_ids.append(occurrence["id"])

    if not flattened_rows:
        print("No occurrences to save.")
        return

    matrix = np.stack(flattened_rows)

    # Save original NPZ (unchanged)
    np.savez_compressed(
        output_file, scores=matrix, ids=np.asarray(occurrence_ids, dtype=str)
    )

    # Save CSV
    df = pd.DataFrame(matrix)
    df.insert(0, "id", occurrence_ids)

    # Replace "+" with 1 and "-" with 0 for csv only
    df = df.replace({"+": 1, "-": 0})

    df.to_csv(csv_file, index=False)

    print(f"Saved scores: {matrix.shape}")
    print(f"Saved occurrence IDs: {len(occurrence_ids)}")
    print(f"NPZ output: {output_file}")
    print(f"CSV output: {csv_file}")


def main():

    durations_files = list(ROOT.rglob("words_durations.csv"))

    print(f"Found {len(durations_files)} words_durations.csv files.")

    all_occurrences = []

    for durations_file in durations_files:

        directory = durations_file.parent

        print(f"Processing: {directory}")

        try:
            # import pdb;pdb.set_trace()
            occurrences = process_directory(directory)

            all_occurrences.extend(occurrences)

            print(f"  Processed {len(occurrences)} occurrences.")

        except Exception as e:
            print(f"  Error: {e}")

    print(f"\nTotal word occurrences: {len(all_occurrences)}")

    # Flatten and combine all occurrences into one matrix
    save_flattened_occurrences(all_occurrences)


if __name__ == "__main__":
    main()
