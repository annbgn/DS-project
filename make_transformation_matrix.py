
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "corpus"

SCORES_FILE = ROOT / "mock_scores.npy"
SPECTROGRAM_DIR = ROOT / "spectograms"
OUTPUT_FILE = ROOT / "transformation_score.npy"

N_FRAMES = 50
N_MEL = 21
N_SCORE_FEATURES = 22


def load_mock_scores(filename):
    """
    Load flattened mock scores.

    Original shape:
        (occurrences, 50 * 25)

    Result:
        Dictionary:
            occurrence_id -> (50, 22)

    Removes:
        phoneme
        phone_start_timestamp
        phone_end_timestamp
    """

    raw = np.load(filename, allow_pickle=True)

    if raw.ndim != 2 or raw.shape[1] != N_FRAMES * 25:
        raise ValueError(
            f"Unexpected mock-score shape: {raw.shape}"
        )

    raw = raw.reshape(-1, N_FRAMES, 25)

    # Remove metadata columns.
    features = raw[:, :, 3:]

    # Encode categorical PanPhon features.
    df = pd.DataFrame(
        features.reshape(-1, 22)
    )

    df.replace({
        "+": 1.0,
        "-": -1.0,
        "0": 0.0
    }, inplace=True)

    df = df.apply(pd.to_numeric, errors="coerce")

    features = df.to_numpy(dtype=np.float64)
    features = features.reshape(-1, N_FRAMES, 22)

    # F0 is column 20 and may contain NaN.
    # Keep NaN here; handle missing values during alignment.
    if np.isnan(features[:, :, :20]).any():
        raise ValueError(
            "Unexpected missing values in PanPhon features."
        )

    print(
        f"Loaded mock scores: "
        f"{features.shape[0]} occurrences"
    )

    return features

def load_spectrograms(directory):
    """
    Load spectrogram batches.

    Duplicate occurrence IDs are skipped.
    The first occurrence is retained.

    Returns:
        Dictionary:
            occurrence_id -> (50, 21)
    """

    batch_files = sorted(
        Path(directory).glob("batch_*.npz")
    )

    if not batch_files:
        raise FileNotFoundError(
            f"No spectrogram batches found in {directory}"
        )

    spectrograms_by_id = {}

    duplicates = 0
    total_loaded = 0

    for batch_file in batch_files:

        print(f"Loading: {batch_file.name}")

        with np.load(batch_file) as data:

            specs = data["spectrograms"]
            ids = data["ids"]

        if specs.ndim != 3:
            raise ValueError(
                f"Unexpected spectrogram shape: {specs.shape}"
            )

        if specs.shape[1:] != (N_MEL, N_FRAMES):
            raise ValueError(
                f"Unexpected spectrogram shape: {specs.shape}"
            )

        specs = np.transpose(specs, (0, 2, 1))

        if len(ids) != len(specs):
            raise ValueError(
                f"ID count mismatch in {batch_file}"
            )

        for occurrence_id, spec in zip(ids, specs):

            occurrence_id = str(occurrence_id)
            total_loaded += 1

            if occurrence_id in spectrograms_by_id:
                duplicates += 1
                continue

            spectrograms_by_id[occurrence_id] = (
                spec.astype(np.float64)
            )

    print("\nSpectrogram loading summary:")
    print(f"Total loaded: {total_loaded}")
    print(f"Unique occurrences: {len(spectrograms_by_id)}")
    print(f"Duplicates skipped: {duplicates}")

    return spectrograms_by_id
def align_matrices(S, D):
    """
    Align matrices by occurrence order.

    IMPORTANT:
    This function assumes that mock-score occurrences
    and spectrogram occurrences have identical ordering.

    If mock_scores.npy does not contain occurrence IDs,
    exact alignment cannot be verified automatically.
    """

    if len(S) != len(D):
        raise ValueError(
            "Occurrence count mismatch:\n"
            f"Mock scores: {len(S)}\n"
            f"Spectrograms: {len(D)}"
        )

    S_aligned = []
    D_aligned = []

    removed = 0

    for score, spec in zip(S, D):

        if not np.isfinite(score).all():
            removed += 1
            continue

        if not np.isfinite(spec).all():
            removed += 1
            continue

        S_aligned.append(spec)
        D_aligned.append(score)

    if not S_aligned:
        raise ValueError("No valid aligned occurrences.")

    S_aligned = np.concatenate(S_aligned, axis=0)
    D_aligned = np.concatenate(D_aligned, axis=0)

    print(f"Removed occurrences: {removed}")
    print(f"Aligned S: {S_aligned.shape}")
    print(f"Aligned D: {D_aligned.shape}")

    return S_aligned, D_aligned


def calculate_transformation(S, D):
    """
    Solve:

        S @ T = D

    Primary approach:
        Cholesky decomposition of S.T @ S

    Fallback:
        SVD-based least squares.
    """

    if S.ndim != 2 or D.ndim != 2:
        raise ValueError("S and D must be 2D matrices.")

    if S.shape[0] != D.shape[0]:
        raise ValueError(
            f"Row mismatch: S={S.shape}, D={D.shape}"
        )

    if not np.isfinite(S).all() or not np.isfinite(D).all():
        raise ValueError("Matrices contain NaN or infinity.")

    print("\nMatrix dimensions:")
    print(f"S (spectrograms): {S.shape}")
    print(f"D (mock scores): {D.shape}")

    condition_number = np.linalg.cond(S)

    print(f"Condition number of S: {condition_number:.6e}")

    A = S.T @ S
    B = S.T @ D

    print("\nCalculating transformation matrix...")

    try:

        L = np.linalg.cholesky(A)

        Y = np.linalg.solve(L, B)

        T = np.linalg.solve(L.T, Y)

        print("Solved using Cholesky decomposition.")

    except np.linalg.LinAlgError:

        print("Cholesky failed. Using SVD least squares.")

        T, residuals, rank, singular_values = np.linalg.lstsq(
            S,
            D,
            rcond=None
        )

        print(f"Matrix rank: {rank}")

    return T


def main():

    parser = argparse.ArgumentParser(
        description="Calculate transformation from "
                    "spectrograms to mock scores."
    )

    parser.add_argument(
        "--scores",
        type=Path,
        default=SCORES_FILE,
        help="Path to mock_scores.npy"
    )

    parser.add_argument(
        "--spectrograms",
        type=Path,
        default=SPECTROGRAM_DIR,
        help="Directory containing spectrogram batches."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help="Output transformation matrix."
    )

    args = parser.parse_args()

    print("Loading mock scores...")
    D = load_mock_scores(args.scores)

    print("\nLoading spectrograms...")
    spectrograms = load_spectrograms(args.spectrograms)

    # IMPORTANT:
    # The original mock_scores.npy contains no occurrence IDs.
    # Therefore, this assumes its occurrence order matches
    # the order of the spectrogram batches.

    S = list(spectrograms.values())

    print("\nAligning matrices...")

    S, D = align_matrices(S, D)

    print("\nSolving S @ T = D...")

    T = calculate_transformation(S, D)

    reconstructed = S @ T

    mse = np.mean((reconstructed - D) ** 2)

    print("\nResults:")
    print(f"S shape: {S.shape}")
    print(f"D shape: {D.shape}")
    print(f"T shape: {T.shape}")
    print(f"Reconstruction MSE: {mse:.8f}")

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(args.output, T)

    print(f"\nTransformation saved to: {args.output}")


if __name__ == "__main__":
    main()
