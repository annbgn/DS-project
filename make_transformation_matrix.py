
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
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
    "f0",
    "intensity"
]

ROOT = Path(__file__).resolve().parent / "corpus"

SCORES_FILE = ROOT / "mock_scores.npz"
SPECTROGRAM_DIR = ROOT / "spectograms"
OUTPUT_FILE = ROOT / "transformation_score.npy"

N_FRAMES = 50
N_MEL = 21
N_SCORE_FEATURES = 22
N_ORIGINAL_FEATURES = 25


def load_mock_scores(filename):  # todo cache me
    """
    Load mock scores and occurrence IDs.

    Expected NPZ contents:
        scores: (occurrences, 1250)
        ids:    (occurrences,)

    Returns:
        Dictionary:
            occurrence_id -> (50, 22)

    Removes the first three metadata columns:
        phoneme
        phone_start_timestamp
        phone_end_timestamp
    """

    data = np.load(filename, allow_pickle=True)

    if "scores" not in data or "ids" not in data:
        raise ValueError(
            "Mock scores NPZ must contain 'scores' and 'ids'."
        )

    raw = data["scores"]
    ids = data["ids"]

    if raw.ndim != 2 or raw.shape[1] != N_FRAMES * N_ORIGINAL_FEATURES:
        raise ValueError(
            f"Unexpected mock-score shape: {raw.shape}. "
            f"Expected (*, {N_FRAMES * N_ORIGINAL_FEATURES})."
        )

    if len(raw) != len(ids):
        raise ValueError(
            f"Mock score ID count mismatch: "
            f"{len(ids)} IDs, {len(raw)} score occurrences."
        )

    # Reconstruct individual occurrences.
    raw = raw.reshape(
        -1,
        N_FRAMES,
        N_ORIGINAL_FEATURES
    )

    # Remove metadata columns.
    features = raw[:, :, 3:]

    # Encode categorical PanPhon values.
    df = pd.DataFrame(
        features.reshape(-1, N_SCORE_FEATURES)
    )

    df.replace({
        "+": 1.0,
        "-": -1.0,
        "0": 0.0
    }, inplace=True)

    df = df.apply(pd.to_numeric, errors="coerce")

    features = df.to_numpy(dtype=np.float64)

    features = features.reshape(
        -1,
        N_FRAMES,
        N_SCORE_FEATURES
    )

    scores_by_id = {}

    duplicates = 0

    for occurrence_id, occurrence_features in zip(ids, features):

        occurrence_id = str(occurrence_id).strip()

        if occurrence_id in scores_by_id:
            duplicates += 1
            continue

        # PanPhon features are columns 0-19.
        if not np.isfinite(occurrence_features[:, :20]).all():
            continue

        scores_by_id[occurrence_id] = occurrence_features

    print("\nMock scores loading summary:")
    print(f"Total occurrences: {len(raw)}")
    print(f"Unique valid occurrences: {len(scores_by_id)}")
    print(f"Duplicate IDs skipped: {duplicates}")

    return scores_by_id


def load_spectrograms(directory):   # todo cache me
    """
    Load spectrogram batches.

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
                f"Unexpected spectrogram shape: {specs.shape}. "
                f"Expected (*, {N_MEL}, {N_FRAMES})."
            )

        if len(ids) != len(specs):
            raise ValueError(
                f"ID count mismatch in {batch_file}"
            )

        # (occurrences, 21, 50)
        # ->
        # (occurrences, 50, 21)
        specs = np.transpose(specs, (0, 2, 1))

        for occurrence_id, spec in zip(ids, specs):

            occurrence_id = str(occurrence_id).strip()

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
    print(f"Duplicate IDs skipped: {duplicates}")

    return spectrograms_by_id


def align_matrices(scores_by_id, spectrograms_by_id):
    """
    Align datasets using occurrence IDs.

    S = spectrograms
    D = mock scores

    Each occurrence contributes 50 frame-level rows.

    Returns:
        S: (N, 21)
        D: (N, 22)
    """

    score_ids = set(scores_by_id)
    spectrogram_ids = set(spectrograms_by_id)

    common_ids = score_ids & spectrogram_ids

    scores_only = score_ids - spectrogram_ids
    spectrograms_only = spectrogram_ids - score_ids

    print("\nAlignment summary:")
    print(f"Mock score occurrences: {len(score_ids)}")
    print(f"Spectrogram occurrences: {len(spectrogram_ids)}")
    print(f"Matching occurrences: {len(common_ids)}")
    print(f"Only in mock scores: {len(scores_only)}")
    print(f"Only in spectrograms: {len(spectrograms_only)}")

    if not common_ids:
        raise ValueError(
            "No matching occurrence IDs found."
        )

    S_occurrences = []
    D_occurrences = []

    # Preserve the insertion order of mock scores.
    for occurrence_id, score in scores_by_id.items():

        if occurrence_id not in spectrograms_by_id:
            continue

        spec = spectrograms_by_id[occurrence_id]

        if score.shape != (N_FRAMES, N_SCORE_FEATURES):
            raise ValueError(
                f"Unexpected score shape for {occurrence_id}: "
                f"{score.shape}"
            )

        if spec.shape != (N_FRAMES, N_MEL):
            raise ValueError(
                f"Unexpected spectrogram shape for {occurrence_id}: "
                f"{spec.shape}"
            )

        S_occurrences.append(spec)
        D_occurrences.append(score)

    # Flatten occurrences vertically into frame-level matrices.
    S = np.concatenate(S_occurrences, axis=0)
    D = np.concatenate(D_occurrences, axis=0)

    print("\nMatrices before cleaning:")
    print(f"S (spectrograms): {S.shape}")
    print(f"D (mock scores): {D.shape}")

    # Remove invalid frame pairs.
    valid_rows = (
        np.isfinite(S).all(axis=1) &
        np.isfinite(D).all(axis=1)
    )

    removed = len(valid_rows) - valid_rows.sum()

    S = S[valid_rows]
    D = D[valid_rows]

    print(f"\nInvalid frame pairs removed: {removed}")
    print(f"Final S shape: {S.shape}")
    print(f"Final D shape: {D.shape}")

    if len(S) == 0:
        raise ValueError("No valid aligned frames remain.")

    return S, D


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

    print(
        f"Condition number of S: {condition_number:.6e}"
    )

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

def evaluate_transformation(actual, predicted):

    results = []

    for i, feature_name in enumerate(FEATURE_NAMES):

        y_true = actual[:, i]
        y_pred = predicted[:, i]

        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        results.append({
            "feature": feature_name,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2,
            "actual_mean": np.mean(y_true),
            "actual_std": np.std(y_true),
            "predicted_mean": np.mean(y_pred),
            "predicted_std": np.std(y_pred)
        })

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 120)
    print("PER-FEATURE REGRESSION METRICS")
    print("=" * 120)

    print(results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    ))

    print("\nOVERALL METRICS")
    print("-" * 60)

    print(f"Mean MSE:  {results_df['MSE'].mean():.6f}")
    print(f"Mean RMSE: {results_df['RMSE'].mean():.6f}")
    print(f"Mean R2:   {results_df['R2'].mean():.6f}")

    return results_df

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Calculate the linear transformation from "
            "spectrograms to mock phonetic/acoustic scores."
        )
    )

    parser.add_argument(
        "--scores",
        type=Path,
        default=SCORES_FILE,
        help="Path to mock_scores.npz."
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

    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    print("\nLoading mock scores...")
    scores_by_id = load_mock_scores(args.scores)

    print("\nLoading spectrograms...")
    spectrograms_by_id = load_spectrograms(
        args.spectrograms
    )

    print("\n" + "=" * 60)
    print("ALIGNING DATASETS")
    print("=" * 60)

    S, D = align_matrices(
        scores_by_id,
        spectrograms_by_id
    )

    print("\n" + "=" * 60)
    print("SOLVING S @ T = D")
    print("=" * 60)

    T = calculate_transformation(S, D)
    # Generate predictions
    predicted = S @ T

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    print(f"S shape: {S.shape}")
    print(f"D shape: {D.shape}")
    print(f"T shape: {T.shape}")

    # Evaluate individual target features
    metrics = evaluate_transformation(D, predicted)

    # Print transformation matrix
    print("\n" + "=" * 60)
    print("TRANSFORMATION MATRIX (T)")
    print("=" * 60)

    np.set_printoptions(
        precision=6,
        suppress=True,
        linewidth=200
    )

    # print(T)
    T_df = pd.DataFrame(
        T,
        index=[f"mel_{i + 1}" for i in range(T.shape[0])],
        columns=FEATURE_NAMES
    )

    print("\n" + "=" * 120)
    print("TRANSFORMATION MATRIX (T)")
    print("=" * 120)

    print(T_df.to_string(
        float_format=lambda x: f"{x:.6f}"
    ))

    # Save a labelled CSV version as well
    T_df.to_csv(
        args.output.with_name("transformation_score_labelled.csv")
    )


    # Save metrics
    metrics_file = args.output.parent / "transformation_metrics.csv"
    metrics.to_csv(metrics_file, index=False)

    print(f"\nMetrics saved to: {metrics_file}")



if __name__ == "__main__":
    main()
