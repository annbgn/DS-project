from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CSV_FILE = ROOT / "corpus" / "spectograms" / "spectrograms.csv"
OUTPUT_DIR = ROOT / "corpus" / "plots"

N_FRAMES = 50
N_MEL = 21


def plot_spectrograms():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clear_output_directory(OUTPUT_DIR)

    # Read CSV
    df = pd.read_csv(CSV_FILE)

    # First column contains occurrence IDs
    ids = df.iloc[:, 0].astype(str)
    matrix = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    expected_columns = N_FRAMES * N_MEL

    if matrix.shape[1] != expected_columns:
        raise ValueError(
            f"Expected {expected_columns} spectrogram values per row, "
            f"got {matrix.shape[1]}"
        )

    print(f"Loaded matrix: {matrix.shape}")

    # --------------------------------------------------
    # 1. Plot entire matrix
    # --------------------------------------------------

    plt.figure(figsize=(20, 12))

    plt.imshow(matrix, aspect="auto", cmap="gray", interpolation="nearest")

    plt.xlabel("Spectrogram features")
    plt.ylabel("Word occurrences")
    plt.title("Whole Spectrogram Matrix")

    plt.colorbar(label="Log Mel Energy")

    plt.tight_layout()

    whole_matrix_file = OUTPUT_DIR / "whole_matrix.png"

    plt.savefig(whole_matrix_file, dpi=200)
    plt.close()

    print(f"Saved: {whole_matrix_file}")

    # --------------------------------------------------
    # 2. Plot individual spectrograms
    # --------------------------------------------------

    for i, (occurrence_id, row) in enumerate(zip(ids, matrix)):

        # Flattened vector -> (21, 50)
        spectrogram = row.reshape(N_MEL, N_FRAMES)

        plt.figure(figsize=(10, 4))

        plt.imshow(
            spectrogram,
            aspect="auto",
            cmap="gray",
            origin="lower",
            interpolation="nearest",
        )

        plt.xlabel("Time frames")
        plt.ylabel("Mel frequency bands")
        plt.title(occurrence_id)

        plt.tight_layout()

        # Use occurrence ID as filename
        output_file = OUTPUT_DIR / f"{occurrence_id}.png"

        plt.savefig(output_file, dpi=150)
        plt.close()

        if (i + 1) % 100 == 0:
            print(f"Plotted {i + 1}/{len(matrix)} spectrograms")
        if i > 1000:
            break

    print("\nFinished!")
    print(f"Total spectrograms plotted: {len(matrix)}")
    print(f"Output directory: {OUTPUT_DIR}")


def clear_output_directory(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    for item in directory.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    print(f"Cleared output directory: {directory}")


if __name__ == "__main__":
    plot_spectrograms()
