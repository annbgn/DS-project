from pathlib import Path
from collections import defaultdict
import csv
import argparse

ROOT = Path(__file__).resolve().parent / "corpus"


def load_top_words(n):
    """Load selected words from CSV."""
    csv_file = ROOT / f"top_{n}_words_only.csv"

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row["word"] for row in reader]


def parse_words_file(file_path, selected_words):
    """Extract word occurrences, timestamps and syllables."""

    results = []
    previous_timestamp = 0.0

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:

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

            rest = parts[2]
            fields = [field.strip() for field in rest.split(";")]

            if len(fields) < 2:
                previous_timestamp = end_timestamp
                continue

            word = fields[0]
            syllables = fields[1]

            # Skip words not in our selection
            if word in selected_words:

                # Skip missing phonetic transcriptions
                if syllables and syllables.lower() != "null":

                    results.append(
                        {
                            "word": word,
                            "start_timestamp": previous_timestamp,
                            "end_timestamp": end_timestamp,
                            "syllables": syllables,
                        }
                    )

            previous_timestamp = end_timestamp

    return results


def main(n=100):

    selected_words = set(load_top_words(n))

    print(f"Loaded {len(selected_words)} selected words.")

    words_files = list(ROOT.rglob("*.words"))

    print(f"Found {len(words_files)} .words files.")

    # Group results by directory
    directory_results = defaultdict(list)

    for file_path in words_files:

        results = parse_words_file(file_path, selected_words)

        directory_results[file_path.parent].extend(results)

    # Save one CSV per directory
    for directory, results in directory_results.items():

        output_file = directory / "words_durations.csv"

        with open(output_file, "w", newline="", encoding="utf-8") as f:

            writer = csv.DictWriter(
                f, fieldnames=["word", "start_timestamp", "end_timestamp", "syllables"]
            )

            writer.writeheader()
            writer.writerows(results)

        print(f"Saved {len(results)} occurrences: {output_file}")

    print("Done!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Extract durations for the N most frequent words."
    )

    parser.add_argument(
        "-n",
        type=int,
        default=100,
        help="Number of top words to process (default: 100)",
    )

    args = parser.parse_args()

    if args.n <= 0:
        parser.error("n must be a positive integer")

    main(args.n)
