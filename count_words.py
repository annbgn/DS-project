
from pathlib import Path
from collections import Counter
import csv
import argparse

ROOT = Path(__file__).resolve().parent / "corpus"


def main(n=100):

    word_counter = Counter()

    # Recursively process all .words files
    for file_path in ROOT.rglob("*.words"):

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:

            for line in f:
                line = line.strip()

                if not line or line.startswith("#"):
                    continue

                parts = line.split(None, 2)

                if len(parts) < 3:
                    continue

                word = parts[2].split(";", 1)[0].strip()

                # Ignore annotations in angle brackets
                if word.startswith("<") and word.endswith(">"):
                    continue

                if word:
                    word_counter[word] += 1

    # Get top n words
    top_words = sorted(
        word_counter.items(),
        key=lambda x: (-x[1], x[0])
    )[:n]

    # File 1: words + counts
    with open(
        ROOT / f"top_{n}_words.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["word", "count"])
        writer.writerows(top_words)

    # File 2: words only
    with open(
        ROOT / f"top_{n}_words_only.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["word"])
        writer.writerows([[word] for word, count in top_words])

    print(f"Processed {sum(word_counter.values())} word occurrences.")
    print(f"Found {len(word_counter)} unique words.")
    print(f"Selected {len(top_words)} words.")
    print("Saved both CSV files in:", ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract the N most frequent words from the corpus."
    )

    parser.add_argument(
        "-n",
        type=int,
        default=100,
        help="Number of most frequent words to extract (default: 100)"
    )

    args = parser.parse_args()

    if args.n <= 0:
        parser.error("n must be a positive integer")

    main(args.n)
