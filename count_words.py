from pathlib import Path
from collections import Counter
import csv

# Directory containing this script + /corpus
ROOT = Path(__file__).resolve().parent / "corpus"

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


# Get top 100 words
top_100 = sorted(
    word_counter.items(),
    key=lambda x: (-x[1], x[0])
)[:100]


# File 1: words + counts
with open(ROOT / "top_100_words.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["word", "count"])
    writer.writerows(top_100)


# File 2: words only
with open(ROOT / "top_100_words_only.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["word"])
    writer.writerows([[word] for word, count in top_100])


print(f"Processed {sum(word_counter.values())} word occurrences.")
print(f"Found {len(word_counter)} unique words.")
print("Saved both CSV files in:", ROOT)