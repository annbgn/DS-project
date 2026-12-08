from pathlib import Path
from collections import Counter
import re
import matplotlib.pyplot as plt

VOWELS = ["a", "e", "i", "o", "u"]


def count_words(folder, dict_form=True):
    counter = Counter()

    for path in Path(folder).iterdir():
        if not path.is_file():
            continue

        with path.open("r", encoding="utf-8", errors="ignore") as f:
            # header
            for _ in range(9):
                next(f, None)

            for line in f:
                if "<" in line or ">" in line:  # noises pauses etc
                    continue

                # trash stripping
                match = re.search(r"\b122\s+([^;]+);", line)
                if not match:
                    continue
                word = match.group(1).strip()
                # import pdb; pdb.set_trace()
                try:
                    if dict_form:
                        syllables = (
                            line.split(word + "; ", 1)[1].split(";", 1)[0].strip()
                        )  # i take one first option which is dictionary form
                    else:  # with dict_form = false there is a bug in index error in cases when someone pronounced a word as it should be pronounced in dict so they just dont include it in corpus and our parsing fails
                        syllables = (
                            line.split(word + "; ", 1)[1].split(";")[1].strip()
                        )  # this is what was actually pronounces
                except Exception as e:
                    import pdb

                    pdb.set_trace()
                    print(e)
                syllables = syllables.split()
                syllables_count = len(
                    [1 for x in syllables if any(v in x for v in VOWELS)]
                )
                if syllables_count > 1:
                    continue

                counter[word] += 1

    return counter


def get_words():
    folder = "./modified_dot_words_files"
    counter = count_words(folder)
    # for word, count in counter.most_common():
    #     print(f"{word}\t{count}")
    return counter


def plot(counter):

    # counter = counter.most_common(100)
    words, counts = zip(*counter.most_common(50))

    plt.bar(words, counts)

    plt.xlabel("Word")
    plt.ylabel("Frequency")

    plt.title("Word Frequency")

    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()
