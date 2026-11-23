from pathlib import Path


def sd_to_textgrid(sd_file, tg_file):
    intervals = []

    with open(sd_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Skip headers, comments, and blank lines
            if not line or line.startswith("#"):
                continue
            if line.startswith(("signal ", "type ", "comment ", "color ",
                                "font ", "separator ", "nfields ")):
                continue

            parts = line.split(None, 2)

            if len(parts) < 3:
                continue

            try:
                end = float(parts[0])
            except ValueError:
                continue

            # Remove the color field (122), leaving the label fields
            rest = parts[2]

            # Label is everything before the first semicolon
            label = rest.split(";", 1)[0].strip()

            intervals.append((end, label))

    if not intervals:
        raise ValueError("No intervals found")

    # The first timestamp is an end timestamp.
    # Assume the recording starts at 0.
    xmin = 0.0
    xmax = intervals[-1][0]

    # Build TextGrid
    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        '',
        f'xmin = {xmin}',
        f'xmax = {xmax}',
        'tiers? <exists>',
        'size = 1',
        'item []:',
        '    item [1]:',
        '        class = "IntervalTier"',
        '        name = "words"',
        f'        xmin = {xmin}',
        f'        xmax = {xmax}',
        f'        intervals: size = {len(intervals)}',
    ]

    previous_end = xmin

    for i, (end, label) in enumerate(intervals, 1):
        # Escape quotes for Praat
        label = label.replace('"', '""')

        lines.extend([
            f'        intervals [{i}]:',
            f'            xmin = {previous_end}',
            f'            xmax = {end}',
            f'            text = "{label}"',
        ])

        previous_end = end

    with open(tg_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    # corpus directory relative to the script location
    root = Path(__file__).resolve().parent / "corpus"

    # Find all .words files recursively
    words_files = list(root.rglob("*.words"))

    print(f"Found {len(words_files)} .words files.")

    for sd_file in words_files:
        # Same directory and filename, with .TextGrid extension
        tg_file = sd_file.with_name(sd_file.stem + "_words.TextGrid")

        try:
            sd_to_textgrid(sd_file, tg_file)
            print(f"Created: {tg_file}")
        except Exception as e:
            print(f"Error processing {sd_file}: {e}")

    print("Done!")


if __name__ == "__main__":
    main()