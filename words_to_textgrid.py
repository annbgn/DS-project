from pathlib import Path
import re


def convert_sd_to_textgrid(sd_file, tg_file):
    entries = []

    with open(sd_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Ignore comments/header lines
            if not line or line.startswith("#"):
                continue

            # Match:
            # 0.102385 122 {B_TRANS}; B; B; null
            m = re.match(r"^([\d.eE+-]+)\s+\S+\s+(.+)$", line)

            if not m:
                continue

            time = float(m.group(1))
            rest = m.group(2)

            # Split the semicolon-separated fields
            fields = [x.strip() for x in rest.split(";")]

            if not fields:
                continue

            # First field is the label
            label = fields[0]

            # Remove surrounding { }
            if label.startswith("{") and label.endswith("}"):
                label = label[1:-1]

            entries.append((time, label))

    if not entries:
        raise ValueError("No annotations found")

    # Use the last annotation time as the TextGrid xmax.
    # You may want to replace this with the actual audio duration.
    xmax = entries[-1][0]

    # Generate intervals.
    intervals = []

    # Add an initial empty interval if annotations don't start at 0
    if entries[0][0] > 0:
        intervals.append((0.0, entries[0][0], ""))

    for i, (start, label) in enumerate(entries):
        if i + 1 < len(entries):
            end = entries[i + 1][0]
        else:
            end = xmax

        intervals.append((start, end, label))

    with open(tg_file, "w", encoding="utf-8") as f:
        f.write('File type = "ooTextFile"\n')
        f.write('Object class = "TextGrid"\n')
        f.write("\n")
        f.write("xmin = 0\n")
        f.write(f"xmax = {xmax}\n")
        f.write("tiers? <exists>\n")
        f.write("size = 1\n")
        f.write("item []:\n")
        f.write("    item [1]:\n")
        f.write('        class = "IntervalTier"\n')
        f.write('        name = "labels"\n')
        f.write("        xmin = 0\n")
        f.write(f"        xmax = {xmax}\n")
        f.write(f"        intervals: size = {len(intervals)}\n")

        for i, (start, end, label) in enumerate(intervals, 1):
            # TextGrid strings need quotes escaped
            label = label.replace("\\", "\\\\").replace('"', '\\"')

            f.write(f"        intervals [{i}]:\n")
            f.write(f"            xmin = {start}\n")
            f.write(f"            xmax = {end}\n")
            f.write(f'            text = "{label}"\n')


convert_sd_to_textgrid("./s01/s0101a/s0101a.words", "s0101.TextGrid")
