import os
import parselmouth
import numpy as np


def get_intensity_and_f0(
    word: str, gender_dir="female"
):  # for now gender is hardcoded for teseting on 1st user but we can use what jules sent later

    if gender_dir == "female":
        pitch_floor = 75
        pitch_ceiling = 400
    else:
        pitch_floor = 50
        pitch_ceiling = 300

    textgrid_file = "./s01/s0101a/s0101a_words.TextGrid"  # hardcode

    file_name = textgrid_file.replace(".TextGrid", "")
    wav_file = "/Users/anna/projects/uni/julia_work/py_scripts/s01/s0101a/s0101a.wav"  # hardcode
    words_path = (
        "/Users/anna/projects/uni/julia_work/py_scripts/s01/s0101a/s0101a.words"
    )
    sound = parselmouth.Sound(wav_file)

    pitch = sound.to_pitch(
        time_step=0.01, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling
    )
    intensity = sound.to_intensity(
        time_step=None, minimum_pitch=100.0, subtract_mean=True
    )
    # import pdb;pdb.set_trace()

    start_time, end_time = find_word_times(words_path, word)

    point_num = 50
    time_points = np.linspace(start_time, end_time, point_num)
    pitch_values = []
    intensity_values = []
    for time_point in time_points:
        f0 = pitch.get_value_at_time(time_point)
        pitch_values.append(f0)
        intensity_value = intensity.get_value(time=time_point)
        intensity_values.append(intensity_value)

    return pitch_values, intensity_values


def find_word_times(
    annotation_path, target_word
):  # later mabe adjust it to get all word occurances from all files?
    """
    Returns (start_time, end_time).
    """
    previous_time = 0.0

    with open(annotation_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Skip headers and empty lines
            if not line or line.startswith("#") or line.startswith("comment"):
                continue
            if line.startswith(
                ("signal ", "type ", "color ", "font ", "separator ", "nfields ")
            ):
                continue

            # Example:
            # 32.622045 122 okay; ow k ey; k ay; NN
            parts = line.split(None, 2)
            if len(parts) < 3:
                continue

            try:
                end_time = float(parts[0])
            except ValueError:
                continue

            # The word is the first field after the color
            word = parts[2].split(";")[0].strip()

            if word.casefold() == target_word.casefold():
                return previous_time, end_time

            previous_time = end_time

    raise ValueError(f"Word '{target_word}' not found in {annotation_path}")
