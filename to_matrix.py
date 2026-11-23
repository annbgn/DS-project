import numpy as np
import pandas as pd

from extract_freq_words import get_words
from to_phones import word_to_vector

feature_names = [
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
    "feature_0",
    "feature_1",
    "feature_2",
    "feature_3",
    "intensity",
    "f0"
]


def phones_to_dataframe(phone_vectors, intensity:list, f0:list, n_rows=50):
    """
    Convert phone feature vectors into a DataFrame.

    Each phone occupies approximately the same number of rows.
    The result always has n_rows rows and 24 feature columns.
    """

    n_phones = len(phone_vectors)

    if n_phones == 0:
        raise ValueError("Word has no phones")

    # Make sure every phone has 24 features
    for i, vector in enumerate(phone_vectors):
        if len(vector) != 24:
            raise ValueError(
                f"Phone {i} has {len(vector)} features, expected 24"
            )

    # Divide n_rows as evenly as possible between phones
    base_rows = n_rows // n_phones
    remainder = n_rows % n_phones

    rows_per_phone = [
        base_rows + (1 if i < remainder else 0)
        for i in range(n_phones)
    ]

    matrix = []

    for vector, n in zip(phone_vectors, rows_per_phone):
        matrix.extend([vector] * n)
    matrix = np.stack(matrix, intensity, f0)
    df = pd.DataFrame(matrix, columns=feature_names)
    df = df.drop(columns=[    "feature_0",
    "feature_1",
    "feature_2",
    "feature_3",])

    import pdb; pdb.set_trace()

    return df
