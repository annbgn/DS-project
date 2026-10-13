import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def plot_feature_heatmap(df):
    """
    Plot a heatmap from a DataFrame.

    '+'  -> black
    '-'  -> white
    other -> blue
    """

    # Convert values to numeric categories
    # 0 = '-'
    # 1 = 'other'
    # 2 = '+'
    data = df.map(
        lambda x: 2 if x == '+'
        else 0 if x == '-'
        else 1
    ).values

    # White, blue, black
    cmap = ListedColormap([
        "white",  # -
        "blue",   # other
        "black"   # +
    ])

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.imshow(
        data,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap
    )

    # Feature names on x-axis
    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=90)

    # Time/sample rows on y-axis
    ax.set_yticks(np.arange(len(df)))
    ax.set_ylabel("Normalized time")

    ax.set_xlabel("Articulatory features")

    plt.tight_layout()
    plt.show()
