Writing

# Corpus Analysis


## TLDR
- get corpora and put it into structure u need
- run count_words.py -n=10
- create textgrid files (words_to_textgrid_no_bugs.py)
- run get_word_durations.py (-n=10)
- create_mock_scores.py 
- make_spectrograms.py (-n=10) (takes a couple of mins and generates 300+ files with batches)

## Step 0 – Download and prepare corpora

- Download the corpora.
- Unzip all downloaded archives.
- Organize the extracted files into two directories: `male/` and `female/`.
- Preserve the original directory structure inside both folders.

The expected structure is:


```text
project/
├── corpus/
│   ├── male/
│   │   ├── s01/
│   │   ├── s02/
│   │   └── ...
│   ├── female/
│   │   ├── s01/
│   │   ├── s02/
│   │   └── ...
│   ├── top_100_words.csv
│   └── top_100_words_only.csv
├── script.py
└── README.md
```

## Step 1 – Parse corpora and extract frequent words

- Recursively process all `.words` files in both `male/` and `female/`.
- Extract words from the annotation files.
- Ignore annotations enclosed in angle brackets (e.g., `<SIL>`, `<NOISE>`, `<IVER>`).
- Count the occurrences of each word using Python's `Counter`.
- Sort words by frequency in descending order.
- Export the 100 most frequent words into two CSV files:
  - `top_100_words.csv` – words and their frequencies.
  - `top_100_words_only.csv` – words only.


### TODO 1 – Zipf's law visualization

- Add a plot showing word frequency distribution.
- Visualize word rank against word frequency.
- Consider using logarithmic scales on both axes to investigate Zipf's law.

### TODO 2 – Restrict selection to two-syllable words

- Modify the parsing script to include only two-syllable words in the selection.
- Use the next column in the `.words` files (phonetic transcription) to determine the number of syllables.
- Investigate the number of spaces in that column as a possible way to identify two-syllable words.
- Validate the approach against actual phonetic transcriptions before applying the filter.
- Recalculate word frequencies and export the updated top 100 words.

## Step 2 – Convert .words files to TextGrid
- Recursively find all .words files in the corpus.
- Convert each file into a Praat .TextGrid file.
- Save the resulting TextGrid in the same directory as the original .words file.
- Preserve the original filename, adding _words.TextGrid as the extension.

Example:
```text
s0101a.words
s0101a_words.TextGrid
```

### TODO 3 – We forgot why we need typegrid!


## Step 3 – Extract phoneme features, F0 and intensity

The goal is to create a separate 50-frame dataframe for every occurrence of a selected word, combining phonetic, temporal and acoustic features.

### 3.1 – Read word occurrences

- Recursively find all `words_durations.csv` files inside `corpus/`.
- Each file contains:
  - `word`
  - `start_timestamp`
  - `end_timestamp`
  - `syllables`
- Read the corresponding `.phones` file from the same directory.
- Use consecutive timestamps in `.phones` to determine phoneme start and end times.

### 3.2 – Match phonemes to words

- For each word occurrence, identify all phonemes overlapping its start and end timestamps.
- Calculate the duration of each phoneme within the word boundaries.
- Calculate the percentage of the total word duration occupied by each phoneme.

### 3.3 – Extract PanPhon features

- Load `words_ipa.csv`, which contains word-to-IPA pronunciations.
- Use the first available IPA pronunciation for each word.
- Convert IPA segments into phonetic feature vectors using the PanPhon library.
- Each IPA segment should correspond to one phoneme from the `.phones` annotation.
- If the number of IPA segments does not match the number of annotated phonemes:
  - Skip that word occurrence.
  - Log the word, phonemes and IPA transcription to `ptout.txt`.
- Each occurrence of a phoneme receives the same PanPhon feature vector.

PanPhon features:

python

```python
[
    "syl", "son", "cons", "cont", "delrel",
    "lat", "nas", "strid", "voi", "sg", "cg",
    "ant", "cor", "distr", "lab", "hi", "lo",
    "back", "round", "tense",
    "feature_0", "feature_1", "feature_2", "feature_3"
]
```

The four additional features (`feature_0` through `feature_3`) are dropped from the final dataframe.

### 3.4 – Normalize each word occurrence to 50 frames

- Create a separate dataframe containing exactly 50 rows for each word occurrence.
- Distribute the 50 rows among phonemes according to their relative duration.
- Longer phonemes receive more rows than shorter phonemes.
- Use the largest remainder method to ensure exactly 50 rows.
- Repeat each phoneme's PanPhon features across all frames assigned to that phoneme.
- Retain phoneme start and end timestamps.

### 3.5 – Extract acoustic features

Use Praat through the Parselmouth library to extract:

- F0 (fundamental frequency).
- Intensity.

For each word occurrence:

- Sample 50 equally spaced time points between the word's start and end timestamps.
- Return two arrays, each containing exactly 50 values.
- Add these arrays to the corresponding dataframe.

**Missing F0 value processing:**

- F0 values that cannot be detected may be returned as missing (`None`/`NaN`).
- By default, missing F0 values are replaced using the closest valid values on their left and right:
  - If valid values exist on both sides, replace the missing value with their arithmetic mean.
  - If only one valid neighboring value exists, use that value.
  - If no valid F0 values exist in the entire array, replace all missing values with `0`.
- This processing ensures that the resulting F0 array contains no missing values.
- Original, unprocessed F0 values can optionally be retrieved by disabling missing-value processing (`process_missing_f0=False`).

Gender-specific pitch boundaries:

| Gender | Pitch floor | Pitch ceiling |
| --- | --- | --- |
| Female | 75 Hz | 400 Hz |
| Male | 50 Hz | 300 Hz |

Pitch and intensity calculations are cached per audio recording to avoid repeated calculations.

### 3.6 – Final dataframe structure

Each word occurrence has its own dataframe with 50 rows and 25 columns:

| Column | Description |
| --- | --- |
| phoneme | Phoneme being pronounced |
| phone\_start\_timestamp | Phoneme start timestamp |
| phone\_end\_timestamp | Phoneme end timestamp |
| syl | Syllabic feature |
| son | Sonorant feature |
| cons | Consonantal feature |
| cont | Continuant feature |
| delrel | Delayed release |
| lat | Lateral feature |
| nas | Nasal feature |
| strid | Strident feature |
| voi | Voicing |
| sg | Spread glottis |
| cg | Constricted glottis |
| ant | Anterior |
| cor | Coronal |
| distr | Distributed |
| lab | Labial |
| hi | High |
| lo | Low |
| back | Back |
| round | Rounded |
| tense | Tense |
| f0 | Fundamental frequency |
| intensity | Intensity |

### 3.7 – Save dataframes

- Create the output directory `corpus/mock_scores_tmp/` if it does not exist.
- Save each word occurrence as an individual CSV file.
- Use the word and its start timestamp to identify the occurrence.
- Sanitize filenames to replace invalid filename characters (e.g., apostrophes and punctuation) with underscores.
- Include a unique index in filenames to avoid collisions.
- Each CSV contains one word occurrence with exactly 50 rows and 25 columns.
- Existing CSV files in `mock_scores_tmp/` are removed before generating new results.

Example:
```text
corpus/
├── male/
├── female/
└── mock_scores_tmp/
    ├── okay_32.622_0.csv
    ├── um_44.947_1.csv
    ├── i_m_45.501_2.csv
    └── ...
```

### Important implementation notes

- F0 can contain NaN values in unvoiced regions.
- Phoneme intervals are clipped to word boundaries when calculating their durations.
- The current IPA-to-phoneme matching checks segment counts but does not yet verify phonetic identity or ordering.
- Directories with multiple `.phones` files require reliable matching to the corresponding recording.



## Step 4 – Generate and store time-normalized mel spectrograms

The goal is to generate a time-normalized mel spectrogram for every occurrence of a selected word, using its corresponding audio segment.

### 4.1 – Find word occurrences

- Read `corpus/top_100_words_only.csv` to obtain the selected vocabulary.
- Recursively find all `.words` files in the corpus.
- Find the corresponding `.wav` file in the same directory.
- Identify every occurrence of a selected word.
- Calculate word start and end timestamps using consecutive timestamps in `.words` files.

### 4.2 – Extract audio segments

- Load each WAV file using Librosa:

python

```python
wav, sr = librosa.load(wav_path, sr=None)
```

- Cut the audio using the word's start and end timestamps.
- Process only occurrences of words from the selected vocabulary.

### 4.3 – Generate time-normalized spectrograms

Use `make_vhops()` to generate mel spectrograms with the following parameters:

| Parameter | Value |
| --- | --- |
| Window length | 10 ms |
| Time frames | 50 |
| Mel frequency bands | 21 |
| Total values | 1,050 |
| Strategy | truncate |
| Energy representation | log10 |

- Normalize every word occurrence to exactly 50 time frames.
- Each spectrogram is stored as a `(21, 50)` matrix.
- Keep the original word and timestamp metadata.

### 4.4 – Visualize spectrograms

- Implement `visualize_spectrogram()` to display individual spectrograms.
- Reshape flattened arrays into `(21, 50)` matrices before visualization, if necessary.
- Display time on the horizontal axis and mel frequency bands on the vertical axis.

### 4.5 – Store spectrograms in batches

Instead of saving every spectrogram as an individual file, collect them into batches.

- Save spectrograms under `corpus/spectograms/`.
- Each batch contains up to 1,000 word occurrences.
- Use NumPy's compressed `.npz` format.
- Each batch stores:
  - `ids` – unique occurrence IDs.
  - `words` – original words.
  - `starts` – start timestamps.
  - `ends` – end timestamps.
  - `spectrograms` – spectrogram matrices of shape `(N, 21, 50)`.
  - `hops` – hop lengths.
  - `wav_files` – original WAV file paths.

Example directory structure:

text

```text
corpus/
└── spectograms/
    ├── batch_00000.npz
    ├── batch_00001.npz
    ├── batch_00002.npz
    └── spectrogram_index.csv
```

### 4.6 – Create a metadata index

Create `corpus/spectograms/spectrogram_index.csv` to keep track of where each occurrence is stored.

The index contains:

| Column | Description |
| --- | --- |
| `occurrence_id` | Unique ID of the word occurrence |
| `word` | Word being pronounced |
| `batch_file` | Name of the batch containing the spectrogram |
| `index` | Position of the spectrogram inside the batch |
| `start_timestamp` | Word start timestamp |
| `end_timestamp` | Word end timestamp |
| `wav_file` | Original WAV file path |

The occurrence ID follows this template:

text

```text
{gender}_{speaker_id}_{recording_id}_{start}_{end}
```

For example:

text

```text
female_s01_s0101a_32216_32622
```

The same ID is used when saving the corresponding dataframe under `corpus/mock_scores_tmp/`.

This allows us to match every spectrogram with its corresponding dataframe without relying on file ordering.

### TODO 4 – Improve dataset storage and matching

- Convert individual dataframe CSV files in `mock_scores_tmp` into batched storage.
- Ensure the metadata index is robust to interrupted processing and reruns.
- Eventually create a master metadata file linking every occurrence to both its dataframe and spectrogram.

## Step 5 – Find a linear transformation between spectrograms and phonetic/acoustic features

The goal is to investigate whether we can find a linear transformation that maps mel spectrograms to the phonetic and acoustic features extracted in Step 3.

### 5.1 – Mathematical formulation

We assume that the relationship between spectrograms and target features can be approximated by a linear transformation:

$$
S T \approx D
$$

Where:

- $S$: Spectrogram matrix.
- $T$: Unknown transformation matrix.
- $D$: Target feature matrix containing phonetic and acoustic features.

For our current data:

| Matrix | Expected shape | Description |
| --- | --- | --- |
| S | (50, 21) | 50 time frames × 21 mel frequency bands |
| T | (21, 25) | Transformation matrix |
| D | (50, 25) | 50 time frames × 25 target features |

The number of rows in S and D must be equal because they represent the same 50 normalized time frames.

S and D do not need to be square or have the same number of columns.

### 5.2 – Calculate the transformation matrix

Using the Ordinary Least Squares (OLS) approach, we minimize:

$$
\min_T \|ST-D\|_F^2
$$

The normal-equation solution is:

$$
T = (S^T S)^{-1} S^T D
$$

Instead of explicitly calculating the inverse, we solve the equivalent linear system:

$$
(S^T S)T = S^T D
$$

### 5.3 – Numerical solution

The implementation in `find_transformation.py` uses two approaches.

**Primary approach: Cholesky decomposition**

We define:

$$
A = S^T S
$$

Then decompose:

$$
A = LL^T
$$

And solve the two systems:

$$
LY = S^T D
$$

$$
L^T T = Y
$$

This avoids explicitly calculating the inverse matrix.

**Fallback approach: SVD-based least squares**

If Cholesky decomposition fails, use:

python

```python
T, residuals, rank, singular_values = np.linalg.lstsq(
    S, D, rcond=None
)
```

This approach can handle rank-deficient matrices and return a minimum-norm least-squares solution.

### 5.4 – Validate input matrices

Before calculating T:

- Both S and D must be two-dimensional matrices.
- Both matrices must have the same number of rows.
- Neither matrix can be empty.
- Neither matrix can contain NaN or infinite values.
- Report matrix dimensions before computation.

### 5.5 – Numerical concerns

There are several mathematical and numerical issues to consider.

**1\. Matrix invertibility**

- S does not need to be square.
- The matrix $S^T S$ must be positive definite for Cholesky decomposition.
- If columns of S are linearly dependent, $S^T S$ can be singular.
- Cholesky does not solve singularity; it requires positive definiteness.
- SVD-based least squares is used as a fallback.

**2\. Numerical stability**

- Forming $S^T S$ squares the condition number of S.
- Poorly conditioned matrices can lead to inaccurate estimates.
- Calculate and report the condition number of S.
- Consider using SVD directly if numerical instability becomes an issue.

**3\. Feature scaling**

Our target dataframe contains different types of features:

- PanPhon articulatory features.
- F0 (fundamental frequency).
- Intensity.

These features have different numerical ranges.

Investigate standardizing or normalizing the columns of D before estimating T.

Any scaling parameters must be calculated using training data only and retained for transforming test data.

**4\. Categorical and articulatory features**

Some target features are categorical or discrete, while others are continuous.

Investigate whether a linear transformation is appropriate for all features or whether separate approaches are needed.

**5\. Missing values**

F0 can contain NaN values in unvoiced regions.

Investigate how to handle missing values before fitting the transformation. Do not blindly replace missing F0 values with zero, because zero is not equivalent to an unvoiced observation.

**6\. Overfitting and evaluation**

- Do not evaluate the transformation exclusively on the observations used to estimate T.
- Split observations into training and test sets.
- Estimate T using training data.
- Evaluate reconstruction/prediction error on unseen test observations.
- Consider cross-validation if sufficient observations are available.

### 5.6 – Matching spectrograms and dataframes

Before estimating the actual transformation, we need to establish a reliable correspondence between spectrograms and their respective word-occurrence dataframes.

Both datasets should retain:

- Word.
- Recording filename.
- Start timestamp.
- End timestamp.
- Speaker gender or directory information.

The recording filename and timestamps should be used to identify matching word occurrences.

Both S and D must represent the same word occurrence and the same 50 normalized time positions.

### 5.7 – Evaluate the transformation

After estimating T:

$$
D_{\text{predicted}} = ST
$$

Compare predicted features with the original target features.

Initially, calculate:

- Mean squared error (MSE).
- Mean absolute error (MAE).
- Per-feature prediction errors.
- Reconstruction error on training and test sets.

For categorical or discrete features, investigate appropriate evaluation metrics rather than relying exclusively on MSE.

### TODO

- Establish reliable matching between spectrograms and word-occurrence dataframes.
- Determine whether all 25 target features can reasonably be predicted from mel spectrograms.
- Investigate feature standardization and normalization.
- Investigate whether regularization (Ridge regression) improves stability.
- Compare Cholesky and SVD solutions.
- Evaluate whether one global transformation works across all words and speakers, or whether separate transformations are necessary.
- Implement train/test splitting and cross-validation.
- Investigate how to handle missing F0 values.
- Compare predicted and actual phonetic/acoustic features.
- сделать обвязку на башике чтобы по параметру n=100 принимал и делал все скрипты по порядку

**Important:** The linear relationship $ST \approx D$ is a hypothesis to investigate, not an established property of speech. The quality and interpretation of the transformation will depend on reliable alignment, sufficient training data, and appropriate evaluation.