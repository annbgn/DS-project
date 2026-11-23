import panphon
import csv

# from features_buckeye import intensity
# from get_intensity_and_f0 import get_intensity_and_f0


def load_dictionary(filename):
    ipa_dict = {}

    with open(filename, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")

        for row in reader:
            if len(row) >= 3:
                rank = row[0]
                word = row[1].strip().lower()
                pronunciations = row[2].strip()

                ipa_dict[word] = pronunciations.split(",")

    return ipa_dict


def word_to_ipa(word:str) -> str:
    # cmu to ipa converter
    ipa_dict = load_dictionary("./words_ipa.csv")
    try:
        ipa = ipa_dict.get(word.lower())[0]
    except (KeyError, IndexError):
        return None
    return ipa

def word_to_vector(word:str):
    # import pdb; pdb.set_trace()
    ft = panphon.FeatureTable()

    ipa = word_to_ipa(word)

    # intensity, f0 = get_intensity_and_f0(word)

    vectors = ft.word_to_vector_list(ipa)

    return vectors  ## we can use pandas df here for vectors to make it more course-like

# see where they got the table from - jakobson or chomsky
# i need 50 timestamps from a spectrogram
# get normalized spectrograms - some words are longer some are shorter - we need to
# ignore words with noises/silence etc
# i get 50x21 matrix and many rows are same - do it for all occurances of our word in whole corpus
# parquet data storing
# plot matrix in black-white heatmap


#_____
# cut wav in words by their timecodes
# for future - we dont have pitch and lung pressure and we can add them later - we can extract it easily from audio
# regression -


# ________
# 1. mock score - 50x21 matrix  with hardcoded articulatory score
# 2. real score - time normalized spectrograms
# 3. embeddings