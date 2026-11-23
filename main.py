from extract_freq_words import get_words
from to_phones import *
from to_matrix import *
from plot import *
from collections import Counter
from get_intensity_and_f0 import get_intensity_and_f0

counter = get_words()

# import pdb; pdb.set_trace()

words = counter.most_common(10)

# words = Counter(["pin", "spin"])

vectors = []
matrices  = []
for word in words:
    vec = word_to_vector( word[0])
    vectors.append(vec)
    intensity, f0 = get_intensity_and_f0(word[0])

    matrix = phones_to_dataframe(vec, intensity, f0, n_rows=50)
    matrices.append(matrix)

import pdb;pdb.set_trace()
plot_feature_heatmap(matrices[0])
plot_feature_heatmap(matrices[1])
print (vectors)