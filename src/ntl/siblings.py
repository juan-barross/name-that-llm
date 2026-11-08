from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from ntl.labels import LABELS

GROUP_SIZE = len(LABELS)


def prompt_groups(texts: Sequence[str], size: int = GROUP_SIZE) -> np.ndarray:
    count = round(len(texts) / size)
    if count <= 1:
        return np.zeros(len(texts), dtype=int)
    topics = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts).toarray()
    clustering = AgglomerativeClustering(n_clusters=count, metric="cosine", linkage="average")
    return clustering.fit_predict(topics)


def assign(probabilities: np.ndarray, groups: np.ndarray) -> np.ndarray:
    labels = np.empty(len(probabilities), dtype=int)
    cost = -np.log(np.clip(probabilities, 1e-12, None))
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        copies = -(-len(rows) // cost.shape[1])
        picked, columns = linear_sum_assignment(np.tile(cost[rows], (1, copies)))
        labels[rows[picked]] = columns % cost.shape[1]
    return labels
