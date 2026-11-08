import numpy as np
from sklearn.metrics import adjusted_rand_score

from ntl.labels import LABELS
from ntl.siblings import assign, prompt_groups

TOPICS = [
    "galaxy star orbit telescope cosmic light",
    "bread oven flour yeast dough bake",
    "election vote senate ballot campaign law",
]


def test_grupos_seguem_o_prompt():
    rng = np.random.default_rng(0)
    prompts = np.repeat(range(len(TOPICS)), len(LABELS))
    texts = [
        " ".join([*rng.choice(TOPICS[p].split(), 4), f"style{k}", "however"]) for k, p in enumerate(prompts)
    ]

    groups = prompt_groups(texts)

    assert adjusted_rand_score(prompts, groups) == 1.0


def test_poucos_textos_viram_um_grupo_so():
    assert prompt_groups(["a cat", "a dog", "a bird"]).tolist() == [0, 0, 0]


def test_cada_modelo_aparece_uma_vez_por_grupo():
    rng = np.random.default_rng(0)
    proba = rng.random((36, len(LABELS)))
    proba[:, 0] += 5.0
    groups = np.repeat([0, 1], 18)

    labels = assign(proba, groups)

    for group in (0, 1):
        assert sorted(labels[groups == group]) == list(range(len(LABELS)))


def test_grupo_maior_que_dezoito_repete_rotulos():
    proba = np.full((20, len(LABELS)), 1 / len(LABELS))

    labels = assign(proba, np.zeros(20, dtype=int))

    assert np.bincount(labels, minlength=len(LABELS)).max() == 2
