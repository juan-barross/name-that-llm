import numpy as np

from compare_llm import compare
from ntl.labels import LABELS


def confident(ids: np.ndarray) -> np.ndarray:
    proba = np.random.default_rng(0).random((len(ids), len(LABELS))) * 0.1
    proba[np.arange(len(ids)), ids] += 1.0
    return proba / proba.sum(axis=1, keepdims=True)


def test_llm_certeiro_vence_o_linear_e_entra_no_blend():
    ids = np.arange(36) % len(LABELS)
    labels = np.array(LABELS)[ids]
    linear = np.full((36, len(LABELS)), 1 / len(LABELS))

    result = compare(confident(ids), {"char_logreg": linear}, labels)

    assert result["llm"] == 1.0
    assert result["melhor_linear"] < result["llm"]
    assert "llm" in result["blend"]
    assert result["blend_dobra"] == 1.0
