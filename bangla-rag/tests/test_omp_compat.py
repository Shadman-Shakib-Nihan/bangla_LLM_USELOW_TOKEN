from __future__ import annotations

import numpy as np


def test_torch_faiss_sklearn_share_one_openmp_runtime() -> None:
    import torch

    tensor = torch.ones(4, 4)
    assert float(tensor.sum()) == 16.0

    import faiss

    index = faiss.IndexFlatIP(4)
    index.add(tensor.numpy())
    _, ids = index.search(tensor.numpy()[:1], 1)
    assert int(ids[0, 0]) == 0

    from sklearn.cluster import KMeans

    KMeans(n_clusters=2, n_init=1, random_state=0).fit(
        np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    )


def test_e5_model_loads_and_embeds_after_torch_faiss() -> None:
    import torch

    assert float(torch.ones(1).sum()) == 1.0

    import faiss

    faiss.IndexFlatIP(4)

    from experiments.phase4_context_compression import E5Encoder

    encoder = E5Encoder()
    vectors = encoder.embed(["query: ওপেনএমপি পরীক্ষা"])
    assert vectors.shape == (1, 384)
    assert np.isfinite(vectors).all()
