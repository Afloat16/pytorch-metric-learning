import importlib.util

import pytest
import torch

from pytorch_metric_learning.evaluation import FaissKNN

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("faiss") is None, reason="requires the faiss extra"
)


def inverted_file_index(dimensions):
    import faiss

    index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dimensions), dimensions, 4)
    index.nprobe = 4
    return index


@pytest.mark.parametrize("persistent", [False, True])
def test_untrained_factory_is_trained_before_adding_references(persistent):
    generator = torch.Generator().manual_seed(42)
    reference = torch.randn(256, 16, generator=generator)[:, ::2]
    query = torch.randn(8, 8, generator=generator)
    original = reference.clone()
    knn = FaissKNN(
        reset_before=not persistent,
        reset_after=False,
        index_init_fn=inverted_file_index,
    )
    if persistent:
        knn.train(reference[:192])
        assert knn.index is not None
        centroids = torch.as_tensor(knn.index.quantizer.reconstruct_n(0, 4)).clone()
        knn.add(reference[192:])
        torch.testing.assert_close(
            torch.as_tensor(knn.index.quantizer.reconstruct_n(0, 4)),
            centroids,
        )
        actual = knn(query, 5)
    else:
        actual = knn(query, 5, reference)
    expected = FaissKNN()(query, 5, reference)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    assert knn.index is not None
    assert knn.index.is_trained
    assert knn.index.ntotal == len(reference)
    torch.testing.assert_close(reference, original)


def test_pretrained_factory_keeps_its_quantizer():
    generator = torch.Generator().manual_seed(43)
    training = torch.randn(256, 8, generator=generator)
    reference = torch.randn(16, 8, generator=generator)
    index = inverted_file_index(8)
    index.train(training)
    centroids = torch.as_tensor(index.quantizer.reconstruct_n(0, 4)).clone()
    knn = FaissKNN(reset_after=False, index_init_fn=lambda _: index)
    actual = knn(reference[:3], 2, reference)
    expected = FaissKNN()(reference[:3], 2, reference)
    torch.testing.assert_close(actual[0], expected[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual[1], expected[1])
    torch.testing.assert_close(
        torch.as_tensor(index.quantizer.reconstruct_n(0, 4)),
        centroids,
    )
