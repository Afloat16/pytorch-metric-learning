import math
import unittest
from collections import Counter
from itertools import pairwise
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.data import DataLoader, TensorDataset

from pytorch_metric_learning.samplers import HierarchicalSampler


class IndexDrawBudget(TorchDispatchMode):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.drawn = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if func._schema.name in ("aten::randperm", "aten::randint"):
            self.drawn += output.numel()
            if self.drawn > self.limit:
                raise AssertionError("first batch sampled indices for later batches")
        return output


def make_labels(super_classes=4, members=(2, 2, 2)):
    return torch.tensor(
        [
            [outer * len(members) + inner, outer]
            for outer in range(super_classes)
            for inner, count in enumerate(members)
            for _ in range(count)
        ]
    )


class TestHierarchicalSampler(unittest.TestCase):
    def test_first_loader_batch_limits_sample_draws(self):
        labels = make_labels(12, (6, 6, 6, 6))
        sampler = HierarchicalSampler(
            labels,
            batch_size=16,
            samples_per_class=4,
            batches_per_super_tuple=5,
            generator=torch.Generator().manual_seed(71),
        )
        loader = DataLoader(TensorDataset(labels), batch_sampler=sampler)
        with IndexDrawBudget(len(sampler) + 8 * sampler.batch_size):
            (batch,) = next(iter(loader))
        self.assertEqual(batch.shape, (16, 2))
        self.assertEqual(sorted(Counter(batch[:, 0].tolist()).values()), [4] * 4)
        self.assertEqual(sorted(Counter(batch[:, 1].tolist()).values()), [8, 8])

    def test_combinations_are_balanced_and_interleaved(self):
        labels = make_labels()
        sampler = HierarchicalSampler(
            labels,
            batch_size=8,
            samples_per_class=2,
            batches_per_super_tuple=5,
            generator=torch.Generator().manual_seed(81),
        )
        combinations = []
        for batch in sampler:
            selected = labels[batch]
            self.assertEqual(sorted(Counter(selected[:, 0].tolist()).values()), [2] * 4)
            self.assertEqual(sorted(Counter(selected[:, 1].tolist()).values()), [4, 4])
            combinations.append(tuple(sorted(set(selected[:, 1].tolist()))))
        expected = {(a, b): 5 for a in range(4) for b in range(a + 1, 4)}
        self.assertEqual(Counter(combinations), expected)
        self.assertEqual(len(combinations), len(sampler))
        transitions = sum(left != right for left, right in pairwise(combinations))
        self.assertGreater(transitions, len(expected) - 1)

    def test_short_batches_keep_whole_classes(self):
        labels = make_labels(3, (1, 2, 3))
        for samples in (2, "all"):
            with self.subTest(samples_per_class=samples):
                sampler = HierarchicalSampler(
                    labels,
                    batch_size=16,
                    samples_per_class=samples,
                    batches_per_super_tuple=3,
                    generator=torch.Generator().manual_seed(19),
                )
                for batch in sampler:
                    selected = labels[batch]
                    self.assertEqual(len(batch), 12)
                    self.assertEqual(
                        sorted(Counter(selected[:, 1].tolist()).values()), [6, 6]
                    )
                    counts = sorted(Counter(selected[:, 0].tolist()).values())
                    self.assertEqual(
                        counts, [2] * 6 if samples == 2 else [1, 1, 2, 2, 3, 3]
                    )
                    if samples == "all":
                        self.assertEqual(len(set(batch)), len(batch))

    def test_batches_returns_a_list_matching_iteration(self):
        labels = make_labels()
        first = HierarchicalSampler(
            labels, 8, 2, generator=torch.Generator().manual_seed(13)
        )
        second = HierarchicalSampler(
            labels, 8, 2, generator=torch.Generator().manual_seed(13)
        )
        for _ in range(2):
            batches = first.batches()
            self.assertIsInstance(batches, list)
            self.assertEqual(batches, list(second))

    def test_subclass_batches_controls_iteration(self):
        calls = []

        class CustomBatches(HierarchicalSampler):
            def batches(self) -> list[list[int]]:
                calls.append(True)
                return [[0, 3], [1, 4]]

        sampler = CustomBatches(make_labels(), 8, 2)
        iterator = iter(sampler)
        self.assertEqual(calls, [])
        self.assertEqual(list(iterator), [[0, 3], [1, 4]])
        self.assertEqual(calls, [True])

        class FirstBatch(HierarchicalSampler):
            def batches(self) -> list[list[int]]:
                return super().batches()[:1]

        limited = FirstBatch(
            make_labels(), 8, 2, generator=torch.Generator().manual_seed(13)
        )
        reference = HierarchicalSampler(
            make_labels(), 8, 2, generator=torch.Generator().manual_seed(13)
        )
        self.assertEqual(list(limited), reference.batches()[:1])

    def test_partial_iteration_repeats_without_advancing_global_rng(self):
        labels = make_labels()
        samplers = [
            HierarchicalSampler(
                labels, 8, 2, generator=torch.Generator().manual_seed(29)
            )
            for _ in range(2)
        ]
        state = torch.random.get_rng_state().clone()
        partial = [next(iter(sampler)) for sampler in samplers]
        self.assertEqual(partial[0], partial[1])
        epochs = [[list(sampler) for _ in range(2)] for sampler in samplers]
        self.assertEqual(epochs[0], epochs[1])
        self.assertNotEqual(epochs[0][0], epochs[0][1])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    def test_subclass_length_does_not_change_generated_batches(self):
        class EstimatedLength(HierarchicalSampler):
            def __len__(self) -> int:
                return 1

        sampler = EstimatedLength(
            make_labels(), 8, 2, generator=torch.Generator().manual_seed(13)
        )
        reference = HierarchicalSampler(
            make_labels(), 8, 2, generator=torch.Generator().manual_seed(13)
        )
        self.assertEqual(len(sampler), 1)
        self.assertEqual(list(sampler), list(reference))
        self.assertEqual(sampler.batches(), reference.batches())

    def test_empty_batch_schedules(self):
        for super_classes, repeats in ((4, 0), (1, 4)):
            with self.subTest(super_classes=super_classes, repeats=repeats):
                sampler = HierarchicalSampler(
                    make_labels(super_classes), 8, 2, batches_per_super_tuple=repeats
                )
                self.assertEqual(len(sampler), 0)
                self.assertEqual(list(sampler), [])
                self.assertEqual(sampler.batches(), [])

    def test_hierarchical_sampler(self):
        dataset_size = 15023
        batches_per_super_tuple = 9
        num_superlabels = 12

        for super_classes_per_batch in range(1, 4):
            batch_size = 50 * super_classes_per_batch
            cases: list[tuple[Any, int]] = [(5, 17), ("all", 93)]
            for samples_per_class, num_labels_per_super_labels in cases:
                num_labels = num_superlabels * num_labels_per_super_labels
                labels = torch.randint(low=0, high=num_labels, size=(dataset_size,))
                super_labels = torch.zeros_like(labels)
                for slb in range(num_superlabels):
                    super_labels[
                        (labels >= slb * num_labels_per_super_labels)
                        & (labels < (slb + 1) * num_labels_per_super_labels)
                    ] = slb
                labels = torch.stack((labels, super_labels), dim=1).numpy()
                sampler = HierarchicalSampler(
                    labels=labels,
                    batch_size=batch_size,
                    samples_per_class=samples_per_class,
                    batches_per_super_tuple=batches_per_super_tuple,
                    super_classes_per_batch=super_classes_per_batch,
                )
                self.assertTrue(
                    len(sampler)
                    == batches_per_super_tuple
                    * math.comb(num_superlabels, super_classes_per_batch)
                )
                all_batch_super_labels = []
                for batch in sampler:
                    batch_labels = Counter([labels[x, 0] for x in batch])
                    batch_super_labels = Counter([labels[x, 1] for x in batch])
                    all_batch_super_labels.append(
                        tuple(sorted(batch_super_labels.keys()))
                    )
                    if samples_per_class != "all":
                        self.assertTrue(len(batch) == batch_size)
                        each_label_has_samples_per_class = all(
                            v == samples_per_class for v in batch_labels.values()
                        )
                        self.assertTrue(each_label_has_samples_per_class)
                        super_labels_are_balanced = all(
                            v == batch_size // super_classes_per_batch
                            for v in batch_super_labels.values()
                        )
                        self.assertTrue(super_labels_are_balanced)

                    self.assertTrue(len(batch_super_labels) == super_classes_per_batch)

                self.assertTrue(
                    all(
                        v == batches_per_super_tuple
                        for v in Counter(all_batch_super_labels).values()
                    )
                )


if __name__ == "__main__":
    unittest.main()
