"""Checks for degree-preserving repair of industry-level graph support."""

import unittest
from unittest.mock import patch

import igraph as ig
import numpy as np
import torch

from network_generator.initialization import directed_configuration_model
from network_generator.utils import firm_model_to_iot, scale_by_iot


def adjacency_from_edges(num_firms, edges):
    indices = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t()
    return torch.sparse_coo_tensor(
        indices, torch.ones(len(edges)), (num_firms, num_firms)
    ).coalesce()


def degrees(adjacency):
    sources, targets = adjacency.coalesce().indices()
    return (
        torch.bincount(targets, minlength=adjacency.size(0)),
        torch.bincount(sources, minlength=adjacency.size(0)),
    )


class DirectedConfigurationModelTests(unittest.TestCase):
    def setUp(self):
        self.random_state = np.random.get_state()
        np.random.seed(7)

    def tearDown(self):
        np.random.set_state(self.random_state)

    def repair(self, initial, mapping, target, **kwargs):
        in_degrees, out_degrees = degrees(initial)
        graph = ig.Graph(
            n=initial.size(0), edges=initial.indices().t().tolist(), directed=True
        )
        with patch(
            "network_generator.initialization.ig.Graph.Degree_Sequence",
            return_value=graph,
        ):
            return directed_configuration_model(
                in_deg_seq=in_degrees,
                out_deg_seq=out_degrees,
                firm_to_industry_tensor=mapping,
                num_industries=len(target),
                data_iot_torch=target,
                **kwargs,
            )

    def assert_repaired(self, initial, result, mapping, target):
        self.assertTrue(result.is_coalesced())
        self.assertEqual(result.shape, initial.shape)
        self.assertEqual(result._nnz(), initial._nnz())
        for original_degrees, new_degrees in zip(degrees(initial), degrees(result)):
            torch.testing.assert_close(original_degrees, new_degrees)
        sources, targets = result.indices()
        self.assertFalse((sources == targets).any().item())
        self.assertEqual(torch.unique(result.indices(), dim=1).size(1), result._nnz())
        torch.testing.assert_close(result.values(), torch.ones(result._nnz()))
        aggregate = firm_model_to_iot(result, mapping, len(target))
        self.assertFalse(((aggregate == 0) & (target > 0)).any().item())

    def test_repairs_both_diagonal_pairs_without_loops_or_losing_support(self):
        initial = adjacency_from_edges(4, [(0, 2), (1, 3), (2, 0), (3, 1)])
        original_indices = initial.indices().clone()
        mapping = torch.tensor([0, 0, 1, 1])
        target = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
        result = self.repair(initial, mapping, target)
        self.assert_repaired(initial, result, mapping, target)
        torch.testing.assert_close(initial.indices(), original_indices)
        scaled = scale_by_iot(result, target, mapping)
        torch.testing.assert_close(firm_model_to_iot(scaled, mapping, 2), target)

    def test_already_supported_graph_is_returned_unchanged(self):
        initial = adjacency_from_edges(4, [(0, 2), (1, 3), (2, 0), (3, 1)])
        mapping = torch.tensor([0, 0, 1, 1])
        target = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        torch.testing.assert_close(self.repair(initial, mapping, target), initial)

    def test_multiple_repairs_keep_incoming_buckets_consistent(self):
        mapping = torch.arange(4).repeat_interleave(5)
        edges = []
        for i in range(20):
            next_industry_start = 5 * ((i // 5 + 1) % 4)
            edges.extend(
                [
                    (i, next_industry_start + i % 5),
                    (i, next_industry_start + (i + 1) % 5),
                ]
            )
        initial = adjacency_from_edges(20, edges)
        target = torch.ones(4, 4)
        for budget in (50, 10_000):
            for seed in range(10):
                with self.subTest(budget=budget, seed=seed):
                    np.random.seed(seed)
                    result = self.repair(
                        initial, mapping, target, max_swap_attempts=budget
                    )
                    self.assert_repaired(initial, result, mapping, target)

    def test_rejects_swaps_whose_companion_edge_would_be_a_self_loop(self):
        initial = adjacency_from_edges(4, [(0, 2), (1, 2), (2, 0), (2, 1)])
        mapping = torch.tensor([0, 0, 1, 1])
        target = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
        with self.assertRaisesRegex(
            RuntimeError, "Could not find degree-preserving swaps"
        ):
            self.repair(initial, mapping, target)

    def test_rejects_swaps_whose_companion_edge_already_exists(self):
        initial = adjacency_from_edges(8, [(0, 4), (1, 5), (2, 6), (2, 4), (2, 5)])
        mapping = torch.arange(4).repeat_interleave(2)
        target = torch.zeros(4, 4)
        target[0, 2] = target[0, 3] = target[1, 2] = 1
        with self.assertRaisesRegex(
            RuntimeError, "Could not find degree-preserving swaps"
        ):
            self.repair(initial, mapping, target)

    def test_cannot_remove_last_edge_of_another_required_pair(self):
        initial = adjacency_from_edges(
            6, [(0, 3), (1, 4), (1, 5), (2, 0), (2, 1), (2, 4), (2, 5)]
        )
        mapping = torch.arange(3).repeat_interleave(2)
        target = torch.zeros(3, 3)
        target[0, :] = 1
        target[1, 0] = 1
        with self.assertRaisesRegex(
            RuntimeError, "Could not find degree-preserving swaps"
        ):
            self.repair(initial, mapping, target)

    def test_positive_target_with_an_empty_industry_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "industry with no firms"):
            directed_configuration_model(
                in_deg_seq=torch.ones(2),
                out_deg_seq=torch.ones(2),
                firm_to_industry_tensor=torch.zeros(2).long(),
                num_industries=2,
                data_iot_torch=torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
            )

    def test_diagonal_target_with_only_one_firm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least two firms"):
            directed_configuration_model(
                in_deg_seq=torch.ones(2),
                out_deg_seq=torch.ones(2),
                firm_to_industry_tensor=torch.arange(2),
                num_industries=2,
                data_iot_torch=torch.eye(2),
            )

    def test_insufficient_industry_degree_budget_is_rejected(self):
        initial = adjacency_from_edges(4, [(0, 2), (2, 0)])
        with self.assertRaisesRegex(ValueError, "too few outgoing edges"):
            self.repair(initial, torch.tensor([0, 0, 1, 1]), torch.ones(2, 2))

    def test_insufficient_incoming_budget_is_rejected(self):
        initial = adjacency_from_edges(6, [(0, 2), (1, 4), (2, 4), (3, 5)])
        target = torch.zeros(3, 3)
        target[0, 1] = target[1, 1] = 1
        with self.assertRaisesRegex(ValueError, "too few incoming edges"):
            self.repair(initial, torch.arange(3).repeat_interleave(2), target)

    def test_empty_graph_with_zero_targets(self):
        result = directed_configuration_model(
            in_deg_seq=torch.zeros(4).long(),
            out_deg_seq=torch.zeros(4).long(),
            firm_to_industry_tensor=torch.tensor([0, 0, 1, 1]),
            num_industries=2,
            data_iot_torch=torch.zeros(2, 2),
        )
        self.assertEqual(result.shape, (4, 4))
        self.assertEqual(result._nnz(), 0)
        self.assertTrue(result.is_coalesced())

    def test_simplification_that_removes_all_edges_reports_infeasibility(self):
        with self.assertRaisesRegex(ValueError, "too few outgoing edges"):
            directed_configuration_model(
                in_deg_seq=torch.tensor([1, 0]),
                out_deg_seq=torch.tensor([1, 0]),
                firm_to_industry_tensor=torch.zeros(2).long(),
                num_industries=1,
                data_iot_torch=torch.ones(1, 1),
            )

    def test_actual_configuration_model_integration(self):
        result = directed_configuration_model(
            in_deg_seq=torch.full((24,), 3),
            out_deg_seq=torch.full((24,), 3),
            firm_to_industry_tensor=torch.arange(4).repeat_interleave(6),
            num_industries=4,
            data_iot_torch=torch.ones(4, 4),
        )
        sources, targets = result.indices()
        self.assertFalse((sources == targets).any().item())
        torch.testing.assert_close(result.values(), torch.ones(result._nnz()))
        self.assertTrue(
            (firm_model_to_iot(result, torch.arange(4).repeat_interleave(6), 4) > 0)
            .all()
            .item()
        )

    def test_invalid_inputs(self):
        inputs = dict(
            in_deg_seq=torch.ones(4).long(),
            out_deg_seq=torch.ones(4).long(),
            firm_to_industry_tensor=torch.tensor([0, 0, 1, 1]),
            num_industries=2,
            data_iot_torch=torch.ones(2, 2),
        )
        invalid = [
            {"in_deg_seq": torch.tensor([0.5, 1, 1, 1])},
            {"out_deg_seq": torch.tensor([-1, 1, 1, 1])},
            {"out_deg_seq": torch.ones(3).long()},
            {"out_deg_seq": torch.zeros(4).long()},
            {"firm_to_industry_tensor": torch.tensor([0, 0, 1, 2])},
            {"data_iot_torch": torch.ones(3, 3)},
            {"data_iot_torch": torch.full((2, 2), float("nan"))},
            {"max_swap_attempts": 0},
        ]
        for overrides in invalid:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                directed_configuration_model(**(inputs | overrides))


if __name__ == "__main__":
    unittest.main()
