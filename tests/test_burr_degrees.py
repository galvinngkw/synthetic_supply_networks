"""Regression checks for bounded degree-sum reconciliation."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from network_generator.initialization import (
    generate_burr_degrees,
    generate_burr_degrees_matching_sum,
    get_parameters_for_burr_distribution,
)


class BurrDegreeTests(unittest.TestCase):
    def setUp(self):
        self.numpy_state = np.random.get_state()
        self.torch_state = torch.random.get_rng_state()
        np.random.seed(7)
        torch.manual_seed(7)

    def tearDown(self):
        np.random.set_state(self.numpy_state)
        torch.random.set_rng_state(self.torch_state)

    def assert_bounded_sum(self, seq, count, maximum, target):
        self.assertEqual(seq.shape, (count,))
        self.assertEqual(seq.dtype, torch.int64)
        self.assertEqual(seq.sum().item(), target)
        self.assertTrue(((seq >= 0) & (seq <= maximum)).all().item())

    def test_original_sampler_rounds_after_truncation(self):
        with patch(
            "network_generator.initialization.burr12.rvs",
            return_value=np.full(4, 1.7),
        ):
            seq = generate_burr_degrees(1, 1, 1, torch.tensor(0.45), 4)
        torch.testing.assert_close(seq, torch.full((4,), 2).long())

    def test_matching_sum_handles_rounding_at_integer_cutoff(self):
        with patch(
            "network_generator.initialization.burr12.rvs",
            return_value=np.full(4, 1.7),
        ):
            seq = generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(0.5), 4, 3)
        self.assert_bounded_sum(seq, 4, 2, 3)

    def test_additions_do_not_exceed_cap_and_can_use_zero_degree_firms(self):
        with patch(
            "network_generator.initialization.generate_burr_degrees",
            return_value=torch.tensor([5, 0, 0, 0]),
        ):
            seq = generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(1.25), 4, 10)
        self.assert_bounded_sum(seq, 4, 5, 10)
        self.assertEqual(seq[0].item(), 5)

    @staticmethod
    def repeatedly_select_first_eligible(weights, num_samples, replacement):
        first = torch.nonzero(weights > 0)[0].item()
        return torch.full((num_samples,), first, dtype=torch.long)

    def test_overallocated_additions_are_clipped_and_redistributed(self):
        with patch(
            "network_generator.initialization.generate_burr_degrees",
            return_value=torch.tensor([2, 1, 0]),
        ), patch(
            "network_generator.initialization.torch.multinomial",
            side_effect=self.repeatedly_select_first_eligible,
        ):
            seq = generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(1.0), 3, 6)
        self.assert_bounded_sum(seq, 3, 3, 6)

    def test_overallocated_subtractions_cannot_create_negative_degrees(self):
        with patch(
            "network_generator.initialization.generate_burr_degrees",
            return_value=torch.tensor([1, 4]),
        ), patch(
            "network_generator.initialization.torch.multinomial",
            side_effect=self.repeatedly_select_first_eligible,
        ):
            seq = generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(2.0), 2, 1)
        self.assert_bounded_sum(seq, 2, 4, 1)

    def test_all_zero_initial_draw_can_reach_positive_target(self):
        with patch(
            "network_generator.initialization.generate_burr_degrees",
            return_value=torch.zeros(4).long(),
        ):
            seq = generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(0.5), 4, 5)
        self.assert_bounded_sum(seq, 4, 2, 5)

    def test_impossible_target_is_rejected_before_sampling(self):
        with patch("network_generator.initialization.generate_burr_degrees") as sample:
            for target in (-1, 50_001):
                with self.subTest(target=target), self.assertRaisesRegex(
                    ValueError, "maximum feasible sum 50000"
                ):
                    generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(0.05), 1_000, target)
            sample.assert_not_called()

    def test_boundary_targets_and_zero_cutoff(self):
        for target in (0, 20):
            with self.subTest(target=target):
                seq = generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(1.25), 4, target)
                self.assert_bounded_sum(seq, 4, 5, target)
        self.assert_bounded_sum(
            generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(0.0), 4, 0), 4, 0, 0
        )
        self.assert_bounded_sum(
            generate_burr_degrees_matching_sum(1, 1, 1, torch.tensor(0.05), 0, 0), 0, 0, 0
        )

    def test_thousand_firm_in_degree_cutoff_after_matching_out_degree_sum(self):
        ko, co, lo = get_parameters_for_burr_distribution(2.0, 10.0, 20.0)
        ki, ci, li = get_parameters_for_burr_distribution(3.0, 3.0, 20.0)
        for _ in range(30):
            outgoing = generate_burr_degrees(co, ko, lo, torch.tensor(0.4), 1_000)
            incoming = generate_burr_degrees_matching_sum(
                ci, ki, li, torch.tensor(0.05), 1_000, outgoing.sum()
            )
            self.assert_bounded_sum(incoming, 1_000, 50, outgoing.sum().item())

    def test_hundred_thousand_firm_in_degree_cutoff(self):
        k, c, scale = get_parameters_for_burr_distribution(3.0, 3.0, 20.0)
        seq = generate_burr_degrees_matching_sum(
            c, k, scale, torch.tensor(0.05), 100_000, 2_000_000
        )
        self.assert_bounded_sum(seq, 100_000, 5_000, 2_000_000)


if __name__ == "__main__":
    unittest.main()
