"""Network initialization functions.

This module provides functions for:
- Generating heavy-tailed degree sequences (Burr distribution)
- Reordering degrees to create correlation structure
- Sampling adjacency matrices using the configuration model
- Generating lognormal strength fitnesses
- Populating edge weights based on degrees and strengths using four theta parameters
"""

import math

import igraph as ig
import numpy as np
import torch
from scipy import optimize
from scipy.special import gammaln, polygamma
from scipy.stats import burr12

from network_generator.utils import firm_model_to_iot

# -----------------------------------------------------------------------------
# Degree Sequence Generation
# -----------------------------------------------------------------------------


def obj_fn(
    k: float,
    target_alpha: float,
    target_log_var: float,
) -> float:
    c = target_alpha / k
    trigamma_k = polygamma(1, k)
    return ((np.pi**2 / 6.0 + trigamma_k) / (c**2)) - target_log_var


def get_parameters_for_burr_distribution(
    target_alpha_input: float,
    target_log_var_input: float,
    target_mean_input: float,
) -> tuple[float, float, float]:
    sol = optimize.root_scalar(
        obj_fn,
        args=(target_alpha_input, target_log_var_input),
        bracket=(0.01, 50.0),
        method="brentq",
    )
    k = sol.root
    c = target_alpha_input / k

    log_term1 = gammaln(k - 1.0 / c) + gammaln(1.0 + 1.0 / c) - gammaln(k + 1.0)
    term1 = np.exp(log_term1)

    lam = target_mean_input / (k * term1)
    return k, c, lam


def generate_burr_degrees(
    c_val: float, d_val: float, lam_val: float, max_cutoff: float, num_of_firms: int
) -> torch.Tensor:
    """Generate a truncated Burr degree sequence.

    Args:
        c_val: parameter input for the Burr distribution.
        d_val: parameter input for the Burr distribution.
        lam_val: parameter input for the Burr distribution
        max_cutoff: Maximum degree as fraction of num_of_firms.
        num_of_firms: Number of firms (samples to generate).

    Returns:
        Tensor of rounded degree values.
    """
    store = []
    while len(store) < num_of_firms:
        input_sample = burr12.rvs(
            c=c_val, d=d_val, scale=lam_val, size=num_of_firms - len(store)
        )
        truncate_input_sample = input_sample[
            input_sample < max_cutoff.item() * num_of_firms
        ]
        store += list(truncate_input_sample)
    return torch.tensor(store).round().to(torch.int64)


def generate_burr_degrees_matching_sum(
    c_val: float,
    d_val: float,
    lam_val: float,
    max_cutoff: torch.Tensor,
    num_of_firms: int,
    degree_sum: int | torch.Tensor,
) -> torch.Tensor:
    """Adjust a Burr degree sequence to match degree_sum within the cutoff.

    The difference is seq.sum() - degree_sum: positive means subtract degrees,
    negative means add them. Firms are sampled proportionally to their current
    degrees among those with capacity to adjust, or uniformly if all eligible
    degrees are zero. Each batch is limited by zero and the maximum degree;
    any remaining difference is redistributed until the sum matches exactly.

    Assumes the initial draw is within the degree bounds. Raises ValueError
    if degree_sum is outside [0, num_of_firms * max_degree].
    """
    max_degree = math.floor(float(max_cutoff) * num_of_firms)
    capacity = num_of_firms * max_degree
    if not 0 <= degree_sum <= capacity:
        raise ValueError(
            f"degree_sum must lie between 0 and the maximum feasible sum {capacity}"
        )
    if degree_sum == 0:
        return torch.zeros(num_of_firms, dtype=torch.int64)

    seq = generate_burr_degrees(c_val, d_val, lam_val, max_cutoff, num_of_firms)
    difference = int((seq.sum() - degree_sum).item())
    while difference != 0:
        available = seq if difference > 0 else max_degree - seq
        weights = seq.double().masked_fill(available == 0, 0)
        if weights.sum().item() == 0:
            weights = (available > 0).double()
        selected = torch.multinomial(
            weights, num_samples=abs(difference), replacement=True
        )
        adjustment = torch.minimum(
            torch.bincount(selected, minlength=num_of_firms), available
        )
        if difference > 0:
            seq -= adjustment
        else:
            seq += adjustment
        difference = int((seq.sum() - degree_sum).item())
    return seq


# -----------------------------------------------------------------------------
# Degree Reordering
# -----------------------------------------------------------------------------


def triangular_wedge_matching(
    in_deg_seq: torch.Tensor,
    out_deg_seq: torch.Tensor,
    noise_strength: float,
) -> torch.Tensor:
    """Reorder out-degrees to create correlation with in-degrees.

    Uses rank-based noise injection to create the characteristic
    "wedge" pattern observed in real supply networks.

    Args:
        in_deg_seq: In-degree sequence.
        out_deg_seq: Out-degree sequence to reorder.
        noise_strength: Controls correlation strength (-1 to 1).
        Higher positive values create more noise at lower ranks.

    Returns:
        Reordered out-degree sequence.
    """
    N = len(in_deg_seq)

    # Ensure positivity to avoid log(0)
    in_deg = in_deg_seq.clone()
    out_deg = out_deg_seq.clone()

    # argsort twice inverts the permutation to get ranks
    rank = torch.argsort(torch.argsort(in_deg))
    rank_norm = rank / (N - 1)

    # Apply lognormal noise: more noise at lower ranks
    noise_std = (1 - rank_norm) ** noise_strength
    noise = torch.randn(N) * noise_std

    # Unit mean lognormal noise
    lognorm_noise = torch.exp(noise - 0.5 * (noise_std**2))

    # Reorder out_deg to match scrambled in_deg ranking
    scrambled_out_deg = torch.zeros(N, dtype=out_deg.dtype)
    scrambled_out_deg[(in_deg * lognorm_noise).argsort()] = out_deg.sort().values

    return scrambled_out_deg


# -----------------------------------------------------------------------------
# Configuration Model
# -----------------------------------------------------------------------------


def directed_configuration_model(
    in_deg_seq: torch.Tensor,
    out_deg_seq: torch.Tensor,
    firm_to_industry_tensor: torch.Tensor,
    num_industries: int,
    data_iot_torch: torch.Tensor,
    *,
    max_swap_attempts: int = 10_000,
) -> torch.Tensor:
    """Sample a simple directed graph and repair missing positive IOT pairs.

    Sample with igraph's Degree_Sequence method, then remove self-loops and
    parallel edges before checking industry-level support.

    For a missing industry pair (u, v), replace i -> b and a -> j with
    i -> j and a -> b, where i belongs to u and j belongs to v. Both new
    edges must be loop-free and absent from the graph. A swap must also
    retain support for every previously supported positive IOT entry.

    Candidate edges are sampled uniformly within the relevant industries,
    implicitly selecting firms proportionally to their current out-/in-degree.
    Small candidate sets are searched exhaustively in random order; larger
    sets use at most max_swap_attempts random proposals per pair per pass.
    Failed pairs are retried after other repairs, until a pass makes no progress.
    NumPy's random seed controls the repair proposals.

    The swaps preserve the degrees of the sampled, simplified graph, which
    can already be lower than the requested degree sequences.
    One swap can repair two pairs.
    Existing edges for nonpositive IOT entries are allowed.

    Args:
        in_deg_seq: Nonnegative integer in-degrees, one per firm.
        out_deg_seq: Nonnegative integer out-degrees with the same sum.
        firm_to_industry_tensor: Industry index for each firm (zero-based).
        num_industries: Number of industries.
        data_iot_torch: Square IOT whose positive entries require graph support.
        max_swap_attempts: Positive search budget per missing pair per pass.

    Returns:
        Coalesced sparse COO adjacency tensor with unit edge weights.

    Raises:
        ValueError: Invalid inputs or a necessary feasibility condition fails.
        RuntimeError: The bounded swap search cannot repair all missing pairs.
            This does not prove that no other degree-preserving repair exists.
    """
    if num_industries < 1:
        raise ValueError("num_industries must be positive")
    if not isinstance(max_swap_attempts, int) or max_swap_attempts < 1:
        raise ValueError("max_swap_attempts must be a positive integer")
    if in_deg_seq.ndim != 1 or out_deg_seq.shape != in_deg_seq.shape:
        raise ValueError("Degree sequences must be one-dimensional and equally sized")
    for degrees in (in_deg_seq, out_deg_seq):
        if (
            degrees.is_complex()
            or not torch.isfinite(degrees).all().item()
            or (degrees < 0).any().item()
            or (degrees != degrees.long()).any().item()
        ):
            raise ValueError(
                "Degree sequences must contain nonnegative finite integers"
            )
    if in_deg_seq.sum().item() != out_deg_seq.sum().item():
        raise ValueError("In-degree and out-degree sums must match")

    num_firms = in_deg_seq.numel()
    if firm_to_industry_tensor.shape != (num_firms,):
        raise ValueError("firm_to_industry_tensor must contain one index per firm")
    if (
        firm_to_industry_tensor.is_complex()
        or not torch.isfinite(firm_to_industry_tensor).all().item()
        or (firm_to_industry_tensor < 0).any().item()
        or (firm_to_industry_tensor >= num_industries).any().item()
        or (firm_to_industry_tensor != firm_to_industry_tensor.long()).any().item()
    ):
        raise ValueError("Industry indices must be integers in [0, num_industries)")
    if data_iot_torch.shape != (num_industries, num_industries):
        raise ValueError(
            "data_iot_torch must have shape (num_industries, num_industries)"
        )
    if data_iot_torch.is_complex() or not torch.isfinite(data_iot_torch).all().item():
        raise ValueError("data_iot_torch must contain finite real values")

    mapping = firm_to_industry_tensor
    industries = mapping.numpy()
    required = (data_iot_torch > 0).numpy()
    firm_counts = np.bincount(industries, minlength=num_industries)
    empty_pairs = required & ((firm_counts[:, None] == 0) | (firm_counts[None, :] == 0))
    if empty_pairs.any():
        raise ValueError("A positive IOT entry involves an industry with no firms")
    if (required.diagonal() & (firm_counts < 2)).any():
        raise ValueError(
            "A positive within-industry IOT entry needs at least two firms"
        )

    in_list = in_deg_seq.int().tolist()
    out_list = out_deg_seq.int().tolist()

    # Generate the initial graph, then remove parallel edges and self-loops.
    g = ig.Graph.Degree_Sequence(out=out_list, in_=in_list, method="simple")
    g_simple = g.simplify(multiple=True, loops=True)

    edges = g_simple.get_edgelist()
    indices = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t()  # [2, E]
    values = torch.ones(indices.shape[1])
    assert indices.size(1) == torch.unique(indices, dim=1).size(
        1
    ), "Duplicate edges detected"
    adjacency = torch.sparse_coo_tensor(
        indices, values, (num_firms, num_firms)
    ).coalesce()

    aggregated = firm_model_to_iot(adjacency, mapping, num_industries)
    missing = required & (aggregated.numpy() == 0)
    if not missing.any():
        return adjacency

    sources, targets = adjacency.indices().numpy().copy()
    source_industries = industries[sources]
    target_industries = industries[targets]
    # Integer counts avoid accumulating floating-point error during swaps.
    counts = np.bincount(
        source_industries * num_industries + target_industries,
        minlength=num_industries**2,
    ).reshape(num_industries, num_industries)
    if (counts.sum(axis=1) < required.sum(axis=1)).any():
        raise ValueError(
            "An industry has too few outgoing edges for its positive IOT pairs"
        )
    if (counts.sum(axis=0) < required.sum(axis=0)).any():
        raise ValueError(
            "An industry has too few incoming edges for its positive IOT pairs"
        )

    edge_keys = set((sources * num_firms + targets).tolist())
    outgoing_order = np.argsort(source_industries, kind="stable")
    incoming_order = np.argsort(target_industries, kind="stable")
    outgoing_offsets = np.concatenate(([0], counts.sum(axis=1).cumsum()))
    incoming_offsets = np.concatenate(([0], counts.sum(axis=0).cumsum()))
    incoming_positions = np.empty(len(targets), dtype=np.int64)
    incoming_positions[incoming_order] = np.arange(len(targets))

    while missing.any():
        repaired = False
        for u, v in np.argwhere(missing):
            if counts[u, v] > 0:
                continue  # A previous swap may have repaired its companion pair too.
            outgoing = outgoing_order[outgoing_offsets[u] : outgoing_offsets[u + 1]]
            incoming = incoming_order[incoming_offsets[v] : incoming_offsets[v + 1]]
            num_candidates = len(outgoing) * len(incoming)
            if num_candidates <= max_swap_attempts:
                proposals = np.random.permutation(num_candidates)
            else:
                proposals = np.random.randint(
                    num_candidates, size=max_swap_attempts, dtype=np.int64
                )

            for proposal in proposals:
                first = outgoing[proposal // len(incoming)]
                second = incoming[proposal % len(incoming)]
                i, b = int(sources[first]), int(targets[first])
                a, j = int(sources[second]), int(targets[second])
                if i == j or a == b:
                    continue
                new_first, new_second = i * num_firms + j, a * num_firms + b
                if new_first in edge_keys or new_second in edge_keys:
                    continue

                x, w = industries[a], industries[b]
                # Because (u, v) is absent, x != u and w != v. Thus the four
                # affected industry pairs are distinct, even when u == v.
                if required[u, w] and counts[u, w] == 1:
                    continue
                if required[x, v] and counts[x, v] == 1:
                    continue

                edge_keys.remove(i * num_firms + b)
                edge_keys.remove(a * num_firms + j)
                edge_keys.update((new_first, new_second))
                targets[first], targets[second] = j, b
                counts[u, w] -= 1
                counts[x, v] -= 1
                counts[u, v] += 1
                counts[x, w] += 1

                # Targets exchange industries, so exchange edge IDs in the
                # incoming buckets. Sources and all bucket sizes stay fixed.
                first_pos, second_pos = (
                    incoming_positions[first],
                    incoming_positions[second],
                )
                incoming_order[first_pos], incoming_order[second_pos] = second, first
                incoming_positions[first], incoming_positions[second] = (
                    second_pos,
                    first_pos,
                )
                repaired = True
                break

        missing = required & (counts == 0)
        if missing.any() and not repaired:
            pairs = [tuple(pair) for pair in np.argwhere(missing).tolist()]
            raise RuntimeError(
                f"Could not find degree-preserving swaps for {len(pairs)} positive IOT "
                f"pairs; first pairs: {pairs[:10]}. Tried up to {max_swap_attempts} "
                "proposals per pair per pass. Try another initial graph, a larger "
                "search budget, or a broader rewiring strategy."
            )

    return torch.sparse_coo_tensor(
        torch.from_numpy(np.stack((sources, targets))),
        torch.ones(len(targets), dtype=adjacency.dtype),
        adjacency.shape,
    ).coalesce()


# -----------------------------------------------------------------------------
# Generate lognormal strength fitnesses
# -----------------------------------------------------------------------------


def generate_initial_strength_fitnesses(
    mean_in_str: float,
    mean_out_str: float,
    var_in_str: float,
    var_out_str: float,
    correlation: float,
    num_of_firms: int,
    monetary_unit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate correlated lognormal in/out strength fitnesses.

    Args:
        mean_in_str: Mean in-strength fitness in dollar units.
        mean_out_str: Mean out-strength fitness in dollar units.
        var_in_str: Variance of in-strength fitness.
        var_out_str: Variance of out-strength fitness.
        correlation: Target correlation between in and out strength fitnesses.
        num_of_firms: Number of firms.
        monetary_unit: Monetary unit for scaling.

    Returns:
        Tuple of (in_strength_seq, out_strength_seq).
    """

    # Compute log-space parameters

    in_str_log_std = torch.sqrt(torch.tensor(var_in_str))
    in_str_log_mean = torch.tensor([mean_in_str]) - torch.log(
        torch.tensor([monetary_unit])
    )

    out_str_log_std = torch.sqrt(torch.tensor(var_out_str))
    out_str_log_mean = torch.tensor([mean_out_str]) - torch.log(
        torch.tensor([monetary_unit])
    )

    # Generate in-strengths
    in_str_seq = torch.exp(in_str_log_std * torch.randn(num_of_firms) + in_str_log_mean)

    # Generate correlated out-strengths
    stdev = ((1 - (correlation**2)) * (out_str_log_std**2)) ** 0.5
    out_str_seq = torch.exp(
        stdev * torch.randn(num_of_firms)
        + out_str_log_mean
        + (correlation * out_str_log_std / in_str_log_std)
        * (in_str_seq.log() - in_str_seq.log().mean())
    )

    # Ensure sum(in_str) == sum(out_str)
    out_str_seq *= in_str_seq.sum() / out_str_seq.sum()

    return in_str_seq, out_str_seq


# -----------------------------------------------------------------------------
# Weight Population
# -----------------------------------------------------------------------------


def populate_weights_fourparams(
    in_deg_seq: torch.Tensor,
    out_deg_seq: torch.Tensor,
    in_str_seq: torch.Tensor,
    out_str_seq: torch.Tensor,
    adjacency_sparse: torch.Tensor,
    theta_k_in: float | torch.Tensor,
    theta_k_out: float | torch.Tensor,
    theta_f_in: float | torch.Tensor,
    theta_f_out: float | torch.Tensor,
) -> torch.Tensor:
    """Populate edge weights based on degrees and strengths.

    Computes weights as:
        W_ij = (f_i^out)^theta_f_out * (f_j^in)^theta_f_in * (k_i^out)^theta_k_out * (k_j^in)^theta_k_in

    Args:
        in_deg_seq: In-degree sequence.
        out_deg_seq: Out-degree sequence.
        in_str_seq: In-strength (total incoming weight) sequence.
        out_str_seq: Out-strength (total outgoing weight) sequence.
        adjacency_sparse: Sparse COO adjacency matrix.
        theta_k_in: Exponent for in-degree term (can be float or tensor).
        theta_k_out: Exponent for out-degree term (can be float or tensor).
        theta_f_in: Exponent for in-strength fitness term (can be float or tensor).
        theta_f_out: Exponent for out-strength fitness term (can be float or tensor).

    Returns:
        Sparse COO tensor with populated weights.
    """
    adjacency_sparse = adjacency_sparse.coalesce()
    row_idx, col_idx = adjacency_sparse.indices()

    # Ensure theta_k_in, theta_k_out, theta_f_in, theta_f_out are tensors for gradient tracking
    if isinstance(theta_k_in, torch.Tensor):
        theta_k_in_val = theta_k_in
    else:
        theta_k_in_val = torch.tensor(theta_k_in, dtype=in_deg_seq.dtype)

    if isinstance(theta_k_out, torch.Tensor):
        theta_k_out_val = theta_k_out
    else:
        theta_k_out_val = torch.tensor(theta_k_out, dtype=out_deg_seq.dtype)

    if isinstance(theta_f_in, torch.Tensor):
        theta_f_in_val = theta_f_in
    else:
        theta_f_in_val = torch.tensor(theta_f_in, dtype=in_deg_seq.dtype)

    if isinstance(theta_f_out, torch.Tensor):
        theta_f_out_val = theta_f_out
    else:
        theta_f_out_val = torch.tensor(theta_f_out, dtype=in_deg_seq.dtype)

    ki_pow = torch.pow(in_deg_seq[col_idx], theta_k_in_val)
    si_pow = torch.pow(in_str_seq[col_idx], theta_f_in_val)
    ko_pow = torch.pow(out_deg_seq[row_idx], theta_k_out_val)
    so_pow = torch.pow(out_str_seq[row_idx], theta_f_out_val)

    weights = so_pow * si_pow * ki_pow * ko_pow

    return torch.sparse_coo_tensor(
        adjacency_sparse.indices(),
        weights,
        size=(in_deg_seq.numel(), in_deg_seq.numel()),
    )
