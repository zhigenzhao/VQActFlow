"""Simplex projection utility using the Duchi et al. (2008) algorithm."""

import torch
from torch import Tensor


def project_onto_simplex(x: Tensor, dim: int = -1) -> Tensor:
    """Project each vector along `dim` onto the probability simplex.

    Uses the sort-based algorithm from Duchi et al. (2008) "Efficient Projections
    onto the l1-Ball for Learning in High Dimensions". No in-place operations
    (autograd-safe).

    Args:
        x: Input tensor of arbitrary shape.
        dim: Dimension along which to project (default: -1).

    Returns:
        Tensor with the same shape as x, where each slice along `dim`
        sums to 1 and all entries are non-negative.
    """
    x_sorted, _ = torch.sort(x, dim=dim, descending=True)
    K = x.shape[dim]
    cumsum = torch.cumsum(x_sorted, dim=dim)

    # rho_indices: 1, 2, ..., K along the target dim
    shape = [1] * x.ndim
    shape[dim] = K
    rho_indices = torch.arange(1, K + 1, device=x.device, dtype=x.dtype).view(shape)

    # Find largest rho where x_sorted[rho] - (cumsum[rho] - 1) / rho > 0
    mask = x_sorted - (cumsum - 1.0) / rho_indices > 0
    # rho is the count of True values along dim (last True position = rho)
    rho = mask.sum(dim=dim, keepdim=True).clamp(min=1)

    # Gather the cumulative sum at position rho-1
    theta = (torch.gather(cumsum, dim, rho.long() - 1) - 1.0) / rho.to(x.dtype)

    return torch.clamp(x - theta, min=0.0)
