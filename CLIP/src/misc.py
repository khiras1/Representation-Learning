import torch
from torch import Tensor
from torch.nn import functional as F


def rank_me(z: Tensor) -> Tensor:
    z = z.cpu()
    sigma = torch.linalg.svdvals(z)
    sigma = F.normalize(sigma, p=1, dim=-1) + 1e-7
    return torch.exp(-(sigma.log() * sigma).sum(dim=-1))
