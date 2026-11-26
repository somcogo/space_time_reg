import torch


def generate_coord_tensor(dims, device, min_coord=-1, max_coord=1, dtype=None) -> torch.Tensor:
    """Identity grid [prod(dims), len(dims)]: 'ij' indexing, so for (H, W) the rows are ordered
    row-major and the channels are (row/y, col/x), each linspace(-1, 1) over the pixel centres.
    dtype None = the default dtype (float32: the identity warp is then exact to ~3e-6)."""
    axes = [torch.linspace(min_coord, max_coord, n, dtype=dtype) for n in dims]
    grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1)
    return grid.view(-1, len(dims)).to(device)


def phi_shape(H: int, W: int) -> list:
    """Shape of a deformation on the (H, W) image grid: [-1, H, W, 2]."""
    return [-1, H, W, 2]
