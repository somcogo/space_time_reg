import torch
import torch.nn.functional as F


class GridSampleTransformer:
    """Pull-back warp with a deformation phi on the identity grid.

    ``abs_phi`` [B, H*W, 2] holds, for every output pixel, the normalised [-1, 1] position
    (row/y, col/x) to sample the input at: apply(I)(x) = I(phi(x)). The coordinate grid is built
    with linspace(-1, 1) over the pixel centres, which matches grid_sample's align_corners=True.
    grid_sample wants (x, y), so the channels are reversed. Samples outside the image are 0 (air).
    """

    def __init__(self, abs_phi: torch.Tensor, phi_shape: list):
        grid = abs_phi.reshape(phi_shape)                  # [B, H, W, 2] as (y, x)
        self.grid = torch.stack([grid[..., 1], grid[..., 0]], dim=-1)  # (x, y)

    def apply(self, input_img: torch.Tensor, mode: str = 'bilinear') -> torch.Tensor:
        """[B, C, H, W] -> [B, C, H, W]."""
        return F.grid_sample(input_img, self.grid, align_corners=True, mode=mode,
                             padding_mode='zeros')
