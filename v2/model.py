"""
GeoCLIP v2 Architecture:
- Multi-scale Random Fourier Feature Location Encoder on 3D unit-sphere coordinates
- Residual Image Adapter on frozen StreetCLIP 768-d embeddings
- Contrastive Image-to-GPS alignment + GPS Gallery retrieval
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


def coords_to_unit_sphere(coords_deg: torch.Tensor) -> torch.Tensor:
    """
    Convert (lat, lon) in degrees -> (x, y, z) on unit sphere S^2.
    Avoids +/-180 longitude wrap discontinuity and polar distortion.

    Args:
        coords_deg: (B, 2) tensor of [latitude, longitude] in degrees.
    Returns:
        (B, 3) unit sphere coordinates.
    """
    lat_rad = torch.deg2rad(coords_deg[:, 0])
    lon_rad = torch.deg2rad(coords_deg[:, 1])
    cos_lat = torch.cos(lat_rad)
    x = cos_lat * torch.cos(lon_rad)
    y = cos_lat * torch.sin(lon_rad)
    z = torch.sin(lat_rad)
    return torch.stack([x, y, z], dim=-1)


def haversine_km(coords1: torch.Tensor, coords2: torch.Tensor) -> torch.Tensor:
    """
    Great-circle distance in kilometers between (N, 2) lat/lon degree tensors.
    """
    lat1 = torch.deg2rad(coords1[:, 0])
    lon1 = torch.deg2rad(coords1[:, 1])
    lat2 = torch.deg2rad(coords2[:, 0])
    lon2 = torch.deg2rad(coords2[:, 1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    c = 2 * torch.asin(torch.sqrt(torch.clamp(a, 0.0, 1.0)))
    return 6371.0 * c


class GaussianFourierEncoding(nn.Module):
    """Fixed Random Fourier Features for 3D unit-sphere coordinates at a given sigma."""

    def __init__(self, sigma: float, output_dim: int = 256, input_dim: int = 3):
        super().__init__()
        if output_dim % 2 != 0:
            raise ValueError("output_dim must be even for sin/cos pairs")
        b = torch.randn(input_dim, output_dim // 2) * sigma
        self.register_buffer("b", b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.b)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class LocationEncoder(nn.Module):
    """
    Multi-scale Location Encoder (inspired by GeoCLIP, Vivanco et al. NeurIPS 2023).
    Sums representations across spatial frequency scales (global -> regional -> local).
    """

    def __init__(
        self,
        sigmas=config.RFF_SIGMAS,
        rff_dim: int = config.RFF_DIM,
        embed_dim: int = config.EMBED_DIM,
    ):
        super().__init__()
        self.encoders = nn.ModuleList([GaussianFourierEncoding(s, rff_dim) for s in sigmas])
        self.caps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(rff_dim, 1024),
                nn.ReLU(inplace=True),
                nn.Linear(1024, 1024),
                nn.ReLU(inplace=True),
                nn.Linear(1024, embed_dim),
            )
            for _ in sigmas
        ])

    def forward(self, coords_deg: torch.Tensor) -> torch.Tensor:
        xyz = coords_to_unit_sphere(coords_deg)
        out = 0
        for rff, mlp in zip(self.encoders, self.caps):
            out = out + mlp(rff(xyz))
        return F.normalize(out, dim=-1)


class ImageAdapter(nn.Module):
    """
    Lightweight residual projection head on top of frozen StreetCLIP 768-d features.
    """

    def __init__(self, in_dim: int = config.BACKBONE_DIM, embed_dim: int = config.EMBED_DIM):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x.float(), dim=-1)
        h = self.proj(x)
        h = h + self.mlp(h)
        return F.normalize(h, dim=-1)


class GeoCLIPv2(nn.Module):
    """
    Contrastive Image-GPS model operating on pre-extracted StreetCLIP features.
    """

    def __init__(
        self,
        backbone_dim: int = config.BACKBONE_DIM,
        embed_dim: int = config.EMBED_DIM,
        sigmas=config.RFF_SIGMAS,
        rff_dim: int = config.RFF_DIM,
        queue_size: int = config.QUEUE_SIZE,
    ):
        super().__init__()
        self.image_adapter = ImageAdapter(backbone_dim, embed_dim)
        self.location_encoder = LocationEncoder(sigmas, rff_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

        # FIFO GPS queue for rich hard/random negatives without huge batch sizes
        self.queue_size = queue_size
        self.register_buffer("gps_queue", torch.zeros(queue_size, 2))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_full", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def enqueue_gps(self, coords: torch.Tensor):
        batch_size = coords.shape[0]
        if batch_size >= self.queue_size:
            self.gps_queue.copy_(coords[: self.queue_size])
            self.queue_ptr.zero_()
            self.queue_full.fill_(True)
            return

        ptr = int(self.queue_ptr.item())
        end = ptr + batch_size
        if end <= self.queue_size:
            self.gps_queue[ptr:end] = coords
        else:
            first = self.queue_size - ptr
            self.gps_queue[ptr:] = coords[:first]
            self.gps_queue[: batch_size - first] = coords[first:]
            self.queue_full.fill_(True)

        next_ptr = end % self.queue_size
        if next_ptr == 0 and end >= self.queue_size:
            self.queue_full.fill_(True)
        self.queue_ptr[0] = next_ptr

    def get_active_queue(self) -> torch.Tensor:
        if self.queue_full.item():
            return self.gps_queue
        ptr = int(self.queue_ptr.item())
        return self.gps_queue[:ptr]

    def encode_image(self, image_embeds: torch.Tensor) -> torch.Tensor:
        return self.image_adapter(image_embeds)

    def encode_location(self, coords_deg: torch.Tensor) -> torch.Tensor:
        return self.location_encoder(coords_deg)

    def forward_contrastive(self, image_embeds: torch.Tensor, coords_deg: torch.Tensor) -> torch.Tensor:
        """
        Compute InfoNCE loss aligning image embeddings with true GPS vs batch + queue negatives.
        """
        img_feat = self.encode_image(image_embeds)  # (B, D)

        queue_coords = self.get_active_queue()
        if queue_coords.numel() > 0:
            all_coords = torch.cat([coords_deg, queue_coords], dim=0)
        else:
            all_coords = coords_deg

        loc_feat = self.encode_location(all_coords)  # (B + Q, D)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (img_feat @ loc_feat.T)  # (B, B + Q)

        labels = torch.arange(image_embeds.shape[0], device=image_embeds.device)
        loss = F.cross_entropy(logits, labels)

        self.enqueue_gps(coords_deg.detach())
        return loss


def compute_geolocation_metrics(pred_coords: torch.Tensor, true_coords: torch.Tensor) -> dict:
    """Compute standard geolocation benchmark metrics (median km, mean km, accuracy thresholds)."""
    dist = haversine_km(pred_coords, true_coords)
    return {
        "median_km": dist.median().item(),
        "mean_km": dist.mean().item(),
        "acc_1km": (dist <= 1.0).float().mean().item(),
        "acc_25km": (dist <= 25.0).float().mean().item(),
        "acc_100km": (dist <= 100.0).float().mean().item(),
        "acc_200km": (dist <= 200.0).float().mean().item(),
        "acc_750km": (dist <= 750.0).float().mean().item(),
        "acc_2500km": (dist <= 2500.0).float().mean().item(),
    }
