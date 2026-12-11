"""
GeoCLIP Model: CLIP Vision Encoder + Regression Head for Geolocation
"""
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPConfig
import config


class GeoCLIP(nn.Module):
    """
    CLIP Vision Encoder + MLP head for lat/lon regression
    """

    def __init__(
        self,
        model_name=config.MODEL_NAME,
        freeze_backbone=config.FREEZE_BACKBONE,
        hidden_dim=config.HIDDEN_DIM,
        dropout=config.DROPOUT,
        load_pretrained_backbone=True
    ):
        super().__init__()

        # Load CLIP vision encoder (skip Hub download when loading full weights from checkpoint)
        if load_pretrained_backbone:
            self.clip = CLIPModel.from_pretrained(model_name)
        else:
            self.clip = CLIPModel(CLIPConfig())
        self.vision_config = self.clip.config.vision_config
        self.embed_dim = self.vision_config.hidden_size

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.clip.vision_model.parameters():
                param.requires_grad = False
            print(f"Frozen CLIP vision encoder ({sum(p.numel() for p in self.clip.vision_model.parameters()):,} params)")
        else:
            print(f"Fine-tuning CLIP vision encoder ({sum(p.numel() for p in self.clip.vision_model.parameters()):,} params)")

        # Regression head
        self.head = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # lat, lon
        )

        # Initialize head weights
        self._init_head()

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total params: {total_params:,} | Trainable: {trainable_params:,}")

    def _init_head(self):
        """Initialize head with small weights"""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, pixel_values):
        """
        Args:
            pixel_values: (B, 3, H, W) normalized images
        Returns:
            coords: (B, 2) lat, lon in degrees
        """
        # Get CLIP vision features
        vision_outputs = self.clip.vision_model(pixel_values=pixel_values)
        pooled_output = vision_outputs.pooler_output  # (B, embed_dim)

        # Regression head
        coords = self.head(pooled_output)

        return coords

    def get_features(self, pixel_values):
        """Get CLIP features without head (for analysis)"""
        with torch.no_grad():
            vision_outputs = self.clip.vision_model(pixel_values=pixel_values)
            return vision_outputs.pooler_output


class GeoCLIPClassification(nn.Module):
    """
    Alternative: Grid classification approach
    Divides world into grid cells, predicts cell + offset
    """

    def __init__(
        self,
        model_name=config.MODEL_NAME,
        freeze_backbone=config.FREEZE_BACKBONE,
        hidden_dim=config.HIDDEN_DIM,
        dropout=config.DROPOUT,
        grid_size=1.0  # degrees per cell
    ):
        super().__init__()

        self.grid_size = grid_size
        self.lat_bins = int(180 / grid_size)  # -90 to 90
        self.lon_bins = int(360 / grid_size)  # -180 to 180
        self.num_classes = self.lat_bins * self.lon_bins

        print(f"Grid: {self.lat_bins} x {self.lon_bins} = {self.num_classes} cells")

        # Load CLIP
        self.clip = CLIPModel.from_pretrained(model_name)
        self.embed_dim = self.clip.config.vision_config.hidden_size

        if freeze_backbone:
            for param in self.clip.vision_model.parameters():
                param.requires_grad = False

        # Classification head
        self.cls_head = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes)
        )

        # Offset regression head (residual within cell)
        self.offset_head = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)
        )

        self._init_heads()

    def _init_heads(self):
        for m in list(self.cls_head.modules()) + list(self.offset_head.modules()):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def coords_to_cell(self, lat, lon):
        """Convert lat/lon to grid cell index"""
        lat_idx = ((lat + 90) / self.grid_size).long().clamp(0, self.lat_bins - 1)
        lon_idx = ((lon + 180) / self.grid_size).long().clamp(0, self.lon_bins - 1)
        return lat_idx * self.lon_bins + lon_idx

    def cell_to_coords(self, cell_idx):
        """Convert cell index to center lat/lon"""
        lat_idx = cell_idx // self.lon_bins
        lon_idx = cell_idx % self.lon_bins
        lat = lat_idx * self.grid_size - 90 + self.grid_size / 2
        lon = lon_idx * self.grid_size - 180 + self.grid_size / 2
        return lat, lon

    def forward(self, pixel_values):
        vision_outputs = self.clip.vision_model(pixel_values=pixel_values)
        pooled = vision_outputs.pooler_output

        cls_logits = self.cls_head(pooled)
        offset = self.offset_head(pooled)  # offset in degrees

        return cls_logits, offset


if __name__ == "__main__":
    # Test model
    model = GeoCLIP()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")
    print(f"Sample output: {out[0]}")