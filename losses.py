"""
Loss functions for geolocation training
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Compute Haversine distance between two sets of coordinates in degrees
    Returns distance in kilometers
    """
    # Convert to radians
    lat1, lon1, lat2, lon2 = map(torch.deg2rad, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    c = 2 * torch.asin(torch.sqrt(torch.clamp(a, 0, 1)))
    
    # Earth radius in km
    R = 6371.0
    return R * c


class HaversineLoss(nn.Module):
    """
    Haversine loss for geolocation regression
    Directly optimizes great-circle distance
    """
    
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, 2) predicted lat, lon
            target: (B, 2) ground truth lat, lon
        Returns:
            Scalar loss (mean distance in km)
        """
        pred_lat, pred_lon = pred[:, 0], pred[:, 1]
        target_lat, target_lon = target[:, 0], target[:, 1]
        
        dist = haversine_distance(pred_lat, pred_lon, target_lat, target_lon)
        
        if self.reduction == 'mean':
            return dist.mean()
        elif self.reduction == 'sum':
            return dist.sum()
        else:
            return dist


class WeightedHaversineLoss(nn.Module):
    """
    Haversine loss with latitude weighting
    (errors near poles are less meaningful due to longitude convergence)
    """
    
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred, target):
        pred_lat, pred_lon = pred[:, 0], pred[:, 1]
        target_lat, target_lon = target[:, 0], target[:, 1]
        
        dist = haversine_distance(pred_lat, pred_lon, target_lat, target_lon)
        
        # Weight by cos(lat) to account for longitude convergence at poles
        weight = torch.cos(torch.deg2rad(target_lat)).clamp(min=0.1)
        weighted_dist = dist * weight
        
        if self.reduction == 'mean':
            return weighted_dist.mean()
        elif self.reduction == 'sum':
            return weighted_dist.sum()
        else:
            return weighted_dist


class CombinedLoss(nn.Module):
    """
    Combined MSE + Haversine loss
    MSE helps with convergence, Haversine with geographic accuracy
    """
    
    def __init__(self, mse_weight=0.1, haversine_weight=1.0, reduction='mean'):
        super().__init__()
        self.mse_weight = mse_weight
        self.haversine_weight = haversine_weight
        self.mse = nn.MSELoss(reduction=reduction)
        self.haversine = HaversineLoss(reduction=reduction)
    
    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        hav_loss = self.haversine(pred, target)
        return self.mse_weight * mse_loss + self.haversine_weight * hav_loss


class GridClassificationLoss(nn.Module):
    """
    Loss for grid classification + offset regression
    """
    
    def __init__(self, cls_weight=1.0, offset_weight=0.1, grid_size=1.0):
        super().__init__()
        self.cls_weight = cls_weight
        self.offset_weight = offset_weight
        self.grid_size = grid_size
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
    
    def coords_to_cell(self, lat, lon, lat_bins, lon_bins):
        lat_idx = ((lat + 90) / self.grid_size).long().clamp(0, lat_bins - 1)
        lon_idx = ((lon + 180) / self.grid_size).long().clamp(0, lon_bins - 1)
        return lat_idx * lon_bins + lon_idx
    
    def cell_to_center(self, cell_idx, lat_bins, lon_bins):
        lat_idx = cell_idx // lon_bins
        lon_idx = cell_idx % lon_bins
        lat = lat_idx * self.grid_size - 90 + self.grid_size / 2
        lon = lon_idx * self.grid_size - 180 + self.grid_size / 2
        return lat, lon
    
    def forward(self, cls_logits, offset_pred, target_lat, target_lon, lat_bins, lon_bins):
        """
        Args:
            cls_logits: (B, num_classes)
            offset_pred: (B, 2) offset in degrees from cell center
            target_lat, target_lon: (B,) ground truth
        """
        # Target cell
        target_cell = self.coords_to_cell(target_lat, target_lon, lat_bins, lon_bins)
        
        # Classification loss
        cls_loss = self.ce_loss(cls_logits, target_cell)
        
        # Offset loss: predict offset from cell center
        cell_center_lat, cell_center_lon = self.cell_to_center(target_cell, lat_bins, lon_bins)
        target_offset_lat = target_lat - cell_center_lat
        target_offset_lon = target_lon - cell_center_lon
        target_offset = torch.stack([target_offset_lat, target_offset_lon], dim=1)
        
        offset_loss = self.mse_loss(offset_pred, target_offset)
        
        return self.cls_weight * cls_loss + self.offset_weight * offset_loss


def compute_metrics(pred, target):
    """
    Compute evaluation metrics
    Args:
        pred: (B, 2) predicted lat, lon
        target: (B, 2) ground truth lat, lon
    Returns:
        dict of metrics
    """
    pred_lat, pred_lon = pred[:, 0], pred[:, 1]
    target_lat, target_lon = target[:, 0], target[:, 1]
    
    # Haversine distance
    dist_km = haversine_distance(pred_lat, pred_lon, target_lat, target_lon)
    
    metrics = {
        'mean_km': dist_km.mean().item(),
        'median_km': dist_km.median().item(),
        'acc_1km': (dist_km < 1).float().mean().item(),
        'acc_25km': (dist_km < 25).float().mean().item(),
        'acc_100km': (dist_km < 100).float().mean().item(),
        'acc_500km': (dist_km < 500).float().mean().item(),
        'acc_1000km': (dist_km < 1000).float().mean().item(),
        'acc_2500km': (dist_km < 2500).float().mean().item(),
    }
    
    return metrics


if __name__ == "__main__":
    # Test losses
    pred = torch.tensor([[40.7128, -74.0060], [34.0522, -118.2437]])  # NYC, LA
    target = torch.tensor([[40.7580, -73.9855], [34.0522, -118.2437]])  # Times Square, LA
    
    hav_loss = HaversineLoss()
    print(f"Haversine loss: {hav_loss(pred, target):.2f} km")
    
    comb_loss = CombinedLoss()
    print(f"Combined loss: {comb_loss(pred, target):.2f}")
    
    metrics = compute_metrics(pred, target)
    print(f"Metrics: {metrics}")