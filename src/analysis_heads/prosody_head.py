"""
Prosody analysis head for F0, energy, and duration prediction.
"""
import torch
import torch.nn as nn
from typing import Dict, Tuple


class ProsodyRegressor(nn.Module):
    """
    Prosody regression head for predicting F0, energy, and duration.
    """

    def __init__(
        self,
        encoder_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        # F0 prediction head
        self.f0_head = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Energy prediction head
        self.energy_head = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Duration prediction head (phoneme-level)
        self.duration_head = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),  # Duration should be positive
        )

    def forward(
        self,
        encoder_states: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            encoder_states: [B, T, encoder_dim] encoder hidden states
            lengths: [B] sequence lengths

        Returns:
            Dictionary containing:
                - f0: [B, T] predicted F0 contour
                - energy: [B, T] predicted energy
                - duration: [B, T] predicted phoneme durations
        """
        # Predict F0
        f0 = self.f0_head(encoder_states).squeeze(-1)  # [B, T]

        # Predict energy
        energy = self.energy_head(encoder_states).squeeze(-1)  # [B, T]

        # Predict duration
        duration = self.duration_head(encoder_states).squeeze(-1)  # [B, T]

        return {
            "f0": f0,
            "energy": energy,
            "duration": duration,
        }


class VariancePredictorLoss(nn.Module):
    """
    Loss function for prosody regression.
    """

    def __init__(
        self,
        f0_loss_weight: float = 1.0,
        energy_loss_weight: float = 1.0,
        duration_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.f0_loss_weight = f0_loss_weight
        self.energy_loss_weight = energy_loss_weight
        self.duration_loss_weight = duration_loss_weight

        self.mse = nn.MSELoss(reduction='none')
        self.mae = nn.L1Loss(reduction='none')

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            predictions: Dictionary of predicted values
            targets: Dictionary of target values
            lengths: [B] sequence lengths

        Returns:
            total_loss: Total weighted loss
            loss_dict: Dictionary of individual losses
        """
        batch_size = lengths.size(0)
        max_len = predictions["f0"].size(1)

        # Create mask
        mask = self._get_mask_from_lengths(lengths, max_len)

        # F0 loss (MSE)
        f0_loss = self.mse(predictions["f0"], targets["f0"])
        f0_loss = (f0_loss * mask).sum() / mask.sum()

        # Energy loss (MSE)
        energy_loss = self.mse(predictions["energy"], targets["energy"])
        energy_loss = (energy_loss * mask).sum() / mask.sum()

        # Duration loss (MAE, more robust for duration)
        duration_loss = self.mae(predictions["duration"], targets["duration"])
        duration_loss = (duration_loss * mask).sum() / mask.sum()

        # Total loss
        total_loss = (
            self.f0_loss_weight * f0_loss +
            self.energy_loss_weight * energy_loss +
            self.duration_loss_weight * duration_loss
        )

        loss_dict = {
            "f0_loss": f0_loss.item(),
            "energy_loss": energy_loss.item(),
            "duration_loss": duration_loss.item(),
            "total_prosody_loss": total_loss.item(),
        }

        return total_loss, loss_dict

    @staticmethod
    def _get_mask_from_lengths(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        """Create mask from lengths."""
        ids = torch.arange(0, max_len, device=lengths.device, dtype=lengths.dtype)
        mask = (ids < lengths.unsqueeze(1)).float()
        return mask


class ProsodyAnalyzer(nn.Module):
    """
    Complete prosody analysis module.
    Combines frozen Tacotron encoder with prosody regression head.
    """

    def __init__(
        self,
        tacotron_encoder: nn.Module,
        encoder_dim: int = 512,
        freeze_encoder: bool = True,
    ):
        super().__init__()

        self.encoder = tacotron_encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.prosody_head = ProsodyRegressor(encoder_dim=encoder_dim)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        phoneme_lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            phoneme_ids: [B, T] phoneme IDs
            phoneme_lengths: [B] sequence lengths

        Returns:
            Prosody predictions
        """
        # Get encoder states
        with torch.set_grad_enabled(self.encoder.training):
            encoder_states = self.encoder(phoneme_ids, phoneme_lengths)

        # Predict prosody
        predictions = self.prosody_head(encoder_states, phoneme_lengths)

        return predictions
