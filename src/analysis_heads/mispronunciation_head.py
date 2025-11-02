"""
Mispronunciation detection head using attention alignment.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np


class AlignmentAnalyzer(nn.Module):
    """
    Analyzes attention alignment for mispronunciation detection.
    """

    def __init__(
        self,
        encoder_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Alignment quality scorer
        self.alignment_scorer = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # Score in [0, 1]
        )

    def forward(
        self,
        encoder_states: torch.Tensor,
        attention_weights: torch.Tensor,
        forced_alignment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            encoder_states: [B, T_text, encoder_dim]
            attention_weights: [B, T_mel, T_text] attention alignment from decoder
            forced_alignment: [B, T_text] optional ground truth alignment from MFA

        Returns:
            Dictionary containing:
                - alignment_score: [B, T_text] per-phoneme alignment quality
                - monotonicity_score: [B] overall monotonicity score
                - skip_regions: [B, T_text] regions where phonemes are skipped
                - repetition_regions: [B, T_text] regions with repetition
        """
        B, T_mel, T_text = attention_weights.shape

        # Phoneme-level alignment quality
        alignment_score = self.alignment_scorer(encoder_states).squeeze(-1)  # [B, T_text]

        # Monotonicity analysis
        monotonicity_score = self._compute_monotonicity(attention_weights)

        # Skip detection (low attention mass on phoneme)
        attention_mass = attention_weights.sum(dim=1)  # [B, T_text]
        skip_threshold = 0.5
        skip_regions = (attention_mass < skip_threshold).float()

        # Repetition detection (high variance in attention over time)
        attention_variance = torch.var(attention_weights, dim=1)  # [B, T_text]
        repetition_threshold = 0.1
        repetition_regions = (attention_variance > repetition_threshold).float()

        return {
            "alignment_score": alignment_score,
            "monotonicity_score": monotonicity_score,
            "skip_regions": skip_regions,
            "repetition_regions": repetition_regions,
            "attention_mass": attention_mass,
        }

    def _compute_monotonicity(self, attention_weights: torch.Tensor) -> torch.Tensor:
        """
        Compute monotonicity score of attention alignment.

        Args:
            attention_weights: [B, T_mel, T_text]

        Returns:
            monotonicity_score: [B] scalar score per sample
        """
        B, T_mel, T_text = attention_weights.shape

        # Get attention peak positions over time
        attention_peaks = torch.argmax(attention_weights, dim=2)  # [B, T_mel]

        # Compute differences (should be >= 0 for perfect monotonic)
        diffs = attention_peaks[:, 1:] - attention_peaks[:, :-1]  # [B, T_mel-1]

        # Count monotonic transitions
        monotonic_transitions = (diffs >= 0).float().sum(dim=1)  # [B]

        # Normalize by total transitions
        monotonicity_score = monotonic_transitions / (T_mel - 1)  # [B]

        return monotonicity_score


class MispronunciationDetector(nn.Module):
    """
    Mispronunciation detection head.
    """

    def __init__(
        self,
        encoder_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Feature extraction from encoder states and alignment
        self.feature_extractor = nn.Sequential(
            nn.Linear(encoder_dim + 4, hidden_dim),  # +4 for alignment features
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Binary classifier (correct/incorrect pronunciation)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),  # [correct, incorrect]
        )

        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        encoder_states: torch.Tensor,
        alignment_features: Dict[str, torch.Tensor],
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            encoder_states: [B, T_text, encoder_dim]
            alignment_features: Dictionary from AlignmentAnalyzer
            lengths: [B] phoneme sequence lengths

        Returns:
            Dictionary containing:
                - mispronunciation_logits: [B, T_text, 2] classification logits
                - confidence: [B, T_text] confidence scores
        """
        # Combine encoder states with alignment features
        alignment_score = alignment_features["alignment_score"].unsqueeze(-1)
        monotonicity = alignment_features["monotonicity_score"].unsqueeze(-1).unsqueeze(-1)
        skip_regions = alignment_features["skip_regions"].unsqueeze(-1)
        repetition_regions = alignment_features["repetition_regions"].unsqueeze(-1)

        # Expand monotonicity to match sequence length
        monotonicity = monotonicity.expand(-1, encoder_states.size(1), -1)

        # Concatenate features
        features = torch.cat([
            encoder_states,
            alignment_score,
            monotonicity,
            skip_regions,
            repetition_regions,
        ], dim=-1)  # [B, T_text, encoder_dim + 4]

        # Extract features
        extracted = self.feature_extractor(features)

        # Classify
        logits = self.classifier(extracted)  # [B, T_text, 2]
        confidence = self.confidence_head(extracted).squeeze(-1)  # [B, T_text]

        return {
            "mispronunciation_logits": logits,
            "confidence": confidence,
        }


class MispronunciationDetectionLoss(nn.Module):
    """
    Loss function for mispronunciation detection.
    """

    def __init__(
        self,
        classification_weight: float = 1.0,
        monotonicity_weight: float = 0.5,
    ):
        super().__init__()
        self.classification_weight = classification_weight
        self.monotonicity_weight = monotonicity_weight
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        alignment_features: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            predictions: Dictionary from MispronunciationDetector
            alignment_features: Dictionary from AlignmentAnalyzer
            labels: [B, T_text] binary labels (0=correct, 1=incorrect)
            lengths: [B] sequence lengths

        Returns:
            total_loss: Combined loss
            metrics: Dictionary of metrics
        """
        logits = predictions["mispronunciation_logits"]  # [B, T_text, 2]
        B, T, _ = logits.shape

        # Create mask
        mask = self._get_mask_from_lengths(lengths, T)

        # Classification loss
        logits_flat = logits.reshape(-1, 2)
        labels_flat = labels.reshape(-1)
        mask_flat = mask.reshape(-1)

        ce_loss = self.ce_loss(logits_flat, labels_flat)
        ce_loss = (ce_loss * mask_flat).sum() / mask_flat.sum()

        # Monotonicity regularization (encourage monotonic attention)
        monotonicity_score = alignment_features["monotonicity_score"]
        monotonicity_loss = -(monotonicity_score.mean())  # Negative because we want to maximize

        # Total loss
        total_loss = (
            self.classification_weight * ce_loss +
            self.monotonicity_weight * monotonicity_loss
        )

        # Metrics
        predictions_class = torch.argmax(logits, dim=-1)
        correct = ((predictions_class == labels).float() * mask).sum()
        total = mask.sum()
        accuracy = correct / total

        metrics = {
            "mispronunciation_loss": ce_loss.item(),
            "monotonicity_loss": monotonicity_loss.item(),
            "total_loss": total_loss.item(),
            "accuracy": accuracy.item(),
            "mean_monotonicity_score": alignment_features["monotonicity_score"].mean().item(),
        }

        return total_loss, metrics

    @staticmethod
    def _get_mask_from_lengths(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        """Create mask from lengths."""
        ids = torch.arange(0, max_len, device=lengths.device, dtype=lengths.dtype)
        mask = (ids < lengths.unsqueeze(1)).float()
        return mask


class MispronunciationAnalyzer(nn.Module):
    """
    Complete mispronunciation analysis module.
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

        self.alignment_analyzer = AlignmentAnalyzer(encoder_dim=encoder_dim)
        self.mispronunciation_detector = MispronunciationDetector(encoder_dim=encoder_dim)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        phoneme_lengths: torch.Tensor,
        attention_weights: torch.Tensor,
        forced_alignment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            phoneme_ids: [B, T_text]
            phoneme_lengths: [B]
            attention_weights: [B, T_mel, T_text]
            forced_alignment: [B, T_text] optional

        Returns:
            Complete analysis including alignment and mispronunciation detection
        """
        # Get encoder states
        with torch.set_grad_enabled(self.encoder.training):
            encoder_states = self.encoder(phoneme_ids, phoneme_lengths)

        # Analyze alignment
        alignment_features = self.alignment_analyzer(
            encoder_states,
            attention_weights,
            forced_alignment,
        )

        # Detect mispronunciations
        predictions = self.mispronunciation_detector(
            encoder_states,
            alignment_features,
            phoneme_lengths,
        )

        # Combine results
        results = {**alignment_features, **predictions}

        return results
