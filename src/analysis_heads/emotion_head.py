"""
Emotion classification head using GST embeddings.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class EmotionClassifier(nn.Module):
    """
    Emotion classification head using style embeddings.
    """

    def __init__(
        self,
        style_embedding_dim: int = 256,
        num_emotions: int = 7,  # neutral, happy, sad, angry, fear, disgust, surprise
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.num_emotions = num_emotions

        self.classifier = nn.Sequential(
            nn.Linear(style_embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_emotions),
        )

    def forward(self, style_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            style_embedding: [B, style_embedding_dim] style embedding from GST

        Returns:
            logits: [B, num_emotions] emotion logits
        """
        logits = self.classifier(style_embedding)
        return logits


class EmotionClassificationLoss(nn.Module):
    """
    Loss function for emotion classification.
    """

    def __init__(
        self,
        num_emotions: int = 7,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.num_emotions = num_emotions
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple:
        """
        Args:
            logits: [B, num_emotions]
            labels: [B] emotion labels

        Returns:
            loss: Cross-entropy loss
            metrics: Dictionary of metrics
        """
        loss = self.criterion(logits, labels)

        # Calculate accuracy
        predictions = torch.argmax(logits, dim=1)
        accuracy = (predictions == labels).float().mean()

        metrics = {
            "emotion_loss": loss.item(),
            "emotion_accuracy": accuracy.item(),
        }

        return loss, metrics


class MultiTaskEmotionClassifier(nn.Module):
    """
    Multi-task emotion classifier with both arousal/valence regression
    and discrete emotion classification.
    """

    def __init__(
        self,
        style_embedding_dim: int = 256,
        num_emotions: int = 7,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Shared feature extraction
        self.shared_layers = nn.Sequential(
            nn.Linear(style_embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Discrete emotion classification
        self.emotion_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_emotions),
        )

        # Arousal regression
        self.arousal_regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),  # Arousal in [-1, 1]
        )

        # Valence regression
        self.valence_regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),  # Valence in [-1, 1]
        )

    def forward(self, style_embedding: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            style_embedding: [B, style_embedding_dim]

        Returns:
            Dictionary containing:
                - emotion_logits: [B, num_emotions]
                - arousal: [B, 1]
                - valence: [B, 1]
        """
        # Shared features
        features = self.shared_layers(style_embedding)

        # Predictions
        emotion_logits = self.emotion_classifier(features)
        arousal = self.arousal_regressor(features)
        valence = self.valence_regressor(features)

        return {
            "emotion_logits": emotion_logits,
            "arousal": arousal,
            "valence": valence,
        }


class EmotionAnalyzer(nn.Module):
    """
    Complete emotion analysis module.
    Combines GST with emotion classification head.
    """

    def __init__(
        self,
        gst_module: nn.Module,
        style_embedding_dim: int = 256,
        num_emotions: int = 7,
        freeze_gst: bool = True,
        use_multitask: bool = False,
    ):
        super().__init__()

        self.gst = gst_module
        if freeze_gst:
            for param in self.gst.parameters():
                param.requires_grad = False

        self.use_multitask = use_multitask

        if use_multitask:
            self.emotion_head = MultiTaskEmotionClassifier(
                style_embedding_dim=style_embedding_dim,
                num_emotions=num_emotions,
            )
        else:
            self.emotion_head = EmotionClassifier(
                style_embedding_dim=style_embedding_dim,
                num_emotions=num_emotions,
            )

    def forward(
        self,
        mel_spectrogram: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            mel_spectrogram: [B, n_mel_channels, T] mel-spectrogram

        Returns:
            Emotion predictions
        """
        # Extract style embedding
        with torch.set_grad_enabled(self.gst.training):
            style_embedding = self.gst(mel_spectrogram)

        # Classify emotion
        predictions = self.emotion_head(style_embedding)

        if self.use_multitask:
            return predictions
        else:
            return {"emotion_logits": predictions}


# Emotion label mappings
EMOTION_LABELS = {
    0: "neutral",
    1: "happy",
    2: "sad",
    3: "angry",
    4: "fear",
    5: "disgust",
    6: "surprise",
}

EMOTION_TO_ID = {v: k for k, v in EMOTION_LABELS.items()}
