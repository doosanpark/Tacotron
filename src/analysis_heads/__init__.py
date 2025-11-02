"""Analysis heads module."""
from .prosody_head import (
    ProsodyRegressor,
    ProsodyAnalyzer,
    VariancePredictorLoss,
)
from .emotion_head import (
    EmotionClassifier,
    EmotionAnalyzer,
    EmotionClassificationLoss,
    MultiTaskEmotionClassifier,
    EMOTION_LABELS,
    EMOTION_TO_ID,
)
from .mispronunciation_head import (
    AlignmentAnalyzer,
    MispronunciationDetector,
    MispronunciationAnalyzer,
    MispronunciationDetectionLoss,
)

__all__ = [
    "ProsodyRegressor",
    "ProsodyAnalyzer",
    "VariancePredictorLoss",
    "EmotionClassifier",
    "EmotionAnalyzer",
    "EmotionClassificationLoss",
    "MultiTaskEmotionClassifier",
    "EMOTION_LABELS",
    "EMOTION_TO_ID",
    "AlignmentAnalyzer",
    "MispronunciationDetector",
    "MispronunciationAnalyzer",
    "MispronunciationDetectionLoss",
]
