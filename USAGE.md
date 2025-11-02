# Usage Guide

This guide provides detailed instructions for using the Tacotron-based Speech Analysis System.

## Table of Contents

1. [Installation](#installation)
2. [Data Preparation](#data-preparation)
3. [Training](#training)
4. [Inference](#inference)
5. [Troubleshooting](#troubleshooting)

## Installation

### Step 1: Create Virtual Environment

```bash
# Using conda
conda create -n tacotron python=3.10
conda activate tacotron

# Or using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 2: Install Dependencies

```bash
# Install PyTorch (visit pytorch.org for your specific setup)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Install the package in editable mode
pip install -e .
```

### Step 3: Install Optional Tools

```bash
# For forced alignment
conda install -c conda-forge montreal-forced-aligner

# For Korean support
pip install g2pk jamo

# For development
pip install pytest black flake8
```

## Data Preparation

### LJ Speech (English)

```bash
# 1. Download dataset
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xjf LJSpeech-1.1.tar.bz2 -C data/

# 2. Prepare metadata
python scripts/prepare_ljspeech.py

# Output format (train.txt, val.txt):
# LJ001-0001.wav|This is the text
# LJ001-0002.wav|Another example
```

### KSS (Korean)

```bash
# 1. Download from Kaggle or AI Hub
# Extract to data/kss/

# 2. Prepare metadata
python scripts/prepare_kss.py

# Output format:
# 1_0000.wav|이것은 텍스트입니다
# 1_0001.wav|다른 예시
```

### Custom Dataset

Create metadata files in this format:
```
audio_file_1.wav|Transcription text 1
audio_file_2.wav|Transcription text 2
```

## Training

### Stage 1: Train Base Tacotron 2

```bash
# English
python train_tacotron.py --config configs/tacotron2_en.yaml

# Korean
python train_tacotron.py --config configs/tacotron2_ko.yaml

# Resume training
python train_tacotron.py \
    --config configs/tacotron2_en.yaml \
    --resume checkpoints/tacotron2_en/tacotron2_epoch_100.pt
```

**Training Tips:**
- Start with batch_size=16 if you have limited GPU memory
- Expected training time: 2-3 days on a single GPU for 500 epochs
- Monitor attention alignment in TensorBoard
- Good alignment should be diagonal and monotonic

### Stage 2: Train with GST (Optional)

If you want style/emotion modeling, train Tacotron with GST:

```python
# Modify your training script to use Tacotron2WithGST
from src.models import Tacotron2WithGST, GST

tacotron = Tacotron2(num_chars=num_symbols)
gst = GST(n_mel_channels=80)
model = Tacotron2WithGST(tacotron, gst)
```

### Stage 3: Extract Features for Analysis

```bash
# Extract F0, energy, duration using Montreal Forced Aligner
mfa align data/ljspeech/wavs \
    data/ljspeech/lexicon.txt \
    english_mfa \
    data/ljspeech/alignments

# Create prosody annotations
python scripts/extract_prosody_features.py \
    --data_dir data/ljspeech \
    --output data/ljspeech/prosody_annotations.json
```

### Stage 4: Train Analysis Heads

```bash
# Prosody analysis
python train_analysis.py \
    --config configs/tacotron2_en.yaml \
    --task prosody \
    --tacotron_checkpoint checkpoints/tacotron2_en/tacotron2_best.pt

# Emotion recognition
python train_analysis.py \
    --config configs/tacotron2_en.yaml \
    --task emotion \
    --gst_checkpoint checkpoints/tacotron2_en/tacotron2_gst_best.pt

# Pronunciation error detection
python train_analysis.py \
    --config configs/tacotron2_en.yaml \
    --task mispronunciation \
    --tacotron_checkpoint checkpoints/tacotron2_en/tacotron2_best.pt
```

## Inference

### Prosody Analysis

```python
import torch
from src.models import Tacotron2
from src.analysis_heads import ProsodyAnalyzer
from src.data import MultilingualTextProcessor
from src.utils import get_symbol_to_id, get_num_symbols

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tacotron = Tacotron2(num_chars=get_num_symbols())
checkpoint = torch.load('checkpoints/tacotron2_best.pt', map_location=device)
tacotron.load_state_dict(checkpoint['model_state_dict'])

prosody_analyzer = ProsodyAnalyzer(
    tacotron_encoder=tacotron.encoder,
    freeze_encoder=True
).to(device)
prosody_checkpoint = torch.load('checkpoints/prosody_head_best.pt', map_location=device)
prosody_analyzer.load_state_dict(prosody_checkpoint['model_state_dict'])
prosody_analyzer.eval()

# Process text
text_processor = MultilingualTextProcessor()
symbol_to_id = get_symbol_to_id()

text = "Hello world"
phoneme_ids, lang_id = text_processor.text_to_sequence(text, symbol_to_id)
phoneme_ids = torch.LongTensor(phoneme_ids).unsqueeze(0).to(device)
lengths = torch.LongTensor([len(phoneme_ids[0])]).to(device)

# Predict prosody
with torch.no_grad():
    predictions = prosody_analyzer(phoneme_ids, lengths)

print("Predicted F0:", predictions['f0'])
print("Predicted Energy:", predictions['energy'])
print("Predicted Duration:", predictions['duration'])
```

### Emotion Recognition

```python
import torch
from src.models import GST
from src.analysis_heads import EmotionAnalyzer, EMOTION_LABELS
from src.data import AudioProcessor

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

gst = GST(n_mel_channels=80)
emotion_analyzer = EmotionAnalyzer(
    gst_module=gst,
    num_emotions=7,
    freeze_gst=True
).to(device)

checkpoint = torch.load('checkpoints/emotion_head_best.pt', map_location=device)
emotion_analyzer.load_state_dict(checkpoint['model_state_dict'])
emotion_analyzer.eval()

# Load audio
audio_processor = AudioProcessor(sample_rate=22050)
audio = audio_processor.load_audio('path/to/audio.wav')
mel = audio_processor.compute_mel_spectrogram(audio)
mel = torch.FloatTensor(mel).unsqueeze(0).to(device)

# Predict emotion
with torch.no_grad():
    predictions = emotion_analyzer(mel)
    logits = predictions['emotion_logits']
    emotion_id = torch.argmax(logits, dim=1).item()
    emotion = EMOTION_LABELS[emotion_id]

print(f"Detected emotion: {emotion}")
print(f"Confidence: {torch.softmax(logits, dim=1)[0, emotion_id].item():.3f}")
```

### TTS Synthesis

```python
import torch
from src.models import Tacotron2
from src.data import MultilingualTextProcessor
from src.utils import get_symbol_to_id, get_num_symbols

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
tacotron = Tacotron2(num_chars=get_num_symbols()).to(device)
checkpoint = torch.load('checkpoints/tacotron2_best.pt', map_location=device)
tacotron.load_state_dict(checkpoint['model_state_dict'])
tacotron.eval()

# Process text
text_processor = MultilingualTextProcessor()
symbol_to_id = get_symbol_to_id()

text = "Hello, this is a test."
phoneme_ids, lang_id = text_processor.text_to_sequence(text, symbol_to_id)
phoneme_ids = torch.LongTensor(phoneme_ids).unsqueeze(0).to(device)
lengths = torch.LongTensor([len(phoneme_ids[0])]).to(device)

# Generate mel-spectrogram
with torch.no_grad():
    outputs = tacotron.inference(phoneme_ids, lengths)
    mel = outputs['mel_outputs_postnet']

print("Generated mel shape:", mel.shape)

# To convert to audio, use a vocoder like WaveGlow or HiFi-GAN
# vocoder = load_vocoder()
# audio = vocoder.inference(mel)
```

## Monitoring with TensorBoard

```bash
# View training progress
tensorboard --logdir logs/

# Navigate to http://localhost:6006
```

## Troubleshooting

### Issue: Out of Memory (OOM)

**Solution:**
```yaml
# Reduce batch size in config
training:
  batch_size: 8  # or even smaller
```

### Issue: Poor Attention Alignment

**Symptoms:** Attention is not diagonal, has skips or repetitions

**Solutions:**
1. Train longer (attention usually improves after 100-200 epochs)
2. Use guided attention loss
3. Check data quality (audio-text alignment)
4. Reduce learning rate

### Issue: NaN Loss

**Solutions:**
1. Reduce learning rate
2. Check for corrupted audio files
3. Normalize audio properly
4. Use gradient clipping (already implemented)

### Issue: Slow Training

**Solutions:**
1. Use GPU (CUDA)
2. Increase num_workers in DataLoader
3. Use mixed precision training (add to code):
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Issue: Korean G2P Not Working

**Solution:**
```bash
# Install Korean dependencies
pip install g2pk jamo

# Verify installation
python -c "from g2pk import G2p; g2p = G2p(); print(g2p('안녕하세요'))"
```

## Best Practices

1. **Data Quality**: Ensure clean audio-text pairs
2. **Validation**: Monitor validation loss, not just training loss
3. **Checkpoints**: Save checkpoints regularly
4. **Experiments**: Use different configs for experiments
5. **Logging**: Use TensorBoard or Weights & Biases for tracking

## Next Steps

- Fine-tune on your specific dataset
- Experiment with different architectures
- Combine multiple analysis tasks (multi-task learning)
- Deploy models for production use
