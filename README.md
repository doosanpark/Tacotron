# Tacotron 기반 음성 분석 시스템

Tacotron 2를 기반으로 한 종합 음성 분석 시스템으로 운율 분석, 감정 인식, 발음 오류 검출을 지원합니다. 영어와 한국어를 모두 지원합니다.

## 개요

이 프로젝트는 Tacotron 2 TTS 아키텍처 기반의 멀티태스크 음성 분석 시스템을 구현합니다:

1. **TTS 사전학습**: 스타일/감정 임베딩을 위한 Global Style Tokens(GST)를 포함한 Tacotron 2 학습
2. **분석 헤드**: 다음을 위한 특화된 분석 모듈 연결:
   - **운율 분석**: F0, 에너지, 지속시간 예측
   - **감정 인식**: GST 임베딩을 사용한 음성 감정 분류
   - **발음 오류 검출**: Attention alignment 분석을 통한 발음 오류 탐지

## 주요 기능

- **이중 언어 지원**: 언어별 텍스트 처리를 통한 영어 및 한국어 지원
- **모듈식 설계**: TTS, 스타일 인코딩, 분석을 위한 독립 모듈
- **사전학습 인코더**: 분석 작업을 위해 고정 또는 미세조정된 Tacotron 인코더 사용
- **유연한 학습**: TTS와 분석 헤드를 개별적으로 또는 공동으로 학습 가능

## 설치

### 요구사항

- Python 3.8+
- PyTorch 2.0+
- CUDA (선택사항, GPU 가속용)

### 설정

```bash
# 저장소 클론
git clone https://github.com/yourusername/tacotron-analysis.git
cd tacotron-analysis

# 의존성 설치
pip install -r requirements.txt

# 패키지 설치
pip install -e .
```

### 추가 의존성

한국어 텍스트 처리를 위해:
```bash
pip install g2pk jamo
```

강제 정렬(선택사항):
```bash
# Montreal Forced Aligner 설치
conda install -c conda-forge montreal-forced-aligner
```

## 프로젝트 구조

```
Tacotron/
├── src/
│   ├── models/              # Tacotron2 및 GST 모델
│   │   ├── tacotron2.py
│   │   └── gst.py
│   ├── data/                # 데이터 처리
│   │   ├── text_processor.py
│   │   ├── audio_processor.py
│   │   └── dataset.py
│   ├── analysis_heads/      # 분석 모듈
│   │   ├── prosody_head.py
│   │   ├── emotion_head.py
│   │   └── mispronunciation_head.py
│   └── utils/               # 유틸리티
│       └── symbols.py
├── configs/                 # 설정 파일
│   ├── tacotron2_en.yaml
│   └── tacotron2_ko.yaml
├── train_tacotron.py       # TTS 학습 스크립트
├── train_analysis.py       # 분석 헤드 학습 스크립트
└── README.md
```

## 빠른 시작

### 1. 데이터 준비

#### 영어 (LJ Speech)
```bash
# LJ Speech 데이터셋 다운로드
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xjf LJSpeech-1.1.tar.bz2 -C data/

# 메타데이터 준비 (형식: filename|text)
python scripts/prepare_ljspeech.py
```

#### 한국어 (KSS)
```bash
# KSS 데이터셋 다운로드 https://www.kaggle.com/datasets/bryanpark/korean-single-speaker-speech-dataset
# data/kss/에 압축 해제

# 메타데이터 준비
python scripts/prepare_kss.py
```

### 2. Tacotron 2 학습 (TTS 사전학습)

```bash
# 영어
python train_tacotron.py --config configs/tacotron2_en.yaml

# 한국어
python train_tacotron.py --config configs/tacotron2_ko.yaml
```

### 3. 분석 헤드 학습

```bash
# 운율 분석
python train_analysis.py \
    --config configs/tacotron2_en.yaml \
    --task prosody \
    --tacotron_checkpoint checkpoints/tacotron2_en/tacotron2_best.pt

# 감정 인식
python train_analysis.py \
    --config configs/tacotron2_en.yaml \
    --task emotion \
    --gst_checkpoint checkpoints/tacotron2_en/tacotron2_gst_best.pt

# 발음 오류 검출
python train_analysis.py \
    --config configs/tacotron2_en.yaml \
    --task mispronunciation \
    --tacotron_checkpoint checkpoints/tacotron2_en/tacotron2_best.pt
```

## 사용법

### 추론 예제

```python
import torch
from src.models import Tacotron2
from src.analysis_heads import ProsodyAnalyzer, EmotionAnalyzer
from src.data import AudioProcessor, MultilingualTextProcessor
from src.utils import get_symbol_to_id, get_num_symbols

# 모델 로드
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Tacotron2
tacotron = Tacotron2(num_chars=get_num_symbols()).to(device)
tacotron.load_state_dict(torch.load('checkpoints/tacotron2_best.pt')['model_state_dict'])
tacotron.eval()

# 운율 분석기
prosody_analyzer = ProsodyAnalyzer(
    tacotron_encoder=tacotron.encoder,
    freeze_encoder=True
).to(device)
prosody_analyzer.load_state_dict(torch.load('checkpoints/prosody_head_best.pt')['model_state_dict'])
prosody_analyzer.eval()

# 텍스트 처리
text_processor = MultilingualTextProcessor()
symbol_to_id = get_symbol_to_id()

text = "안녕하세요, 테스트입니다."
phoneme_ids, lang_id = text_processor.text_to_sequence(text, symbol_to_id)
phoneme_ids = torch.LongTensor(phoneme_ids).unsqueeze(0).to(device)
lengths = torch.LongTensor([len(phoneme_ids[0])]).to(device)

# 운율 분석
with torch.no_grad():
    prosody_predictions = prosody_analyzer(phoneme_ids, lengths)

print("F0:", prosody_predictions['f0'])
print("에너지:", prosody_predictions['energy'])
print("지속시간:", prosody_predictions['duration'])
```

## 설정

### 모델 설정

`configs/tacotron2_en.yaml` 또는 `configs/tacotron2_ko.yaml` 편집:

```yaml
model:
  n_mel_channels: 80
  encoder_embedding_dim: 512
  decoder_rnn_dim: 1024

audio:
  sample_rate: 22050
  n_fft: 1024
  hop_length: 256
  n_mels: 80

training:
  batch_size: 32
  num_epochs: 500
  learning_rate: 1e-3
```

## 아키텍처

### Tacotron 2
- **인코더**: Character/phoneme 임베딩 → Conv 레이어 → BiLSTM
- **어텐션**: Location-sensitive attention 메커니즘
- **디코더**: Autoregressive mel-spectrogram 생성
- **Postnet**: Mel 개선을 위한 5-layer CNN

### Global Style Tokens (GST)
- **참조 인코더**: Conv 레이어 → GRU → 스타일 임베딩
- **스타일 토큰 레이어**: 학습 가능한 토큰에 대한 Multi-head attention
- **적용**: 감정/운율 스타일 전이

### 분석 헤드
1. **운율 헤드**: 인코더 상태로부터 F0, 에너지, 지속시간 예측
2. **감정 헤드**: GST 임베딩으로부터 감정 분류
3. **발음 오류 헤드**: 발음 오류를 위한 attention alignment 분석

## 데이터셋

### 지원 데이터셋

| 데이터셋 | 언어 | 시간 | 타입 | 링크 |
|---------|------|------|------|------|
| LJ Speech | 영어 | 24시간 | 단일 화자 | [링크](https://keithito.com/LJ-Speech-Dataset/) |
| VCTK | 영어 | 44시간 | 다중 화자 | [링크](https://datashare.ed.ac.uk/handle/10283/2950) |
| KSS | 한국어 | 12시간 | 단일 화자 | [링크](https://www.kaggle.com/datasets/bryanpark/korean-single-speaker-speech-dataset) |
| KsponSpeech | 한국어 | 969시간 | 대화형 | [링크](https://aihub.or.kr/) |

## 학습 파이프라인

### 1단계: TTS 사전학습 (1-5주차)
1. 데이터 준비 (G2P, 정규화)
2. Tacotron 2 기본 모델 학습
3. (선택사항) 스타일 모델링을 위한 GST 추가
4. Attention alignment 및 합성 품질 검증

### 2단계: 특징 추출 (6-7주차)
1. PyWorld/Parselmouth를 사용한 F0, 에너지 추출
2. MFA를 사용한 강제 정렬 생성
3. 감정/운율 어노테이션 준비

### 3단계: 분석 헤드 학습 (8-10주차)
1. 운율 회귀 헤드 학습
2. 감정 분류 헤드 학습
3. 발음 오류 검출 헤드 학습
4. 멀티태스크 미세조정 (선택사항)

### 4단계: 평가 (11-12주차)
1. 운율 지표: F0 RMSE/상관계수, 에너지 MAE, 지속시간 MAE
2. 감정 지표: 정확도, F1-score, 혼동 행렬
3. 발음 지표: 음소별 정밀도, 재현율, F1

## 평가 지표

### 운율 분석
- **F0**: RMSE, Pearson 상관계수
- **에너지**: MAE, RMSE
- **지속시간**: MAE, 정렬 정확도

### 감정 인식
- **분류**: 정확도, UAR (Unweighted Average Recall)
- **클래스별**: 정밀도, 재현율, F1-score

### 발음 오류 검출
- **검출**: 정밀도, 재현율, F1-score
- **정렬**: 단조성 점수, attention 엔트로피

## 참고문헌

### 논문
- [Tacotron (2017)](https://arxiv.org/abs/1703.10135) - 오리지널 Tacotron
- [Tacotron 2 (2018)](https://arxiv.org/abs/1712.05884) - 자연스러운 TTS 합성
- [GST (2018)](https://arxiv.org/abs/1803.09017) - Text-to-Speech의 스타일 토큰

### 도구
- [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) - 강제 정렬
- [phonemizer](https://github.com/bootphon/phonemizer) - 영어 G2P
- [g2pK](https://github.com/Kyubyong/g2pK) - 한국어 G2P
- [PyWorld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder) - F0 추출

## 기여

기여를 환영합니다! Pull Request를 자유롭게 제출해주세요.

## 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다.

## 인용

연구에 이 코드를 사용하는 경우 다음과 같이 인용해주세요:

```bibtex
@misc{tacotron-analysis,
  author = {Your Name},
  title = {Tacotron-based Speech Analysis System},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/yourusername/tacotron-analysis}
}
```

## 감사의 글

- Google의 Tacotron 2 아키텍처 기반
- 원논문에서 영감을 받은 GST 구현
- Kyubyong Park의 g2pK를 사용한 한국어 텍스트 처리
