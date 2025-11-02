from setuptools import setup, find_packages

setup(
    name="tacotron-analysis",
    version="0.1.0",
    description="Tacotron-based Speech Analysis System for Prosody, Emotion, and Pronunciation Error Detection",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "phonemizer>=3.2.0",
        "g2pk>=0.1.0",
        "librosa>=0.10.0",
        "pyworld>=0.3.0",
        "praat-parselmouth>=0.4.3",
        "tensorboard>=2.12.0",
        "omegaconf>=2.3.0",
        "hydra-core>=1.3.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "scikit-learn>=1.2.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "black>=23.3.0",
            "flake8>=6.0.0",
        ],
    },
)
