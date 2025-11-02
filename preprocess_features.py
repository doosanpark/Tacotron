"""
Preprocess audio files to extract and save mel-spectrograms.
This speeds up training by computing features offline.
"""
import os
import argparse
import numpy as np
import yaml
from tqdm import tqdm
from pathlib import Path

from src.data import AudioProcessor


def preprocess_dataset(metadata_file, data_dir, audio_processor, output_dir):
    """
    Preprocess a dataset by extracting mel-spectrograms.

    Args:
        metadata_file: Path to metadata file
        data_dir: Directory containing audio files
        audio_processor: AudioProcessor instance
        output_dir: Directory to save extracted features
    """
    os.makedirs(output_dir, exist_ok=True)

    # Read metadata
    with open(metadata_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    print(f"Processing {len(lines)} audio files...")

    for line in tqdm(lines):
        parts = line.strip().split('|')
        audio_file = parts[0]

        # Get audio path
        audio_path = os.path.join(data_dir, audio_file)
        if not os.path.exists(audio_path):
            print(f"Warning: {audio_path} not found, skipping...")
            continue

        # Extract mel-spectrogram
        try:
            audio = audio_processor.load_audio(audio_path)
            mel = audio_processor.compute_mel_spectrogram(audio)

            # Save as numpy file
            output_file = os.path.join(output_dir, audio_file.replace('.wav', '.npy'))
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            np.save(output_file, mel)

        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            continue

    print(f"Preprocessing complete! Features saved to {output_dir}")


def main(args):
    """Main preprocessing function."""
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create audio processor
    audio_processor = AudioProcessor(**config['audio'])

    # Create output directories
    train_output_dir = os.path.join(args.output_dir, 'train')
    val_output_dir = os.path.join(args.output_dir, 'val')

    # Preprocess training data
    print("\n=== Processing training data ===")
    preprocess_dataset(
        metadata_file=config['data']['train_metadata'],
        data_dir=config['data']['train_dir'],
        audio_processor=audio_processor,
        output_dir=train_output_dir
    )

    # Preprocess validation data
    print("\n=== Processing validation data ===")
    preprocess_dataset(
        metadata_file=config['data']['val_metadata'],
        data_dir=config['data']['val_dir'],
        audio_processor=audio_processor,
        output_dir=val_output_dir
    )

    print("\n=== All preprocessing complete! ===")
    print(f"Training features: {train_output_dir}")
    print(f"Validation features: {val_output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess audio features')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='./data/preprocessed',
                        help='Output directory for preprocessed features')
    args = parser.parse_args()

    main(args)
