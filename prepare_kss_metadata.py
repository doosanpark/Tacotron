"""
Script to prepare KSS dataset metadata files from transcript.
"""
import os
import random

def prepare_kss_metadata():
    # Read transcript file
    transcript_path = 'data/archive/transcript.v.1.4.txt'

    with open(transcript_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Process lines to extract audio_path|text format
    processed_lines = []
    for line in lines:
        parts = line.strip().split('|')
        if len(parts) >= 2:
            audio_path = parts[0]  # e.g., "1/1_0000.wav"
            text = parts[1]  # Korean text
            processed_lines.append(f"{audio_path}|{text}\n")

    print(f"Total samples: {len(processed_lines)}")

    # Shuffle and split 90% train, 10% val
    random.seed(42)
    random.shuffle(processed_lines)

    split_idx = int(len(processed_lines) * 0.9)
    train_lines = processed_lines[:split_idx]
    val_lines = processed_lines[split_idx:]

    print(f"Train samples: {len(train_lines)}")
    print(f"Val samples: {len(val_lines)}")

    # Create output directory if needed
    os.makedirs('data/kss', exist_ok=True)

    # Write train.txt
    with open('data/kss/train.txt', 'w', encoding='utf-8') as f:
        f.writelines(train_lines)

    # Write val.txt
    with open('data/kss/val.txt', 'w', encoding='utf-8') as f:
        f.writelines(val_lines)

    print("✓ Created data/kss/train.txt")
    print("✓ Created data/kss/val.txt")

if __name__ == '__main__':
    prepare_kss_metadata()
