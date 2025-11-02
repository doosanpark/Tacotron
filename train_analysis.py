"""
Training script for analysis heads (prosody, emotion, mispronunciation).
"""
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from src.models import Tacotron2, GST
from src.analysis_heads import (
    ProsodyAnalyzer,
    EmotionAnalyzer,
    MispronunciationAnalyzer,
    VariancePredictorLoss,
    EmotionClassificationLoss,
    MispronunciationDetectionLoss,
)
from src.data import AnalysisDataset, AudioProcessor, MultilingualTextProcessor, collate_fn
from src.utils import get_symbol_to_id, get_num_symbols


def train_prosody_head(config, args):
    """Train prosody analysis head."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Prosody Head on {device}")

    # Load pretrained Tacotron2
    tacotron = Tacotron2(num_chars=get_num_symbols(), **config['model'])
    checkpoint = torch.load(args.tacotron_checkpoint, map_location=device)
    tacotron.load_state_dict(checkpoint['model_state_dict'])

    # Create prosody analyzer
    model = ProsodyAnalyzer(
        tacotron_encoder=tacotron.encoder,
        encoder_dim=config['model']['encoder_embedding_dim'],
        freeze_encoder=config['analysis']['freeze_encoder'],
    ).to(device)

    # Data
    audio_processor = AudioProcessor(**config['audio'])
    text_processor = MultilingualTextProcessor()
    symbol_to_id = get_symbol_to_id()

    train_dataset = AnalysisDataset(
        data_dir=config['data']['train_dir'],
        metadata_file=config['data']['train_metadata'],
        audio_processor=audio_processor,
        text_processor=text_processor,
        symbol_to_id=symbol_to_id,
        annotation_file=config['data'].get('prosody_annotations'),
        language=config['data'].get('language'),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config['training']['num_workers'],
    )

    # Loss and optimizer
    criterion = VariancePredictorLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
    )

    writer = SummaryWriter(log_dir=os.path.join(config['training']['log_dir'], 'prosody'))

    # Training loop
    for epoch in range(1, config['training']['num_epochs'] + 1):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            phoneme_ids = batch['phoneme_ids'].to(device)
            text_lengths = batch['text_lengths'].to(device)
            f0 = batch['f0'].to(device)
            energy = batch['energy'].to(device)

            # Forward
            optimizer.zero_grad()
            predictions = model(phoneme_ids, text_lengths)

            # Prepare targets
            targets = {
                'f0': f0,
                'energy': energy,
                'duration': torch.ones_like(f0),  # Placeholder if duration not available
            }

            # Loss
            loss, metrics = criterion(predictions, targets, text_lengths)

            # Backward
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            # Log metrics
            for k, v in metrics.items():
                writer.add_scalar(f'Train/{k}', v, epoch)

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}")

        # Save checkpoint
        if epoch % config['training']['save_interval'] == 0:
            checkpoint_path = os.path.join(
                config['training']['checkpoint_dir'],
                f'prosody_head_epoch_{epoch}.pt'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)

    writer.close()


def train_emotion_head(config, args):
    """Train emotion classification head."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Emotion Head on {device}")

    # Load pretrained GST
    tacotron = Tacotron2(num_chars=get_num_symbols(), **config['model'])
    gst = GST(**config['gst'])

    checkpoint = torch.load(args.gst_checkpoint, map_location=device)
    # Assuming checkpoint contains both tacotron and gst
    gst.load_state_dict(checkpoint['gst_state_dict'])

    # Create emotion analyzer
    model = EmotionAnalyzer(
        gst_module=gst,
        style_embedding_dim=config['gst']['token_embedding_size'],
        num_emotions=config['analysis']['num_emotions'],
        freeze_gst=config['analysis']['freeze_gst'],
    ).to(device)

    # Data
    audio_processor = AudioProcessor(**config['audio'])
    text_processor = MultilingualTextProcessor()
    symbol_to_id = get_symbol_to_id()

    train_dataset = AnalysisDataset(
        data_dir=config['data']['train_dir'],
        metadata_file=config['data']['train_metadata'],
        audio_processor=audio_processor,
        text_processor=text_processor,
        symbol_to_id=symbol_to_id,
        annotation_file=config['data']['emotion_annotations'],
        language=config['data'].get('language'),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config['training']['num_workers'],
    )

    # Loss and optimizer
    criterion = EmotionClassificationLoss(num_emotions=config['analysis']['num_emotions'])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
    )

    writer = SummaryWriter(log_dir=os.path.join(config['training']['log_dir'], 'emotion'))

    # Training loop
    for epoch in range(1, config['training']['num_epochs'] + 1):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            mel = batch['mel'].to(device)
            emotion_labels = batch['emotion_label'].squeeze(1).to(device)

            # Forward
            optimizer.zero_grad()
            outputs = model(mel)
            logits = outputs['emotion_logits']

            # Loss
            loss, metrics = criterion(logits, emotion_labels)

            # Backward
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{metrics['emotion_accuracy']:.3f}"
            })

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}")

        # Save checkpoint
        if epoch % config['training']['save_interval'] == 0:
            checkpoint_path = os.path.join(
                config['training']['checkpoint_dir'],
                f'emotion_head_epoch_{epoch}.pt'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)

    writer.close()


def main(args):
    """Main training function."""
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create checkpoint directory
    os.makedirs(config['training']['checkpoint_dir'], exist_ok=True)

    # Train specified head
    if args.task == 'prosody':
        train_prosody_head(config, args)
    elif args.task == 'emotion':
        train_emotion_head(config, args)
    elif args.task == 'mispronunciation':
        print("Mispronunciation detection training not yet implemented")
    else:
        print(f"Unknown task: {args.task}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train analysis heads')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--task', type=str, required=True,
                        choices=['prosody', 'emotion', 'mispronunciation'],
                        help='Which analysis task to train')
    parser.add_argument('--tacotron_checkpoint', type=str, default=None,
                        help='Path to pretrained Tacotron2 checkpoint')
    parser.add_argument('--gst_checkpoint', type=str, default=None,
                        help='Path to pretrained GST checkpoint')
    args = parser.parse_args()

    main(args)
