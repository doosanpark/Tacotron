"""
Training script for Tacotron2 TTS model.
"""
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from src.models import Tacotron2
from src.data import TacotronDataset, AudioProcessor, MultilingualTextProcessor, collate_fn
from src.utils import get_symbol_to_id, get_num_symbols


class Tacotron2Loss(nn.Module):
    """Tacotron2 loss function."""

    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, model_output, targets):
        mel_target, gate_target = targets
        mel_out, mel_out_postnet, gate_out, _ = model_output

        # Mel loss
        mel_loss = self.mse_loss(mel_out, mel_target)
        mel_postnet_loss = self.mse_loss(mel_out_postnet, mel_target)

        # Gate loss
        gate_loss = self.bce_loss(gate_out, gate_target)

        total_loss = mel_loss + mel_postnet_loss + gate_loss

        return total_loss, {
            'mel_loss': mel_loss.item(),
            'mel_postnet_loss': mel_postnet_loss.item(),
            'gate_loss': gate_loss.item(),
            'total_loss': total_loss.item(),
        }


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    metrics = {'mel_loss': 0, 'mel_postnet_loss': 0, 'gate_loss': 0}

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        # Move to device
        phoneme_ids = batch['phoneme_ids'].to(device)
        mel = batch['mel'].to(device)
        text_lengths = batch['text_lengths'].to(device)
        mel_lengths = batch['mel_lengths'].to(device)

        # Forward
        optimizer.zero_grad()
        outputs = model(phoneme_ids, text_lengths, mel, mel_lengths)

        # Create gate target
        gate_target = torch.zeros_like(outputs[2])
        for i, length in enumerate(mel_lengths):
            gate_target[i, length - 1:] = 1.0

        # Loss
        loss, loss_dict = criterion(outputs, (mel, gate_target))

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Update metrics
        total_loss += loss.item()
        for k, v in loss_dict.items():
            if k != 'total_loss':
                metrics[k] += v

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'mel': f"{loss_dict['mel_loss']:.4f}",
        })

    # Average metrics
    num_batches = len(dataloader)
    total_loss /= num_batches
    for k in metrics:
        metrics[k] /= num_batches

    return total_loss, metrics


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    metrics = {'mel_loss': 0, 'mel_postnet_loss': 0, 'gate_loss': 0}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            # Move to device
            phoneme_ids = batch['phoneme_ids'].to(device)
            mel = batch['mel'].to(device)
            text_lengths = batch['text_lengths'].to(device)
            mel_lengths = batch['mel_lengths'].to(device)

            # Forward
            outputs = model(phoneme_ids, text_lengths, mel, mel_lengths)

            # Create gate target
            gate_target = torch.zeros_like(outputs[2])
            for i, length in enumerate(mel_lengths):
                gate_target[i, length - 1:] = 1.0

            # Loss
            loss, loss_dict = criterion(outputs, (mel, gate_target))

            total_loss += loss.item()
            for k, v in loss_dict.items():
                if k != 'total_loss':
                    metrics[k] += v

    # Average metrics
    num_batches = len(dataloader)
    total_loss /= num_batches
    for k in metrics:
        metrics[k] /= num_batches

    return total_loss, metrics


def main(args):
    """Main training function."""
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create processors
    audio_processor = AudioProcessor(**config['audio'])
    text_processor = MultilingualTextProcessor()
    symbol_to_id = get_symbol_to_id()

    # Create datasets
    train_dataset = TacotronDataset(
        data_dir=config['data']['train_dir'],
        metadata_file=config['data']['train_metadata'],
        audio_processor=audio_processor,
        text_processor=text_processor,
        symbol_to_id=symbol_to_id,
        language=config['data'].get('language'),
        feature_dir=config['data'].get('train_feature_dir'),
    )

    val_dataset = TacotronDataset(
        data_dir=config['data']['val_dir'],
        metadata_file=config['data']['val_metadata'],
        audio_processor=audio_processor,
        text_processor=text_processor,
        symbol_to_id=symbol_to_id,
        language=config['data'].get('language'),
        feature_dir=config['data'].get('val_feature_dir'),
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
    )

    # Create model
    model = Tacotron2(
        num_chars=get_num_symbols(),
        **config['model']
    ).to(device)

    print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")

    # Criterion and optimizer
    criterion = Tacotron2Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
    )

    # TensorBoard
    writer = SummaryWriter(log_dir=config['training']['log_dir'])

    # Training loop
    best_loss = float('inf')
    start_epoch = 1

    # Load checkpoint if resuming
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, config['training']['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['training']['num_epochs']}")

        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device)

        # Log metrics
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        for k, v in train_metrics.items():
            writer.add_scalar(f'Train/{k}', v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f'Val/{k}', v, epoch)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_loss': best_loss,
        }

        checkpoint_path = os.path.join(
            config['training']['checkpoint_dir'],
            f'tacotron2_epoch_{epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            best_path = os.path.join(
                config['training']['checkpoint_dir'],
                'tacotron2_best.pt'
            )
            torch.save(checkpoint, best_path)
            print(f"Saved best model with loss {best_loss:.4f}")

    writer.close()
    print("Training complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Tacotron2 TTS model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    main(args)
