"""
Global Style Tokens (GST) module for style/emotion embedding.
Based on: https://arxiv.org/abs/1803.09017
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ReferenceEncoder(nn.Module):
    """
    Reference encoder that extracts a fixed-length style embedding
    from reference mel-spectrogram.
    """

    def __init__(
        self,
        n_mel_channels: int = 80,
        ref_enc_filters: list = [32, 32, 64, 64, 128, 128],
        ref_enc_kernel_size: int = 3,
        ref_enc_stride: int = 2,
        ref_enc_pad: int = 1,
        ref_enc_gru_size: int = 128,
    ):
        super().__init__()

        self.n_mel_channels = n_mel_channels
        self.ref_enc_gru_size = ref_enc_gru_size

        # Convolutional layers
        K = len(ref_enc_filters)
        filters = [1] + ref_enc_filters

        convs = []
        for i in range(K):
            conv = nn.Conv2d(
                in_channels=filters[i],
                out_channels=filters[i + 1],
                kernel_size=ref_enc_kernel_size,
                stride=ref_enc_stride,
                padding=ref_enc_pad,
            )
            convs.append(conv)
            convs.append(nn.ReLU())
            convs.append(nn.BatchNorm2d(filters[i + 1]))

        self.convs = nn.Sequential(*convs)

        # GRU layer
        # Calculate output size after convolutions
        # After each conv: output = (input + 2*pad - kernel) / stride + 1
        # For our case: (H + 2*1 - 3) / 2 + 1 = (H + 2 - 3) / 2 + 1 = (H - 1) / 2 + 1
        out_channels = self._calculate_channels(n_mel_channels, K)

        self.gru = nn.GRU(
            input_size=ref_enc_filters[-1] * out_channels,
            hidden_size=ref_enc_gru_size,
            batch_first=True,
        )

    def _calculate_channels(self, input_channels: int, num_layers: int) -> int:
        """Calculate output channels after convolutions."""
        for _ in range(num_layers):
            input_channels = (input_channels + 2 - 3) // 2 + 1
        return input_channels

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, n_mel_channels, T] reference mel-spectrogram

        Returns:
            style_embed: [B, ref_enc_gru_size] style embedding
        """
        B = inputs.size(0)

        # Add channel dimension: [B, 1, n_mel_channels, T]
        out = inputs.unsqueeze(1)

        # Convolutional layers
        out = self.convs(out)  # [B, 128, H', T']

        # Reshape for GRU: [B, T', 128 * H']
        out = out.transpose(1, 2)  # [B, H', 128, T']
        B, H, C, T = out.size()
        out = out.contiguous().view(B, H, C * T)  # [B, H', 128 * T']
        out = out.transpose(1, 2)  # [B, 128 * T', H']

        # Actually we want: [B, T', 128 * H']
        out = out.transpose(1, 2)  # Back to [B, H', 128 * T']

        # Reshape properly
        B, C, T = inputs.size()
        out = self.convs(inputs.unsqueeze(1))  # [B, filters[-1], H', T']
        B, C, H, T = out.size()

        out = out.transpose(1, 2)  # [B, H', C, T']
        out = out.contiguous().view(B, H, C * T)  # [B, H', C * T']
        out = out.transpose(1, 2)  # [B, C * T', H']

        # Actually simpler approach:
        out = out.view(B, -1, T)  # [B, C * H', T']
        out = out.transpose(1, 2)  # [B, T', C * H']

        # GRU: only use last hidden state
        self.gru.flatten_parameters()
        _, out = self.gru(out)  # out: [1, B, ref_enc_gru_size]

        return out.squeeze(0)  # [B, ref_enc_gru_size]


class STL(nn.Module):
    """
    Style Token Layer (STL) with multi-head attention.
    """

    def __init__(
        self,
        token_num: int = 10,
        token_embedding_size: int = 256,
        num_heads: int = 8,
        ref_enc_gru_size: int = 128,
    ):
        super().__init__()

        self.token_num = token_num
        self.token_embedding_size = token_embedding_size
        self.num_heads = num_heads

        # Style tokens
        self.embed = nn.Parameter(
            torch.randn(token_num, token_embedding_size // num_heads)
        )

        # Multi-head attention
        d_q = ref_enc_gru_size
        d_k = token_embedding_size // num_heads

        self.attention = MultiHeadAttention(
            query_dim=d_q,
            key_dim=d_k,
            num_units=token_embedding_size,
            num_heads=num_heads,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, ref_enc_gru_size] reference embedding

        Returns:
            style_embed: [B, token_embedding_size] style embedding
        """
        B = inputs.size(0)
        query = inputs.unsqueeze(1)  # [B, 1, ref_enc_gru_size]

        # Expand style tokens for batch
        keys = torch.tanh(self.embed).unsqueeze(0).expand(B, -1, -1)  # [B, token_num, d_k]

        # Multi-head attention
        style_embed = self.attention(query, keys)  # [B, 1, token_embedding_size]

        return style_embed.squeeze(1)  # [B, token_embedding_size]


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism."""

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        num_units: int,
        num_heads: int,
    ):
        super().__init__()

        self.num_units = num_units
        self.num_heads = num_heads
        self.key_dim = key_dim

        self.W_query = nn.Linear(query_dim, num_units, bias=False)
        self.W_key = nn.Linear(key_dim, num_units, bias=False)
        self.W_value = nn.Linear(key_dim, num_units, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: [B, T_q, query_dim]
            key: [B, T_k, key_dim]

        Returns:
            out: [B, T_q, num_units]
        """
        querys = self.W_query(query)  # [B, T_q, num_units]
        keys = self.W_key(key)  # [B, T_k, num_units]
        values = self.W_value(key)  # [B, T_k, num_units]

        # Split into multiple heads
        split_size = self.num_units // self.num_heads
        querys = torch.stack(torch.split(querys, split_size, dim=2), dim=0)  # [h, B, T_q, num_units/h]
        keys = torch.stack(torch.split(keys, split_size, dim=2), dim=0)  # [h, B, T_k, num_units/h]
        values = torch.stack(torch.split(values, split_size, dim=2), dim=0)  # [h, B, T_k, num_units/h]

        # Attention
        scores = torch.matmul(querys, keys.transpose(2, 3))  # [h, B, T_q, T_k]
        scores = scores / (self.key_dim ** 0.5)
        scores = F.softmax(scores, dim=3)

        # Weighted sum
        out = torch.matmul(scores, values)  # [h, B, T_q, num_units/h]
        out = torch.cat(torch.split(out, 1, dim=0), dim=3).squeeze(0)  # [B, T_q, num_units]

        return out


class GST(nn.Module):
    """
    Complete Global Style Tokens module.
    Combines Reference Encoder and Style Token Layer.
    """

    def __init__(
        self,
        n_mel_channels: int = 80,
        ref_enc_filters: list = None,
        ref_enc_kernel_size: int = 3,
        ref_enc_stride: int = 2,
        ref_enc_pad: int = 1,
        ref_enc_gru_size: int = 128,
        token_num: int = 10,
        token_embedding_size: int = 256,
        num_heads: int = 8,
    ):
        super().__init__()

        if ref_enc_filters is None:
            ref_enc_filters = [32, 32, 64, 64, 128, 128]

        self.reference_encoder = ReferenceEncoder(
            n_mel_channels=n_mel_channels,
            ref_enc_filters=ref_enc_filters,
            ref_enc_kernel_size=ref_enc_kernel_size,
            ref_enc_stride=ref_enc_stride,
            ref_enc_pad=ref_enc_pad,
            ref_enc_gru_size=ref_enc_gru_size,
        )

        self.stl = STL(
            token_num=token_num,
            token_embedding_size=token_embedding_size,
            num_heads=num_heads,
            ref_enc_gru_size=ref_enc_gru_size,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, n_mel_channels, T] reference mel-spectrogram

        Returns:
            style_embed: [B, token_embedding_size] style embedding
        """
        ref_embed = self.reference_encoder(inputs)
        style_embed = self.stl(ref_embed)

        return style_embed


class Tacotron2WithGST(nn.Module):
    """
    Tacotron2 model with Global Style Tokens.
    """

    def __init__(
        self,
        tacotron2: nn.Module,
        gst: GST,
        encoder_embedding_dim: int = 512,
        gst_embedding_dim: int = 256,
    ):
        super().__init__()

        self.tacotron2 = tacotron2
        self.gst = gst

        # Project GST embedding to encoder dimension
        self.gst_projection = nn.Linear(gst_embedding_dim, encoder_embedding_dim)

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        mels: torch.Tensor,
        mel_lengths: torch.Tensor,
        reference_mel: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            text: [B, T_text]
            text_lengths: [B]
            mels: [B, n_mel_channels, T_mel]
            mel_lengths: [B]
            reference_mel: [B, n_mel_channels, T_ref] optional reference mel

        Returns:
            Same as Tacotron2, plus style_embed
        """
        # Extract style embedding
        if reference_mel is None:
            # Use target mel as reference during training
            reference_mel = mels

        style_embed = self.gst(reference_mel)  # [B, gst_embedding_dim]
        style_embed_proj = self.gst_projection(style_embed)  # [B, encoder_embedding_dim]

        # Get encoder outputs
        encoder_outputs = self.tacotron2.encoder(text, text_lengths)

        # Add style embedding to encoder outputs
        encoder_outputs = encoder_outputs + style_embed_proj.unsqueeze(1)

        # Decode with styled encoder outputs
        mel_outputs, gate_outputs, alignments = self.tacotron2.decoder(
            encoder_outputs, mels, text_lengths
        )

        # Postnet
        mel_outputs_postnet = self.tacotron2.postnet(mel_outputs)
        mel_outputs_postnet = mel_outputs + mel_outputs_postnet

        return mel_outputs, mel_outputs_postnet, gate_outputs, alignments, style_embed

    def inference(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        reference_mel: torch.Tensor,
    ):
        """
        Inference with style transfer.

        Args:
            text: [B, T_text]
            text_lengths: [B]
            reference_mel: [B, n_mel_channels, T_ref] reference mel for style

        Returns:
            Generation results with style
        """
        # Extract style embedding
        style_embed = self.gst(reference_mel)
        style_embed_proj = self.gst_projection(style_embed)

        # Get encoder outputs
        encoder_outputs = self.tacotron2.encoder(text, text_lengths)

        # Add style embedding
        encoder_outputs = encoder_outputs + style_embed_proj.unsqueeze(1)

        # Decode
        mel_outputs, gate_outputs, alignments = self.tacotron2._decode_inference(
            encoder_outputs, text_lengths
        )

        # Postnet
        mel_outputs_postnet = self.tacotron2.postnet(mel_outputs)
        mel_outputs_postnet = mel_outputs + mel_outputs_postnet

        return {
            "mel_outputs": mel_outputs,
            "mel_outputs_postnet": mel_outputs_postnet,
            "gate_outputs": gate_outputs,
            "alignments": alignments,
            "style_embed": style_embed,
        }
