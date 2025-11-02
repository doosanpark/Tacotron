"""
Tacotron 2 model implementation for TTS.
Based on: https://arxiv.org/abs/1712.05884
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LinearNorm(nn.Module):
    """Linear layer with Xavier initialization."""

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True, w_init_gain: str = 'linear'):
        super().__init__()
        self.linear_layer = nn.Linear(in_dim, out_dim, bias=bias)

        torch.nn.init.xavier_uniform_(
            self.linear_layer.weight,
            gain=torch.nn.init.calculate_gain(w_init_gain)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)


class ConvNorm(nn.Module):
    """1D Convolution with normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        bias: bool = True,
        w_init_gain: str = 'linear',
    ):
        super().__init__()

        if padding is None:
            assert kernel_size % 2 == 1
            padding = int(dilation * (kernel_size - 1) / 2)

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

        torch.nn.init.xavier_uniform_(
            self.conv.weight,
            gain=torch.nn.init.calculate_gain(w_init_gain)
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return self.conv(signal)


class Encoder(nn.Module):
    """Tacotron2 Encoder: Embedding + Convolutions + BiLSTM."""

    def __init__(
        self,
        num_chars: int,
        embedding_dim: int = 512,
        num_convs: int = 3,
        conv_kernel_size: int = 5,
        conv_channels: int = 512,
        lstm_hidden_dim: int = 256,
    ):
        super().__init__()

        self.embedding = nn.Embedding(num_chars, embedding_dim)
        std = torch.sqrt(torch.tensor(2.0 / (num_chars + embedding_dim)))
        val = torch.sqrt(torch.tensor(3.0)) * std
        self.embedding.weight.data.uniform_(-val, val)

        # Convolution layers
        convolutions = []
        for i in range(num_convs):
            conv_layer = nn.Sequential(
                ConvNorm(
                    embedding_dim if i == 0 else conv_channels,
                    conv_channels,
                    kernel_size=conv_kernel_size,
                    stride=1,
                    padding=int((conv_kernel_size - 1) / 2),
                    dilation=1,
                    w_init_gain='relu',
                ),
                nn.BatchNorm1d(conv_channels),
            )
            convolutions.append(conv_layer)
        self.convolutions = nn.ModuleList(convolutions)

        # BiLSTM
        self.lstm = nn.LSTM(
            conv_channels,
            lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, T] phoneme IDs
            input_lengths: [B] sequence lengths

        Returns:
            outputs: [B, T, 512] encoder outputs
        """
        # Embedding: [B, T, embed_dim]
        x = self.embedding(x).transpose(1, 2)  # [B, embed_dim, T]

        # Convolutions
        for conv in self.convolutions:
            x = F.dropout(F.relu(conv(x)), 0.5, self.training)

        x = x.transpose(1, 2)  # [B, T, conv_channels]

        # Pack padded sequence
        x = nn.utils.rnn.pack_padded_sequence(
            x, input_lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        self.lstm.flatten_parameters()
        outputs, _ = self.lstm(x)

        # Unpack
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)

        return outputs


class LocationLayer(nn.Module):
    """Location-sensitive attention location layer."""

    def __init__(
        self,
        attention_n_filters: int = 32,
        attention_kernel_size: int = 31,
        attention_dim: int = 128,
    ):
        super().__init__()
        padding = int((attention_kernel_size - 1) / 2)
        self.location_conv = ConvNorm(
            2,
            attention_n_filters,
            kernel_size=attention_kernel_size,
            padding=padding,
            bias=False,
            stride=1,
            dilation=1,
        )
        self.location_dense = LinearNorm(
            attention_n_filters,
            attention_dim,
            bias=False,
            w_init_gain='tanh',
        )

    def forward(self, attention_weights_cat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            attention_weights_cat: [B, 2, T_enc]

        Returns:
            processed_attention: [B, T_enc, attention_dim]
        """
        processed_attention = self.location_conv(attention_weights_cat)
        processed_attention = processed_attention.transpose(1, 2)
        processed_attention = self.location_dense(processed_attention)
        return processed_attention


class Attention(nn.Module):
    """Location-sensitive attention mechanism."""

    def __init__(
        self,
        attention_rnn_dim: int = 1024,
        embedding_dim: int = 512,
        attention_dim: int = 128,
        attention_location_n_filters: int = 32,
        attention_location_kernel_size: int = 31,
    ):
        super().__init__()
        self.query_layer = LinearNorm(
            attention_rnn_dim, attention_dim, bias=False, w_init_gain='tanh'
        )
        self.memory_layer = LinearNorm(
            embedding_dim, attention_dim, bias=False, w_init_gain='tanh'
        )
        self.v = LinearNorm(attention_dim, 1, bias=False)
        self.location_layer = LocationLayer(
            attention_location_n_filters,
            attention_location_kernel_size,
            attention_dim,
        )
        self.score_mask_value = -float("inf")

    def get_alignment_energies(
        self,
        query: torch.Tensor,
        processed_memory: torch.Tensor,
        attention_weights_cat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: [B, attention_rnn_dim]
            processed_memory: [B, T_enc, attention_dim]
            attention_weights_cat: [B, 2, T_enc]

        Returns:
            alignment: [B, T_enc]
        """
        processed_query = self.query_layer(query.unsqueeze(1))  # [B, 1, attention_dim]
        processed_attention_weights = self.location_layer(attention_weights_cat)

        energies = self.v(
            torch.tanh(processed_query + processed_attention_weights + processed_memory)
        )

        energies = energies.squeeze(-1)  # [B, T_enc]
        return energies

    def forward(
        self,
        attention_hidden_state: torch.Tensor,
        memory: torch.Tensor,
        processed_memory: torch.Tensor,
        attention_weights_cat: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            attention_hidden_state: [B, attention_rnn_dim]
            memory: [B, T_enc, embedding_dim]
            processed_memory: [B, T_enc, attention_dim]
            attention_weights_cat: [B, 2, T_enc]
            mask: [B, T_enc]

        Returns:
            attention_context: [B, embedding_dim]
            attention_weights: [B, T_enc]
        """
        alignment = self.get_alignment_energies(
            attention_hidden_state, processed_memory, attention_weights_cat
        )

        if mask is not None:
            alignment.data.masked_fill_(mask, self.score_mask_value)

        attention_weights = F.softmax(alignment, dim=1)
        attention_context = torch.bmm(attention_weights.unsqueeze(1), memory)
        attention_context = attention_context.squeeze(1)

        return attention_context, attention_weights


class Decoder(nn.Module):
    """Tacotron2 Decoder with attention."""

    def __init__(
        self,
        n_mel_channels: int = 80,
        n_frames_per_step: int = 1,
        encoder_embedding_dim: int = 512,
        attention_dim: int = 128,
        attention_rnn_dim: int = 1024,
        decoder_rnn_dim: int = 1024,
        prenet_dim: int = 256,
        max_decoder_steps: int = 1000,
        gate_threshold: float = 0.5,
        p_attention_dropout: float = 0.1,
        p_decoder_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_mel_channels = n_mel_channels
        self.n_frames_per_step = n_frames_per_step
        self.encoder_embedding_dim = encoder_embedding_dim
        self.attention_rnn_dim = attention_rnn_dim
        self.decoder_rnn_dim = decoder_rnn_dim
        self.prenet_dim = prenet_dim
        self.max_decoder_steps = max_decoder_steps
        self.gate_threshold = gate_threshold
        self.p_attention_dropout = p_attention_dropout
        self.p_decoder_dropout = p_decoder_dropout

        # Prenet
        self.prenet = nn.Sequential(
            LinearNorm(n_mel_channels * n_frames_per_step, prenet_dim, bias=False),
            nn.ReLU(),
            nn.Dropout(0.5),
            LinearNorm(prenet_dim, prenet_dim, bias=False),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

        # Attention RNN
        self.attention_rnn = nn.LSTMCell(
            prenet_dim + encoder_embedding_dim,
            attention_rnn_dim,
        )

        # Attention
        self.attention_layer = Attention(
            attention_rnn_dim,
            encoder_embedding_dim,
            attention_dim,
        )

        # Decoder RNN
        self.decoder_rnn = nn.LSTMCell(
            attention_rnn_dim + encoder_embedding_dim,
            decoder_rnn_dim,
        )

        # Linear projection
        self.linear_projection = LinearNorm(
            decoder_rnn_dim + encoder_embedding_dim,
            n_mel_channels * n_frames_per_step,
        )

        # Gate (stop token)
        self.gate_layer = LinearNorm(
            decoder_rnn_dim + encoder_embedding_dim,
            1,
            bias=True,
            w_init_gain='sigmoid',
        )

    def get_go_frame(self, memory: torch.Tensor) -> torch.Tensor:
        """Get initial decoder input (GO frame)."""
        B = memory.size(0)
        return memory.new_zeros(B, self.n_mel_channels * self.n_frames_per_step)

    def initialize_decoder_states(
        self,
        memory: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple:
        """Initialize decoder states."""
        B = memory.size(0)
        MAX_TIME = memory.size(1)

        self.attention_hidden = memory.new_zeros(B, self.attention_rnn_dim)
        self.attention_cell = memory.new_zeros(B, self.attention_rnn_dim)

        self.decoder_hidden = memory.new_zeros(B, self.decoder_rnn_dim)
        self.decoder_cell = memory.new_zeros(B, self.decoder_rnn_dim)

        self.attention_weights = memory.new_zeros(B, MAX_TIME)
        self.attention_weights_cum = memory.new_zeros(B, MAX_TIME)
        self.attention_context = memory.new_zeros(B, self.encoder_embedding_dim)

        self.memory = memory
        self.processed_memory = self.attention_layer.memory_layer(memory)
        self.mask = mask

    def parse_decoder_inputs(self, decoder_inputs: torch.Tensor) -> torch.Tensor:
        """Parse decoder inputs for teacher forcing."""
        # [B, n_mel_channels, T_out] -> [B, T_out, n_mel_channels]
        decoder_inputs = decoder_inputs.transpose(1, 2)
        decoder_inputs = decoder_inputs.view(
            decoder_inputs.size(0),
            int(decoder_inputs.size(1) / self.n_frames_per_step),
            -1,
        )
        # [B, T_out/r, n_mel_channels * r]
        decoder_inputs = decoder_inputs.transpose(0, 1)
        return decoder_inputs

    def decode(self, decoder_input: torch.Tensor) -> Tuple:
        """Decode one step."""
        # Prenet
        cell_input = self.prenet(decoder_input)

        # Attention RNN
        cell_input = torch.cat((cell_input, self.attention_context), -1)
        self.attention_hidden, self.attention_cell = self.attention_rnn(
            cell_input, (self.attention_hidden, self.attention_cell)
        )
        self.attention_hidden = F.dropout(
            self.attention_hidden, self.p_attention_dropout, self.training
        )

        # Attention
        attention_weights_cat = torch.stack(
            [self.attention_weights, self.attention_weights_cum], dim=1
        )
        self.attention_context, self.attention_weights = self.attention_layer(
            self.attention_hidden,
            self.memory,
            self.processed_memory,
            attention_weights_cat,
            self.mask,
        )

        self.attention_weights_cum += self.attention_weights

        # Decoder RNN
        decoder_input = torch.cat((self.attention_hidden, self.attention_context), -1)
        self.decoder_hidden, self.decoder_cell = self.decoder_rnn(
            decoder_input, (self.decoder_hidden, self.decoder_cell)
        )
        self.decoder_hidden = F.dropout(
            self.decoder_hidden, self.p_decoder_dropout, self.training
        )

        # Output projection
        decoder_hidden_attention_context = torch.cat(
            (self.decoder_hidden, self.attention_context), dim=1
        )
        decoder_output = self.linear_projection(decoder_hidden_attention_context)

        gate_prediction = self.gate_layer(decoder_hidden_attention_context)

        return decoder_output, gate_prediction, self.attention_weights

    def forward(
        self,
        memory: torch.Tensor,
        decoder_inputs: torch.Tensor,
        memory_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Teacher forcing decoding.

        Args:
            memory: [B, T_enc, encoder_embedding_dim]
            decoder_inputs: [B, n_mel_channels, T_out]
            memory_lengths: [B]

        Returns:
            mel_outputs: [B, n_mel_channels, T_out]
            gate_outputs: [B, T_out]
            alignments: [B, T_out, T_enc]
        """
        decoder_input = self.get_go_frame(memory).unsqueeze(0)
        decoder_inputs = self.parse_decoder_inputs(decoder_inputs)
        decoder_inputs = torch.cat((decoder_input, decoder_inputs), dim=0)
        decoder_inputs = decoder_inputs[:-1, :, :]

        # Mask
        mask = ~self._get_mask_from_lengths(memory_lengths, memory.size(1))

        self.initialize_decoder_states(memory, mask=mask)

        mel_outputs, gate_outputs, alignments = [], [], []
        while len(mel_outputs) < decoder_inputs.size(0):
            decoder_input = decoder_inputs[len(mel_outputs)]
            mel_output, gate_output, attention_weights = self.decode(decoder_input)
            mel_outputs += [mel_output.squeeze(1)]
            gate_outputs += [gate_output.squeeze(1)]
            alignments += [attention_weights]

        mel_outputs = torch.stack(mel_outputs).transpose(0, 1)
        gate_outputs = torch.stack(gate_outputs).transpose(0, 1)
        alignments = torch.stack(alignments).transpose(0, 1)

        # [B, T_out, n_mel_channels] -> [B, n_mel_channels, T_out]
        mel_outputs = mel_outputs.transpose(1, 2)

        return mel_outputs, gate_outputs, alignments

    @staticmethod
    def _get_mask_from_lengths(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        """Create mask from lengths."""
        ids = torch.arange(0, max_len, device=lengths.device, dtype=lengths.dtype)
        mask = ids < lengths.unsqueeze(1)
        return mask


class Postnet(nn.Module):
    """Tacotron2 Postnet: 5-layer CNN."""

    def __init__(
        self,
        n_mel_channels: int = 80,
        postnet_embedding_dim: int = 512,
        postnet_kernel_size: int = 5,
        postnet_n_convolutions: int = 5,
    ):
        super().__init__()
        self.convolutions = nn.ModuleList()

        self.convolutions.append(
            nn.Sequential(
                ConvNorm(
                    n_mel_channels,
                    postnet_embedding_dim,
                    kernel_size=postnet_kernel_size,
                    stride=1,
                    padding=int((postnet_kernel_size - 1) / 2),
                    dilation=1,
                    w_init_gain='tanh',
                ),
                nn.BatchNorm1d(postnet_embedding_dim),
            )
        )

        for i in range(1, postnet_n_convolutions - 1):
            self.convolutions.append(
                nn.Sequential(
                    ConvNorm(
                        postnet_embedding_dim,
                        postnet_embedding_dim,
                        kernel_size=postnet_kernel_size,
                        stride=1,
                        padding=int((postnet_kernel_size - 1) / 2),
                        dilation=1,
                        w_init_gain='tanh',
                    ),
                    nn.BatchNorm1d(postnet_embedding_dim),
                )
            )

        self.convolutions.append(
            nn.Sequential(
                ConvNorm(
                    postnet_embedding_dim,
                    n_mel_channels,
                    kernel_size=postnet_kernel_size,
                    stride=1,
                    padding=int((postnet_kernel_size - 1) / 2),
                    dilation=1,
                    w_init_gain='linear',
                ),
                nn.BatchNorm1d(n_mel_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, n_mel_channels, T]

        Returns:
            x: [B, n_mel_channels, T]
        """
        for i in range(len(self.convolutions) - 1):
            x = F.dropout(torch.tanh(self.convolutions[i](x)), 0.5, self.training)
        x = F.dropout(self.convolutions[-1](x), 0.5, self.training)
        return x


class Tacotron2(nn.Module):
    """Complete Tacotron2 model."""

    def __init__(
        self,
        num_chars: int,
        n_mel_channels: int = 80,
        encoder_embedding_dim: int = 512,
        decoder_rnn_dim: int = 1024,
    ):
        super().__init__()

        self.encoder = Encoder(
            num_chars=num_chars,
            embedding_dim=encoder_embedding_dim,
        )

        self.decoder = Decoder(
            n_mel_channels=n_mel_channels,
            encoder_embedding_dim=encoder_embedding_dim,
            decoder_rnn_dim=decoder_rnn_dim,
        )

        self.postnet = Postnet(n_mel_channels=n_mel_channels)

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        mels: torch.Tensor,
        mel_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            text: [B, T_text]
            text_lengths: [B]
            mels: [B, n_mel_channels, T_mel]
            mel_lengths: [B]

        Returns:
            mel_outputs: [B, n_mel_channels, T_mel]
            mel_outputs_postnet: [B, n_mel_channels, T_mel]
            gate_outputs: [B, T_mel]
            alignments: [B, T_mel, T_text]
        """
        # Encoder
        encoder_outputs = self.encoder(text, text_lengths)

        # Decoder
        mel_outputs, gate_outputs, alignments = self.decoder(
            encoder_outputs, mels, text_lengths
        )

        # Postnet
        mel_outputs_postnet = self.postnet(mel_outputs)
        mel_outputs_postnet = mel_outputs + mel_outputs_postnet

        return mel_outputs, mel_outputs_postnet, gate_outputs, alignments

    def inference(self, text: torch.Tensor, text_lengths: torch.Tensor) -> dict:
        """Inference (generation) mode."""
        encoder_outputs = self.encoder(text, text_lengths)

        # Greedy decoding
        mel_outputs, gate_outputs, alignments = self._decode_inference(
            encoder_outputs, text_lengths
        )

        mel_outputs_postnet = self.postnet(mel_outputs)
        mel_outputs_postnet = mel_outputs + mel_outputs_postnet

        return {
            "mel_outputs": mel_outputs,
            "mel_outputs_postnet": mel_outputs_postnet,
            "gate_outputs": gate_outputs,
            "alignments": alignments,
        }

    def _decode_inference(
        self,
        memory: torch.Tensor,
        memory_lengths: torch.Tensor,
    ) -> Tuple:
        """Greedy decoding for inference."""
        decoder_input = self.decoder.get_go_frame(memory)

        mask = ~self.decoder._get_mask_from_lengths(memory_lengths, memory.size(1))
        self.decoder.initialize_decoder_states(memory, mask=mask)

        mel_outputs, gate_outputs, alignments = [], [], []
        while True:
            mel_output, gate_output, attention_weights = self.decoder.decode(
                decoder_input
            )
            mel_outputs += [mel_output.squeeze(1)]
            gate_outputs += [gate_output]
            alignments += [attention_weights]

            if torch.sigmoid(gate_output) > self.decoder.gate_threshold:
                break
            if len(mel_outputs) == self.decoder.max_decoder_steps:
                print("Warning: reached max decoder steps")
                break

            decoder_input = mel_output

        mel_outputs = torch.stack(mel_outputs).transpose(0, 1).transpose(1, 2)
        gate_outputs = torch.stack(gate_outputs).transpose(0, 1)
        alignments = torch.stack(alignments).transpose(0, 1)

        return mel_outputs, gate_outputs, alignments
