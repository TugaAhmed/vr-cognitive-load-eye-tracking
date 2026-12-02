
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=2000):

        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)

        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0),
        )

    def forward(self, x):

        if x.size(1) > self.pe.size(1):
            raise ValueError(
                f"Sequence length {x.size(1)} exceeds "
                f"max_len {self.pe.size(1)}"
            )

        return x + self.pe[:, :x.size(1)]


class TransformerClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.2,
        max_len=20000,
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_size,
            d_model,
        )

        self.positional_encoding = PositionalEncoding(
            d_model,
            max_len,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x, lengths):

        x = self.input_projection(x)

        x = self.positional_encoding(x)

        # True indicates padded positions
        padding_mask = (
            torch.arange(x.size(1), device=x.device)[None, :]
            >= lengths.to(x.device)[:, None]
        )

        x = self.transformer(
            x,
            src_key_padding_mask=padding_mask,
        )

        # Mask padded outputs before pooling
        x = x.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0,
        )

        pooled = (
            x.sum(dim=1)
            / lengths.to(x.device).unsqueeze(1)
        )

        logits = self.fc(self.dropout(pooled))

        return logits.squeeze(-1)
