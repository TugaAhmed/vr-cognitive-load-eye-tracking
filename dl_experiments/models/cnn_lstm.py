
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class CNNLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        cnn_channels=32,
        hidden_size=64,
        num_layers=1,
        kernel_size=3,
        dropout=0.2,
    ):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(
                input_size,
                cnn_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths):

        # [B, T, F] -> [B, F, T]
        x = x.transpose(1, 2)

        x = self.cnn(x)

        # [B, C, T] -> [B, T, C]
        x = x.transpose(1, 2)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (hidden, _) = self.lstm(packed)

        final_state = hidden[-1]

        logits = self.fc(self.dropout(final_state))

        return logits.squeeze(-1)
