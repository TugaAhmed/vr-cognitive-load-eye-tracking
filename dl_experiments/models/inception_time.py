
import torch
import torch.nn as nn


class InceptionModule(nn.Module):

    def __init__(
        self,
        in_channels,
        num_filters=32,
        kernel_sizes=(9, 19, 39),
        bottleneck_channels=16,
    ):
        super().__init__()

        self.bottleneck = nn.Conv1d(
            in_channels,
            bottleneck_channels,
            kernel_size=1,
            bias=False,
        )

        self.branches = nn.ModuleList([
            nn.Conv1d(
                bottleneck_channels,
                num_filters,
                kernel_size=k,
                padding=k // 2,
                bias=False,
            )
            for k in kernel_sizes
        ])

        self.maxpool_branch = nn.Sequential(
            nn.MaxPool1d(
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.Conv1d(
                in_channels,
                num_filters,
                kernel_size=1,
                bias=False,
            ),
        )

        self.bn = nn.BatchNorm1d(num_filters * 4)
        self.relu = nn.ReLU()

    def forward(self, x):

        bottleneck = self.bottleneck(x)

        outputs = [
            branch(bottleneck)
            for branch in self.branches
        ]

        outputs.append(self.maxpool_branch(x))

        x = torch.cat(outputs, dim=1)

        return self.relu(self.bn(x))


class InceptionTimeClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        num_filters=32,
        depth=3,
        kernel_sizes=(9, 19, 39),
        bottleneck_channels=16,
        dropout=0.2,
    ):
        super().__init__()

        modules = []

        in_channels = input_size

        for _ in range(depth):

            modules.append(
                InceptionModule(
                    in_channels=in_channels,
                    num_filters=num_filters,
                    kernel_sizes=kernel_sizes,
                    bottleneck_channels=bottleneck_channels,
                )
            )

            in_channels = num_filters * 4

        self.inception = nn.Sequential(*modules)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_channels, 1)

    def forward(self, x, lengths):

        # [B, T, F] -> [B, F, T]
        x = x.transpose(1, 2)

        x = self.inception(x)

        # [B, C, T] -> [B, T, C]
        x = x.transpose(1, 2)

        # Exclude padded time steps
        batch_size, max_len, _ = x.shape

        mask = (
            torch.arange(max_len, device=x.device)[None, :]
            < lengths.to(x.device)[:, None]
        )

        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        pooled = x.sum(dim=1) / lengths.to(x.device).unsqueeze(1)

        logits = self.fc(self.dropout(pooled))

        return logits.squeeze(-1)
