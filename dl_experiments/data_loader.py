import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.utils.data import Dataset , DataLoader
from torch.nn.utils.rnn import pad_sequence

from pathlib import Path
import sys
project_path = str(Path().resolve().parents[0])
sys.path.append(project_path)

from configs.configs import BATCH_SIZE, RANDOM_SEED


class GazeSequenceDataset(Dataset):
    def __init__(self, data):
        self.X = data["X"]
        self.y = data["y"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )
    
def collate_gaze_batch(batch):

    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(x) for x in sequences],
        dtype=torch.long,
    )

    padded = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0.0,
    )

    labels = torch.stack(labels)

    return padded, lengths, labels


def make_loader(data, shuffle=False, device="cpu", seed=RANDOM_SEED):

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        GazeSequenceDataset(data),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate_gaze_batch,
        num_workers=0,
        generator=generator,
        pin_memory=(device.type == "cuda"),
    )