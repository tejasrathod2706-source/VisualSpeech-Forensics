from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import Dataset

from .text import encode


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def crop_statistics(records: list[dict]) -> tuple[float, float]:
    """Frame-weighted mean/std from training examples only."""
    total = squared = count = 0.0
    for record in records:
        frames = np.load(record["crop_path"], mmap_mode="r")
        total += float(frames.sum())
        squared += float(np.square(frames, dtype=np.float64).sum())
        count += frames.size
    mean = total / count
    std = max((squared / count - mean ** 2) ** 0.5, 1e-6)
    return mean, std


class MouthDataset(Dataset):
    def __init__(self, records, mean: float, std: float):
        self.records, self.mean, self.std = records, mean, std

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        frames = np.load(record["crop_path"]).astype(np.float32)
        frames = (frames - self.mean) / self.std
        return torch.from_numpy(frames).unsqueeze(0), torch.tensor(encode(record["text"])), record


def collate(batch):
    videos, targets, records = zip(*batch)
    lengths = torch.tensor([video.shape[1] for video in videos], dtype=torch.long)
    max_length = int(lengths.max())
    padded = torch.zeros(len(batch), 1, max_length, 50, 100)
    for row, video in enumerate(videos):
        padded[row, :, :video.shape[1]] = video
    target_lengths = torch.tensor([target.numel() for target in targets], dtype=torch.long)
    return padded, torch.cat(targets), lengths, target_lengths, records
