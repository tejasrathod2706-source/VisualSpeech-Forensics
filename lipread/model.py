import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .text import VOCAB


class LipReader(nn.Module):
    def __init__(self, hidden_size: int = 256):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv3d(1, 32, (3, 5, 5), padding=(1, 2, 2)), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, (3, 5, 5), padding=(1, 2, 2)), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.AdaptiveAvgPool3d((None, 4, 8)),
        )
        self.rnn = nn.LSTM(64 * 4 * 8, hidden_size, num_layers=2,
                           batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(hidden_size * 2, len(VOCAB) + 1)

    def forward(self, video, lengths=None):
        # video: (batch, 1, frames, 50, 100)
        features = self.front(video).permute(0, 2, 1, 3, 4).flatten(2)
        if lengths is not None:
            packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            packed, _ = self.rnn(packed)
            features, _ = pad_packed_sequence(packed, batch_first=True,
                                               total_length=video.shape[2])
        else:
            features, _ = self.rnn(features)
        return self.out(features).log_softmax(-1)
