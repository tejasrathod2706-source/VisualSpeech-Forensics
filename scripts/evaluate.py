import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lipread.dataset import MouthDataset, collate, read_manifest
from lipread.metrics import error_rate
from lipread.model import LipReader
from lipread.text import greedy_decode


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained GRID lip reader.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speakers", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    records = [row for row in read_manifest(args.manifest) if row["speaker"] in args.speakers]
    loader = DataLoader(MouthDataset(records, checkpoint["mean"], checkpoint["std"]), args.batch_size,
                        collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LipReader().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    pairs = []
    with torch.no_grad():
        for videos, _, lengths, _, batch_records in loader:
            predictions = model(videos.to(device), lengths).cpu()
            for i, record in enumerate(batch_records):
                pairs.append((record["text"], greedy_decode(predictions[i, :lengths[i]])))
    result = {"utterances": len(pairs), "cer": error_rate(pairs), "wer": error_rate(pairs, words=True),
              "examples": [{"reference": ref, "prediction": pred} for ref, pred in pairs[:20]]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
