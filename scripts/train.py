import argparse
import json
from pathlib import Path

import torch
from torch.nn import CTCLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from lipread.dataset import MouthDataset, collate, crop_statistics, read_manifest
from lipread.metrics import error_rate
from lipread.model import LipReader
from lipread.text import greedy_decode


def evaluate(model, loader, device):
    model.eval()
    pairs = []
    with torch.no_grad():
        for videos, _, lengths, _, records in loader:
            log_probs = model(videos.to(device), lengths).cpu()
            for row, record in enumerate(records):
                pairs.append((record["text"], greedy_decode(log_probs[row, :lengths[row]])))
    return {"cer": error_rate(pairs), "wer": error_rate(pairs, words=True), "examples": pairs[:5]}


def main():
    parser = argparse.ArgumentParser(description="Train a speaker-independent GRID lip reader.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-speakers", nargs="+", required=True)
    parser.add_argument("--val-speakers", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Checkpoint to continue from.")
    parser.add_argument("--start-epoch", type=int, default=1,
                        help="Use 2 when resuming from an older checkpoint without epoch metadata.")
    args = parser.parse_args()
    if set(args.train_speakers) & set(args.val_speakers):
        raise ValueError("Training and validation speakers must not overlap.")

    records = read_manifest(args.manifest)
    training = [row for row in records if row["speaker"] in args.train_speakers]
    validation = [row for row in records if row["speaker"] in args.val_speakers]
    if not training or not validation:
        raise ValueError(f"Split is empty: train={len(training)}, validation={len(validation)}")
    mean, std = crop_statistics(training)
    train_loader = DataLoader(MouthDataset(training, mean, std), args.batch_size, shuffle=True,
                              num_workers=args.workers, collate_fn=collate)
    train_eval_loader = DataLoader(MouthDataset(training, mean, std), args.batch_size,
                                   num_workers=args.workers, collate_fn=collate)
    val_loader = DataLoader(MouthDataset(validation, mean, std), args.batch_size,
                            num_workers=args.workers, collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LipReader().to(device)
    loss_fn = CTCLoss(blank=0, zero_infinity=True)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    start_epoch = args.start_epoch
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
        best = checkpoint.get("best_cer", best)
        print(f"Resuming from {args.resume} at epoch {start_epoch}")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for videos, targets, lengths, target_lengths, _ in tqdm(train_loader, desc=f"Epoch {epoch}"):
            optimizer.zero_grad()
            log_probs = model(videos.to(device), lengths)
            loss = loss_fn(log_probs.transpose(0, 1), targets.to(device), lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item()
        seen, unseen = evaluate(model, train_eval_loader, device), evaluate(model, val_loader, device)
        row = {"epoch": epoch, "loss": loss_sum / len(train_loader),
               "seen_cer": seen["cer"], "seen_wer": seen["wer"],
               "unseen_cer": unseen["cer"], "unseen_wer": unseen["wer"]}
        history.append(row)
        print(json.dumps(row))
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch, "best_cer": best, "mean": mean, "std": std,
                 "train_speakers": args.train_speakers, "val_speakers": args.val_speakers}
        torch.save(state, args.output_dir / "latest.pt")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if unseen["cer"] < best:
            best = unseen["cer"]
            state["best_cer"] = best
            torch.save(state, args.output_dir / "best.pt")
    print(f"Best validation CER: {best:.3f}; checkpoint: {args.output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
