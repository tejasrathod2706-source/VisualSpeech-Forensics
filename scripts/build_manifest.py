import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from lipread.text import read_align

VIDEO_SUFFIXES = (".mpg", ".mp4", ".avi", ".mov")


def find_video(speaker_dir: Path, stem: str):
    for suffix in VIDEO_SUFFIXES:
        candidates = list(speaker_dir.rglob(stem + suffix))
        if candidates:
            return candidates[0]
    return None


def main():
    parser = argparse.ArgumentParser(description="Create a GRID utterance manifest from .align files.")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for align in tqdm(sorted(args.raw_root.rglob("*.align")), desc="Reading alignments"):
        # macOS zip archives include binary metadata files named ._foo.align.
        if align.name.startswith("._"):
            continue
        relative = align.relative_to(args.raw_root)
        # Zenodo's alignments.zip extracts as alignments/s1/*.align, while
        # some reorganized copies keep them under s1/align/*.align.
        speaker = relative.parts[1] if relative.parts[0].lower() == "alignments" else relative.parts[0]
        video = find_video(args.raw_root / speaker, align.stem)
        if not video:
            continue
        text = read_align(align)
        if text:
            rows.append({"speaker": speaker, "video_path": str(video.resolve()),
                         "align_path": str(align.resolve()), "text": text})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=["speaker", "video_path", "align_path", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} paired utterances to {args.output}")


if __name__ == "__main__":
    main()
