from pathlib import Path

# Class 0 is reserved for the CTC blank. Character classes start at 1.
VOCAB = " abcdefghijklmnopqrstuvwxyz"


def read_align(path: str | Path) -> str:
    """Read a GRID .align file and remove silence tokens."""
    words = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            fields = line.split()
            if len(fields) >= 3 and fields[2] not in {"sil", "sp"}:
                words.append(fields[2].lower())
    return " ".join(words)


def encode(text: str) -> list[int]:
    invalid = set(text) - set(VOCAB)
    if invalid:
        raise ValueError(f"Characters outside vocabulary: {invalid}")
    return [VOCAB.index(character) + 1 for character in text]


def greedy_decode(log_probs) -> str:
    """Collapse repeated CTC classes and remove blank (class 0)."""
    output, previous = [], 0
    for index in log_probs.argmax(-1).tolist():
        if index != previous and index != 0:
            output.append(VOCAB[index - 1])
        previous = index
    return "".join(output)
