def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        next_row = [i]
        for j, observed in enumerate(hypothesis, start=1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1,
                                row[j - 1] + (expected != observed)))
        row = next_row
    return row[-1]


def error_rate(pairs, words: bool = False) -> float:
    errors = total = 0
    for reference, hypothesis in pairs:
        reference = reference.split() if words else list(reference)
        hypothesis = hypothesis.split() if words else list(hypothesis)
        errors += edit_distance(reference, hypothesis)
        total += len(reference)
    return errors / max(total, 1)
