"""Aggregate generation metadata only."""

from zap.chat import THINK, TEXT, CALL, MODEL


def structure(tokens, markers):
    # Save only channel and repetition statistics, never private thought content.
    channels = {
        markers[k]: n
        for k, n in [(THINK, "reasoning"), (TEXT, "answer"), (CALL, "tool")]
    }
    seq = [channels[t] for t in tokens if t in channels]
    ngrams = [tuple(tokens[i : i + 8]) for i in range(len(tokens) - 7)]
    repeat = 1 - len(set(ngrams)) / len(ngrams) if ngrams else 0
    return dict(
        channels=seq[:10],
        markers=tokens.count(markers[MODEL]),
        length=len(tokens),
        repeat8=round(repeat, 4),
    )
