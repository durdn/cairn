from dataclasses import dataclass


class Conflict(ValueError):
    pass


@dataclass(frozen=True)
class Block:
    id: str
    kind: str
    spans: tuple[tuple[int, int], ...]
    name: str = ""
    group: str = ""
    protected: bool = False

    @property
    def size(self):
        return sum(end - start for start, end in self.spans)


@dataclass(frozen=True)
class Deletion:
    length: int
    removed: tuple[tuple[int, int], ...]
    retained: tuple[tuple[int, int], ...]
    selected: tuple[str, ...]
    blocks: dict[str, Block]
    remaining: int

    def in_suffix(self, start: int, end: int | None = None):
        end = self.length if end is None else end
        return tuple(
            (max(a, start) - start, min(b, end) - start)
            for a, b in self.retained if max(a, start) < min(b, end)
        )


def plan(length: int, blocks: dict[str, Block], ids: list[str], *, archived=None) -> Deletion:
    if not isinstance(ids, list) or not ids or any(not isinstance(key, str) for key in ids):
        raise Conflict("block_ids must be a nonempty array of distinct strings")
    requested = set(ids)
    if len(requested) != len(ids):
        raise Conflict("block_ids must be a nonempty array of distinct strings")
    if any(key not in blocks and (archived is None or archived(key) is None) for key in ids):
        raise Conflict("unknown block ID")
    live = [blocks[key] for key in ids if key in blocks and blocks[key].spans]
    if not live:
        retained = ((0, length),) if length else ()
        return Deletion(length, (), retained, (), blocks.copy(), length)
    groups = {block.group for block in live if block.group}
    selected = tuple(
        key for key, block in blocks.items()
        if block.spans and (key in requested or block.group in groups)
    )
    if any(blocks[key].protected for key in selected):
        raise Conflict("block or its tool group is protected")
    removed = []
    cursor = 0
    retained = []
    for a, b in sorted(span for key in selected for span in blocks[key].spans):
        if not cursor <= a < b <= length:
            raise Conflict("invalid or overlapping deletion spans")
        if cursor == a and removed:
            removed[-1] = (removed[-1][0], b)
        else:
            if cursor < a:
                retained.append((cursor, a))
            removed.append((a, b))
        cursor = b
    if cursor < length:
        retained.append((cursor, length))

    # Walk the disjoint retained ranges in token order to rebase the live ledger.
    selected_ids = set(selected)
    owner_spans = sorted((a, b, key) for key, block in blocks.items()
                         if key not in selected_ids for a, b in block.spans)
    shift = 0
    hole = 0
    mapped = {key: [] for key in blocks}
    for a, b, key in owner_spans:
        while hole < len(removed) and removed[hole][1] <= a:
            lo, hi = removed[hole]
            shift += hi - lo
            hole += 1
        if hole < len(removed) and b > removed[hole][0]:
            raise Conflict("live block overlaps deletion")
        mapped[key].append((a - shift, b - shift))
    rebased = {
        key: Block(key, block.kind, tuple(mapped[key]), block.name, block.group, block.protected)
        for key, block in blocks.items()
    }
    return Deletion(length, tuple(removed), tuple(retained), selected, rebased,
                    sum(b - a for a, b in retained))
