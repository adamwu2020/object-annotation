"""Deterministic, class-stratified, group-aware train/val/test split (README §10)."""
from __future__ import annotations

import random
from collections import Counter, defaultdict


def stratified_split(
    items: list[tuple[str, list[str], str | None]],
    ratios: dict[str, float],
    seed: int = 0,
) -> dict[str, str]:
    """Assign items to splits.

    items: (item_id, class_names_in_item, group_key). Items sharing a group key (e.g. a capture
    sequence or location) always land in the same split to avoid near-duplicate leakage.
    ratios: e.g. {"train": 0.8, "val": 0.1, "test": 0.1}.

    Greedy iterative stratification: groups are visited rarest-class-first and each goes to the
    split with the largest remaining demand for that class (ties → largest overall deficit).
    """
    ratios = {k: v for k, v in ratios.items() if v > 0}
    if not ratios:
        return {i: "train" for i, _, _ in items}
    total_r = sum(ratios.values())
    ratios = {k: v / total_r for k, v in ratios.items()}
    names = list(ratios)

    groups: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for item_id, classes, group in items:
        groups[group or f"__item__{item_id}"].append((item_id, classes))

    class_total = Counter(c for _, classes, _ in items for c in classes)
    n_items = len(items)
    demand = {s: {c: class_total[c] * ratios[s] for c in class_total} for s in names}
    size_demand = {s: n_items * ratios[s] for s in names}

    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)

    def rarity(key: str) -> float:
        cls = {c for _, classes in groups[key] for c in classes}
        return min((class_total[c] for c in cls), default=float("inf"))

    keys.sort(key=rarity)  # stable: shuffle order breaks ties
    assignment: dict[str, str] = {}
    for key in keys:
        members = groups[key]
        counts = Counter(c for _, classes in members for c in classes)
        if counts:
            rare = min(counts, key=lambda c: (class_total[c], c))
            best = max(names, key=lambda s: (demand[s][rare], size_demand[s]))
        else:
            best = max(names, key=lambda s: size_demand[s])
        for item_id, _ in members:
            assignment[item_id] = best
        for c, n in counts.items():
            demand[best][c] -= n
        size_demand[best] -= len(members)
    return assignment
