"""Deterministic centre-aware physical-group partitions with coverage checks."""

from itertools import permutations

import numpy as np


def sample_groups(indices, groups, limit, seed):
    """Label-blind round-robin sampling: small slides get a fair representation."""
    indices = np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    buckets = []
    for group in np.unique(groups[indices]):
        rows = indices[groups[indices] == group].copy()
        rng.shuffle(rows)
        buckets.append(rows)
    rng.shuffle(buckets)
    selected = []
    offset = 0
    while len(selected) < min(limit, len(indices)):
        for rows in buckets:
            if offset < len(rows):
                selected.append(rows[offset])
                if len(selected) == min(limit, len(indices)):
                    break
        offset += 1
    return np.asarray(selected, dtype=np.int64)


def partition(indices, groups, centres, labels, classes, seed, fractions):
    """Randomize whole groups per centre; accept only full-class partitions.

    Labels may be used by the trusted split curator or on non-target development
    data. This routine is never called with final target labels in predict.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0 or np.any(labels[indices] < 0):
        raise ValueError("Cannot partition empty or biologically unlabeled development data")
    if not np.isclose(sum(fractions), 1) or min(fractions) <= 0:
        raise ValueError("Partition fractions must be positive and sum to one")
    expected = set(range(classes))
    for attempt in range(500):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
        parts = [[] for _ in fractions]
        feasible = True
        for centre in np.unique(centres[indices]):
            rows = indices[centres[indices] == centre]
            unique = np.unique(groups[rows])
            if len(unique) < len(parts):
                feasible = False
                break
            rng.shuffle(unique)
            boundaries = []
            previous = 0
            for j, fraction in enumerate(np.cumsum(fractions)[:-1]):
                boundary = max(previous + 1, round(fraction * len(unique)))
                boundary = min(boundary, len(unique) - (len(parts) - j - 1))
                boundaries.append(boundary)
                previous = boundary
            for destination, selected in zip(parts, np.split(unique, boundaries), strict=True):
                destination.extend(rows[np.isin(groups[rows], selected)].tolist())
        if not feasible:
            break
        result = [np.sort(np.asarray(part, dtype=np.int64)) for part in parts]
        if all(set(labels[part].tolist()) == expected for part in result):
            if sum(map(len, result)) != len(indices):
                raise AssertionError("Partition lost rows")
            return result
    raise ValueError("No group-disjoint, full-class partition found in 500 fixed attempts")


def outer_plans(centres, groups, labels, classes, seeds):
    for seed in seeds:
        for target, validation in permutations(sorted(np.unique(centres)), 2):
            source = np.flatnonzero((centres != target) & (centres != validation))
            train, reference, id_test = partition(
                source, groups, centres, labels, classes, seed, (0.6, 0.2, 0.2)
            )
            validation_rows = np.flatnonzero(centres == validation)
            geometry, outcome = partition(
                validation_rows, groups, centres, labels, classes, seed + 10000, (0.5, 0.5)
            )
            target_rows = np.flatnonzero(centres == target)
            yield {
                "seed": seed,
                "target": str(target),
                "validation": str(validation),
                "train": train,
                "reference": reference,
                "id_test": id_test,
                "validation_geometry": geometry,
                "validation_outcome": outcome,
                "target_test": target_rows,
            }
