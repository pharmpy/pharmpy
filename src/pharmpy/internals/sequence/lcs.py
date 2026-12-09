# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import Hashable, Iterator, Sequence
from typing import Literal

C = Literal[-1, 0, 1]


def diff[T](old: Sequence[T], new: Sequence[T]) -> Iterator[tuple[C, T]]:
    """Get diff between a and b in order for all elements.

    Optimizes by first handling equal elements from the head and tail
    Each entry is a pair of operation (+1, -1 or 0) and the element
    """
    i = 0
    for a, b in zip(old, new):
        if a == b:
            yield (0, b)
            i += 1
        else:
            break

    rold = old[i:]
    rnew = new[i:]

    saved = []
    for a, b in zip(reversed(rold), reversed(rnew)):
        if a == b:
            saved.append((0, b))
        else:
            break

    rold = rold[: len(rold) - len(saved)]
    rnew = rnew[: len(rnew) - len(saved)]

    c = _matrix(rold, rnew)
    yield from _diff(c, rold, rnew, len(rold) - 1, len(rnew) - 1)

    while saved:
        yield saved.pop()


def _matrix[T](a: Sequence[T], b: Sequence[T]) -> Sequence[Sequence[int]]:
    # generate matrix of length of longest common subsequence for sublists of both lists
    lengths = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x == y:
                lengths[i + 1][j + 1] = lengths[i][j] + 1
            else:
                lengths[i + 1][j + 1] = max(lengths[i + 1][j], lengths[i][j + 1])
    return lengths


def _diff[T](
    c: Sequence[Sequence[int]], x: Sequence[T], y: Sequence[T], i: int, j: int
) -> Iterator[tuple[C, T]]:
    """Print the diff using LCS length matrix using backtracking."""
    if i < 0 and j < 0:
        return
    elif i < 0:
        yield from _diff(c, x, y, i, j - 1)
        yield 1, y[j]
    elif j < 0:
        yield from _diff(c, x, y, i - 1, j)
        yield -1, x[i]
    elif x[i] == y[j]:
        yield from _diff(c, x, y, i - 1, j - 1)
        yield 0, x[i]
    elif c[i + 1][j] >= c[i][j + 1]:
        yield from _diff(c, x, y, i, j - 1)
        yield 1, y[j]
    else:
        yield from _diff(c, x, y, i - 1, j)
        yield -1, x[i]


def _lcs_match_pairs[T: Hashable](a: list[T], b: list[T]) -> list[tuple[int, int]]:
    """Return index pairs (i, j) for one Longest Common Subsequence of a and b."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])

    matches: list[tuple[int, int]] = []
    i = j = 0
    while i < m and j < n:
        if a[i] == b[j]:
            matches.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1

    return matches


def merge_multi_diff_sequence[T: Hashable](
    lists: list[list[T]],
) -> list[tuple[T, list[int]]]:
    """Merge n ordered lists of hashable items into one sequence.

    Uses LCS alignment.

    Returns a list of (item, present_in)
    """
    if not lists:
        return []

    merged: list[tuple[T, set[int]]] = [(item, {0}) for item in lists[0]]

    for k in range(1, len(lists)):
        other = lists[k]
        base_items = [item for item, _ in merged]
        matches = _lcs_match_pairs(base_items, other)

        next_merged: list[tuple[T, set[int]]] = []
        idx_a = 0
        idx_b = 0

        for match_a, match_b in matches:
            while idx_a < match_a:
                next_merged.append(merged[idx_a])
                idx_a += 1

            while idx_b < match_b:
                next_merged.append((other[idx_b], {k}))
                idx_b += 1

            item, present = merged[idx_a]
            present.add(k)
            next_merged.append((item, present))
            idx_a += 1
            idx_b += 1

        while idx_a < len(merged):
            next_merged.append(merged[idx_a])
            idx_a += 1

        while idx_b < len(other):
            next_merged.append((other[idx_b], {k}))
            idx_b += 1

        merged = next_merged

    return [(item, sorted(present)) for item, present in merged]
