#!/usr/bin/env python3
"""Advanced 8-puzzle solver that explores multiple paths and picks the shortest."""

import heapq
import os
import random
import re
import sys

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
GOAL_POS = {tile: (i // 3, i % 3) for i, tile in enumerate(GOAL)}
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def parse_tokens(text):
    cleaned = text.strip()
    if len(cleaned) == 9 and cleaned.isdigit():
        return [int(ch) for ch in cleaned]
    parts = [p for p in re.split(r"[\s,;]+", cleaned) if p]
    return [int(p) for p in parts]


def parse_initial_state(argv):
    args = argv[1:]
    if not args:
        tiles = list(range(9))
        random.shuffle(tiles)
        return tuple(tiles)

    try:
        if len(args) == 1 and os.path.isfile(args[0]):
            with open(args[0], "r", encoding="utf-8") as f:
                tiles = parse_tokens(f.read())
        elif len(args) == 1:
            tiles = parse_tokens(args[0])
        elif len(args) == 9:
            tiles = [int(a) for a in args]
        else:
            raise ValueError("Provide no args, a file path, or 9 tile values (0-8).")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Usage: python puzzle_solver_ad.py [file | 1 2 3 4 0 6 7 5 8 | \"1 2 3 4 0 6 7 5 8\"]",
            file=sys.stderr,
        )
        sys.exit(1)
    except OSError as exc:
        print(f"Error reading file '{args[0]}': {exc}", file=sys.stderr)
        sys.exit(1)

    if len(tiles) != 9 or set(tiles) != set(range(9)):
        print("Error: puzzle must contain each number from 0 to 8 exactly once.", file=sys.stderr)
        sys.exit(1)

    return tuple(tiles)


def is_solvable(state):
    non_zero = [t for t in state if t != 0]
    inversions = 0
    for i in range(len(non_zero)):
        for j in range(i + 1, len(non_zero)):
            if non_zero[i] > non_zero[j]:
                inversions += 1
    return inversions % 2 == 0


def manhattan(state):
    dist = 0
    for idx, tile in enumerate(state):
        if tile == 0:
            continue
        r, c = idx // 3, idx % 3
        gr, gc = GOAL_POS[tile]
        dist += abs(r - gr) + abs(c - gc)
    return dist


def get_neighbors(state):
    zero_idx = state.index(0)
    zr, zc = zero_idx // 3, zero_idx % 3
    neighbors = []
    for dr, dc in MOVES:
        nr, nc = zr + dr, zc + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            swap_idx = nr * 3 + nc
            lst = list(state)
            lst[zero_idx], lst[swap_idx] = lst[swap_idx], lst[zero_idx]
            neighbors.append(tuple(lst))
    return neighbors


def solve_astar(start, forbidden=None):
    if start == GOAL:
        return []

    blocked = forbidden if forbidden is not None else set()
    counter = 0
    open_heap = [(manhattan(start), 0, counter, start)]
    came_from = {}
    g_score = {start: 0}
    closed = set(blocked)

    while open_heap:
        _, g, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == GOAL:
            path = []
            node = current
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        closed.add(current)
        for nxt in get_neighbors(current):
            if nxt in closed:
                continue
            tentative_g = g + 1
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                counter += 1
                f = tentative_g + manhattan(nxt)
                heapq.heappush(open_heap, (f, tentative_g, counter, nxt))

    return None


def find_dfs_paths(start, max_depth, max_nodes=6000, max_lengths=6):
    """Find multiple loop-free solution paths of distinct lengths via bounded DFS."""
    found = {}
    nodes = 0
    stack = [(start, [start], {start})]

    while stack and nodes < max_nodes and len(found) < max_lengths:
        current, path, visited = stack.pop()
        nodes += 1
        steps = len(path) - 1
        if current == GOAL:
            if steps not in found:
                found[steps] = path[1:]
            continue
        if steps >= max_depth:
            continue

        # Explore neighbors without revisiting states on the current path.
        for nxt in get_neighbors(current):
            if nxt not in visited and steps + 1 + manhattan(nxt) <= max_depth:
                stack.append((nxt, path + [nxt], visited | {nxt}))

    return found


def find_detour_paths(start, opt_len, max_paths=5):
    """Find alternative valid loop-free paths by forcing 1- or 2-step detours."""
    found = {}
    prefixes = []
    for n1 in get_neighbors(start):
        if n1 != GOAL:
            prefixes.append([n1])
            for n2 in get_neighbors(n1):
                if n2 != start and n2 != GOAL:
                    prefixes.append([n1, n2])

    for prefix in prefixes:
        if len(found) >= max_paths:
            break
        forbidden = {start} | set(prefix[:-1])
        tail = solve_astar(prefix[-1], forbidden=forbidden)
        if tail is None:
            continue
        full_path = prefix + tail
        length = len(full_path)
        if length != opt_len and length not in found:
            found[length] = full_path

    return found


def print_board(state):
    for r in range(3):
        print(f"{state[r * 3]} {state[r * 3 + 1]} {state[r * 3 + 2]}")


def main():
    initial = parse_initial_state(sys.argv)
    print("Initial state of the puzzle:")
    print_board(initial)
    print("Solving the puzzle...")

    if not is_solvable(initial):
        print("Puzzle is unsolvable!")
        return 0

    if initial == GOAL:
        print("Shortest path found: 0 moves")
        return 0

    opt_path = solve_astar(initial)
    if opt_path is None:
        print("Puzzle is unsolvable!")
        return 0

    opt_len = len(opt_path)
    discovered = {}

    if opt_len <= 8:
        dfs_paths = find_dfs_paths(initial, max_depth=opt_len + 10)
        discovered.update(dfs_paths)

    if len(discovered) < 3:
        detour_paths = find_detour_paths(initial, opt_len)
        for length, path in detour_paths.items():
            if length not in discovered:
                discovered[length] = path

    discovered[opt_len] = opt_path

    # Show longer paths first, ending with the shortest discovered path.
    for length in sorted(discovered.keys(), reverse=True):
        print(f"Solving in {length} moves")

    best_len = min(discovered.keys())
    best_path = discovered[best_len]
    print(f"Shortest path found: {best_len} moves")
    for idx, board in enumerate(best_path, start=1):
        print(f"Step {idx}:")
        print_board(board)
    return 0


if __name__ == "__main__":
    sys.exit(main())
