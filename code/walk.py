"""The simulated walk of the figure on regeneration times. Standard library only.
Run python -I -B walk.py. Bias 1/2, offspring 1 or 2 with equal probability,
6000 steps, seed 7. The tree is grown as the walk visits it.
"""
import json
import random


def walk(steps=6000, lam=0.5, seed=7):
    rng = random.Random(seed)
    children = {}
    v = ()
    levels = [0]
    for _ in range(steps):
        if v not in children:
            children[v] = rng.choice((1, 2))
        z = children[v]
        # no parent is attached to the root, so from the root the walk goes down
        if v and rng.random() < lam / (lam + z):
            v = v[:-1]
        else:
            v = v + (rng.randrange(z),)
        levels.append(len(v))
    return levels


def regenerations(levels):
    """Times at which the walk reaches a new level and, up to the end of the run,
    never goes below it again."""
    low = list(levels)
    for i in range(len(levels) - 2, -1, -1):
        low[i] = min(levels[i], low[i + 1])
    times, best = [], levels[0]
    for n in range(1, len(levels)):
        if levels[n] > best:
            best = levels[n]
            if low[n] >= levels[n]:
                times.append(n)
    return times


if __name__ == "__main__":
    levels = walk()
    times = regenerations(levels)
    print(json.dumps({
        "seed": 7,
        "steps": len(levels) - 1,
        "levels_0_to_100": levels[:101],
        "regeneration_times_to_100": [n for n in times if n <= 100],
        "regeneration_times_in_run": len(times),
        "final_level": levels[-1],
    }))
