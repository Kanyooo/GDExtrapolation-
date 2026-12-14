"""Matched ablations. Run with argument tasks or pep; each writes its own JSON."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "outputs"
HERE.mkdir(exist_ok=True)


def arms(j, c):
    return {"GD": (0, 1.), "rule": (j, c), "terminal_pair": (j, c), "immediate": (0, c),
            "half_prefix": (j//2, c), "one_pair_later": (j+1, c),
            "half_increment": (j, 1+(c-1)/2), "double_increment": (j, 1+2*(c-1))}


def tasks():
    import convex_tasks as t
    import numpy as np
    from threadpoolctl import threadpool_limits
    records = []
    with threadpool_limits(limits=1):
        for name in t.LOADERS:
            for seed in t.SEEDS:
                w, grad, obj, L, _, _ = t.task(name, seed)
                for step in t.STEPS:
                    j, c = t.plan(step)
                    last = max(64, j+40)
                    checkpoints = sorted({1, j, j+1, j+3, j+20, 64})
                    row = {}
                    for arm, (start, factor) in arms(j, c).items():
                        x = w.copy()
                        norms, scores = [], {}
                        output = x
                        for m in range(last+1):
                            g = grad(x)
                            diagnostic = grad(output) if output is not x else g
                            norms.append(float(np.linalg.norm(diagnostic)))
                            if m in checkpoints:
                                scores[2*m] = [norms[-1], float(obj(output))]
                            if m < last:
                                a = float(step)/L
                                middle = x-a*g
                                end = middle-a*grad(middle)
                                output = end if factor == 1 or m < start else x+factor*(end-x)
                                x = end if arm == "terminal_pair" else output
                        assert np.isfinite(norms).all()
                        if arm == "GD":
                            target = norms[j+20]
                        row[arm] = dict(first_hit=next((2*i for i,v in enumerate(norms) if v<=target), None),
                                        checkpoints=scores)
                    records.append(dict(task=name, seed=seed, h=step, j=j, c=c, target=target, arms=row))
            print(name, flush=True)
    return records


def pep():
    import pep_warmup as p
    records = []
    for step in ("0.5","1","1.221","1.5","1.6","1.75","1.9"):
        n,c = p.design(step)
        j = n//2
        for pairs in sorted({1,j,j+1,j+3}):
            cache = {}
            row = {}
            for arm, (start, factor) in arms(j,float(c)).items():
                schedule = tuple(1. if i<start else factor for i in range(pairs))
                if arm == "terminal_pair":
                    schedule = (1.,)*(pairs-1) + (schedule[-1],)
                if schedule not in cache:
                    cache[schedule] = p.solve_pep(float(step), schedule)
                row[arm] = cache[schedule]
            records.append(dict(h=step, j=j, N=2*pairs, arms=row))
            print(step,2*pairs, flush=True)
    return records


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in ('pep','tasks'): raise SystemExit('Choose pep or tasks.')
    records = {"tasks":tasks,"pep":pep}[mode]()
    (HERE/f"launch_{mode}.json").write_text(json.dumps(records,indent=2)+"\n")
