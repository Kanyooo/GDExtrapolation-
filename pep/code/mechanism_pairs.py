"""Recompute Figure 1b with the full interpolation SDP."""
from pathlib import Path
import json

DEST = Path(__file__).resolve().parents[1] / "outputs"
DEST.mkdir(exist_ok=True)
DATA = DEST / "mechanism_two_step_pep.json"

def solve_pairs():
    from pep_warmup import solve_pep
    rows = []
    for n in (2, 4, 6, 8):
        periods = n // 2
        schedules = {"terminal": [1.] * (periods - 1) + [1.2], "feedback": [1.2] * periods}
        cache = {}
        result = {}
        for arm, schedule in schedules.items():
            if tuple(schedule) not in cache:
                cache[tuple(schedule)] = solve_pep(1., schedule)
            result[arm] = cache[tuple(schedule)]
        rows.append({"N": n, "schedules": schedules, "results": result})
    DATA.write_text(json.dumps({"normalized_step": 1, "coefficient": 1.2, "rows": rows}, indent=2) + "\n")


if __name__ == '__main__':
    solve_pairs()
