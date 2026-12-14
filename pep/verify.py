"""Reconstruct all main numerical comparisons from archived solver and task outputs.

Run with Python 3 (standard library). For the independent rational proof, run
finite_gain_certificate.py. The approximate PEP estimates are diagnostics only.
"""
from collections import Counter
from fractions import Fraction as Q
import csv
import json
from math import ceil, sqrt, isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load(stem):
    return json.loads((DATA / (stem + ".json")).read_text())


def rows(stem):
    with (HERE / (stem + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def design(h):
    h = Q(h)
    n = 2
    while abs(1-h)**n * (1+h*n) > 1:
        n += 2
    return n, 1+(2-h)/(4*h)


def terminal():
    hist = []
    for n in (2,5,10,20,40):
        r = load("opt-"+str(n))
        assert r["N"]==n
        a = r["alpha_critical"]
        t = n+1+a
        H = sum(t/((2*j+1)*t-2*j*(j+1)) for j in range(n))
        assert abs((a*a+a*(1+a)**2/n)*H-1)<1e-12
        best = max(r["history"],key=lambda x:x["gain"])
        assert best["alpha"]==r["alpha_opt_numerical"]
        assert best["gain"]==r["gain_opt_numerical"]
        assert all(a<=x["alpha"]<=n/(n+1+a)<0.999 for x in r["history"])
        assert best["gain"]>a
        e = 2*n/(sqrt((n+1)**2+4*n)+n+1)
        hist.extend(r["history"])
        print("Terminal",n,*[f"{v:.4f}" for v in (e,best['alpha'],best['gain'],a)],best["status"])
    print("Search diagnostics:",Counter(x["status"] for x in hist),
          min(x["residual"] for x in hist),min(x["eigmin"] for x in hist))
    assert Counter(x['status'] for x in hist)=={'optimal':33,'optimal_inaccurate':40}
    bounds = load("finite_gain_bounds")["rows"]
    csv_bounds = rows("certified_retention")
    assert len(csv_bounds)==len(bounds)==6
    assert sum(x["verified_cells"] for x in bounds)==1223
    assert max(x["max_dyadic_depth"] for x in bounds)==20
    for j,(x,y) in enumerate(zip(bounds,csv_bounds)):
        lo,hi = Q(x["lower"]),Q(x["upper"])
        assert lo+Q(1,10**8)==Q(x["endpoint_upper"])<hi
        assert hi-lo==Q(x["max_gap"])
        if j: assert hi<Q(bounds[j-1]["lower"])
        assert int(y["N"])==x["N"] and Q(y["lower"])==lo and Q(y["upper"])==hi
        pct = y["conservative_label"].strip("%")
        digits = len(pct.split(".")[-1])
        assert Q(pct)<=100*lo/hi<Q(pct)+Q(1,10**digits)
        print("Bracket",x["N"],x["lower"],x["upper"],x["max_gap"],y["conservative_label"],x["verified_cells"])
    data = load("mechanism_two_step_pep")
    assert data["normalized_step"]==1 and data["coefficient"]==1.2
    unique = {}
    errors = []
    for r in data["rows"]:
        n = r["N"]
        assert r["schedules"]=={"terminal":[1.]*(n//2-1)+[1.2],"feedback":[1.2]*(n//2)}
        for arm,schedule in r["schedules"].items():
            rec = r["results"][arm]
            key = tuple(schedule)
            assert unique.setdefault(key,rec)==rec
            gain = 1/rec["gradient_norm"]-1-n
            errors.append(abs(gain-(n/5 if arm=="feedback" else 0.4)))
            print("Pair",n,arm,f"{gain:.10f}",rec["status"])
    assert sum(v["status"]=="optimal_inaccurate" for v in unique.values())==1
    assert len(unique)==7 and max(errors)<2.1e-7
    print("Pair maximum absolute discrepancy",max(errors))


def general():
    data = load("launch_pep")
    assert len(data)==24
    assert len({(r["h"],r["N"]) for r in data})==24
    expected = {"terminal_pair":.5,"one_pair_later":1.,"rule":1.5,"half_increment":.75}
    normalized = {(Q(r["h"]),int(r["N"]),r["schedule"]):r for r in rows("normalized_pep")}
    exact_err, norm_err, programs = [], [], []
    assert len(normalized)==28
    for r in data:
        h,j,n = Q(r["h"]),r["j"],r["N"]
        warm,c = design(h)
        assert warm==2*j and n in {2,warm,warm+2,warm+6}
        arms = r["arms"]
        options = {"GD": (0,1), "rule": (j,c), "immediate": (0,c),
                   "half_prefix": (j//2,c),"one_pair_later":(j+1,c),
                   "terminal_pair": (max(j,n//2-1),c),
                   "half_increment": (j,(1+c)/2),"double_increment":(j,2*c-1)}
        group = {}
        for arm,(start,fac) in options.items():
            schedule = tuple(1 if i<start else fac for i in range(n//2))
            v = arms[arm]
            assert group.setdefault(schedule,v)==v
            assert isclose(v["gradient_norm"],1/(float(1+h*n)*sqrt(v["scaled_primal_objective"])),rel_tol=1e-13)
        programs.extend(group.values())
        if n>=warm:
            q = 1 + h*warm + h*c*(n-warm)
            exact_err.append(abs(arms["rule"]["gradient_norm"]*float(q)-1))
            if n>warm:
                assert arms["rule"]["gradient_norm"]<arms["GD"]["gradient_norm"]
        if h==Q(3,2):
            print("Early ratio",n,*[f'{arms[m]["gradient_norm"]/arms["GD"]["gradient_norm"]:.8f}' for m in ("rule","immediate")])
        if n!=warm+6: continue
        W = arms["rule"]["gradient_norm"]
        margin = 100*(1-W*float(1+h*n+(2-h)))
        assert margin>0
        err = []
        codes = []
        for arm,pred in expected.items():
            rec = arms[arm]
            v = float((1/rec["gradient_norm"]-float(1+h*n))/float(2-h))
            csv_rec = normalized[h,n,arm]
            assert float(csv_rec["expected"])==pred
            assert abs(float(csv_rec["observed"])-v)<1e-12
            assert csv_rec["status"]==rec["status"]
            err.append(abs(v-pred))
            codes.append(rec["status"])
        norm_err.extend(err)
        print("After three pairs",r["h"],warm,n,f'{W:.6f}',f'{margin:.3f}%',*[f'{v:.3g}' for v in err],codes.count("optimal_inaccurate"))
    assert len(norm_err)==28 and max(norm_err)<8.4e-5
    assert sum(x["status"]=="optimal_inaccurate" for x in normalized.values())==6
    assert len(exact_err)==21 and max(exact_err)<1.39e-7
    status = Counter(x["status"] for x in programs)
    gap = max(x["absolute_primal_dual_gap"] for x in programs)
    slack = min(x["min_interpolation_slack"] for x in programs)
    eig = min(x["min_gram_eigenvalue"] for x in programs)
    print("Normalized maximum, norm relative maximum",max(norm_err), max(exact_err))
    print("Distinct programs",len(programs),status,gap,slack,eig)
    assert status=={'optimal':96,'optimal_inaccurate':17}
    assert gap<2.04e-9 and slack>-2.79e-9 and eig>-6.18e-9


def tasks():
    raw = load("launch_tasks")
    paired = {(r["task"],int(r["seed"]),r["h"]):r for r in rows("paired_targets")}
    stats = {r["h"]:r for r in rows("savings_by_step")}
    assert len(raw)==len(paired)==120
    assert len(stats)==8
    for r in raw:
        n,c = design(r["h"])
        n0 = n+40
        assert 2*r["j"]==n and float(c)==r["c"]
        key = r["task"],r["seed"],r["h"]
        q = paired[key]
        arms = r["arms"]
        assert n0==int(q["N"])==arms["GD"]["first_hit"]
        assert r["target"]==arms["GD"]["checkpoints"][str(n0)][0]
        assert all(x["first_hit"]%2==0 and 0<=x["first_hit"]<=max(128,n+80) for x in arms.values())
        for arm,prefix in [("immediate","immediate"),("rule","feedback"),("terminal_pair","last_pair")]:
            assert int(q[prefix+"_saved"])==n0-arms[arm]["first_hit"]
            assert float(q["gradient_"+prefix])==arms[arm]["checkpoints"][str(n0)][0]
        assert float(q["gradient_GD"])==r["target"]>float(q["gradient_feedback"])
        assert int(q["worst_case_reference"])==40-2*ceil(20/c)
    assert all((r["arms"]["rule"]["first_hit"]<r["arms"]["GD"]["first_hit"]) ==
               (r["arms"]["immediate"]["first_hit"]<r["arms"]["GD"]["first_hit"]) for r in raw)
    assert Counter(x["h"] for x in paired.values() if x["immediate_saved"]!=x["feedback_saved"])=={"0.5":5,"1.221":10}
    assert sum(int(x["feedback_saved"])>0 for x in paired.values())==75
    print("Ablations: earlier, tied, later, median savings")
    for arm in raw[0]["arms"]:
        saved = [r["arms"]["GD"]["first_hit"]-r["arms"][arm]["first_hit"] for r in raw]
        print(arm,sum(v>0 for v in saved),saved.count(0),sum(v<0 for v in saved),median(saved))
        if arm=="double_increment":
            assert all(r["h"]=="0.5" and r["task"]=="diabetes_ridge" for i,r in enumerate(raw) if saved[i]<0)
    for h in sorted(stats,key=Q):
        cases = [x for x in paired.values() if x["h"]==h]
        assert len(cases)==15
        n,c = design(h)
        ref = 40-2*ceil(20/c)
        saved = [int(x["feedback_saved"]) for x in cases]
        imm = [int(x["immediate_saved"]) for x in cases]
        drop = [100*(1-float(x["gradient_feedback"])/float(x["gradient_GD"])) for x in cases]
        assert list(map(int,[stats[h][s] for s in ("n_h","reference","minimum","median","maximum","n_matches","n_earlier")]))==[n,ref,min(saved),median(saved),max(saved),saved.count(ref),sum(s>0 for s in saved)]
        print("Tasks",h,n,ref,min(saved),median(saved),max(saved),median(imm),saved.count(ref),f'{median(drop):.5g}%')
    extra = Counter(int(x["feedback_saved"])-int(x["worst_case_reference"]) for x in paired.values())
    diff = Counter(int(x["immediate_saved"])-int(x["feedback_saved"]) for x in paired.values())
    assert extra=={0:110,2:10} and diff=={0:105,2:15}
    assert all(int(x["last_pair_saved"])==0 for x in paired.values())
    print("Excess savings of prescribed over worst-case reference:",extra)
    print("Excess savings of immediate start over prescribed:",diff)


if __name__=="__main__":
    terminal()
    general()
    tasks()

