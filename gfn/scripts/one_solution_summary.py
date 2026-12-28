"""Main comparison (found share@100 on held-out tasks, all lengths pooled) and the hidden-example vote (run from gfn/)."""
import contextlib
import glob
import io
import json
import re

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import one_solution_report as O
    import hidden_demo_report as H

fold = O.T.folds(sorted(O.ITEMS.values(), key=lambda x: x["index"]))
for how in ("random", "simplest"):
    print("\n==", how)
    v = {}
    for f in glob.glob(f"../data/rule_gfn/one_{how}_*_[0-4]_[0-2].json"):
        m, seed = re.search(rf"one_{how}_(.*)_\d_(\d)\.json", f).groups()
        r = json.load(open(f))
        if r["history"][-1]["step"] == r["steps"]:
            for x in r["history"][-1]["held"]:
                if x["n_programs"] > 1:
                    v.setdefault(m, {}).setdefault(x["index"], {})[int(seed)] = O.metrics(O.ITEMS[x["index"]], x["probs"], how)
    for key in ("found share@100", "distinct@100", "solve@100"):
        for a, b in (("gfn_demo", "bc_self"), ("gfn_demo", "bc_self64"), ("bc_self64", "bc_self"), ("gfn_demo", "bc")):
            both = {i: [(v[a][i][s][key], v[b][i][s][key]) for s in v[a][i] if s in v[b].get(i, {})] for i in v[a]}
            both = {i: np.mean(q, 0) for i, q in both.items() if q}
            d = {i: q[0] - q[1] for i, q in both.items()}
            seeds = sorted({s for i in v[a] for s in v[a][i] if s in v[b].get(i, {})})
            runs = [np.mean([v[a][i][s][key] - v[b][i][s][key] for i in d if fold[i] == k]) for s in seeds for k in range(5)]
            print(f"  {key:16s} {a}-{b}: {np.mean([q[0] for q in both.values()]):.3f} vs {np.mean([q[1] for q in both.values()]):.3f}  {O.ci(np.array(list(d.values())))}"
                  f"  tasks {len(d)}, seeds {len(seeds)}, better in {sum(x > 0 for x in runs)}/{len(runs)} runs")
    for g, keep in H.groups.items():
        print("  vote,", g)
        acc = {}
        for m in O.METHODS:
            rows = [x for f in glob.glob(f"../data/hidden_demo/one/{how}_{m}_[0-4]*.json") for x in json.load(open(f)) if keep(x)]
            s = [(x, H.score(x)) for x in rows]
            ok = np.array([q["vote"] if q else 0.0 for _, q in s])
            sh, hit = np.array([q["share"] for _, q in s if q]), np.array([q["vote"] for _, q in s if q])
            acc[m] = {}
            for (x, _), o in zip(s, ok):
                acc[m].setdefault(x["index"], []).append(o)
            bins = " ".join(f"{lo:.1f}-{min(hi, 1):.1f}: {hit[q].mean():.2f}({q.sum()})" for lo, hi in ((0, .5), (.5, .8), (.8, .999), (.999, 1.01)) if (q := (sh >= lo) & (sh < hi)).any())
            print(f"    {m:9s} vote right {ok.mean():.3f}, no rule {np.mean([q is None for _, q in s]):.2f}, rules disagree {np.mean([bool(q and q['split']) for _, q in s]):.2f}, AUROC {H.auroc(sh, hit):.2f}, unanimous but wrong {np.mean([bool(q and not q['split'] and q['vote'] == 0) for _, q in s]):.3f} | {bins}")
        for b in ("bc_self", "bc"):
            print("    gfn -", b, O.ci(np.array([np.mean(acc["gfn_demo"][i]) - np.mean(acc[b][i]) for i in acc["gfn_demo"]])))
