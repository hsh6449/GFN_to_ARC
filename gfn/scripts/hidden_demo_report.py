"""Vote over fitting rules against single rules, from the output of hidden_demo.py (run from gfn/)."""
import glob
import json

import numpy as np

D = "../data/hidden_demo/v2/"
rng = np.random.default_rng(0)


def score(x):
    """Probability that each way of answering is right (ties in the vote count as a fraction)."""
    v, c = np.array(x["votes"], float), x["correct"]
    if not len(v):
        return None
    top = v == v.max()
    hit = lambda k: float(k == c)
    rank = np.argsort(-v, kind="stable")[:2]
    return {"vote": float(c is not None and top[c]) / top.sum(), "random one": float(v[c] / v.sum()) if c is not None else 0.0,
            "first": hit(x["first"]), "simplest": hit(x["simplest"]), "likeliest": hit(x["heaviest"]),
            "vote top2": float(c in rank.tolist()), "any": float(c is not None), "share": float(v.max() / v.sum()), "split": len(v) > 1}


def auroc(conf, ok):
    a, b = conf[ok > .5], conf[ok <= .5]
    return float((a[:, None] > b).mean() + (a[:, None] == b).mean() / 2) if len(a) and len(b) else float("nan")


def ci(d, task):
    ids = np.unique(task)
    s = np.array([d[task == i].sum() for i in ids]); n = np.array([(task == i).sum() for i in ids])
    b = rng.integers(0, len(ids), (4000, len(ids)))
    return np.percentile(s[b].sum(1) / n[b].sum(1), [2.5, 97.5])


groups = {"all but one": lambda x: len(x["visible"]) == x["n_demos"] - 1 and x["n_demos"] > 2, "one visible": lambda x: len(x["visible"]) == 1}
for name in ("exact", "both", "bcboth"):
    rows = [x for f in glob.glob(f"{D}{name}_*.json") for x in json.load(open(f))]
    for g, keep in groups.items():
        sel = [x for x in rows if keep(x)]
        pairs = [(x, s) for x in sel if (s := score(x))]
        print(f"\n{name} | {g}: conditions {len(sel)}, with an answer {len(pairs)}, rules disagree in {np.mean([s['split'] for _, s in pairs]):.0%}")
        for label, sub in (("all", pairs), ("rules disagree", [p for p in pairs if p[1]["split"]])):
            if not sub:
                continue
            t = np.array([x["index"] for x, _ in sub]); m = {k: np.array([s[k] for _, s in sub]) for k in sub[0][1]}
            print(f"  {label} n={len(sub)} tasks={len(set(t))}: " + ", ".join(f"{k} {m[k].mean():.3f}" for k in ("vote", "random one", "first", "simplest", "likeliest", "vote top2", "any")))
            for k in ("random one", "first", "simplest", "likeliest"):
                d = m["vote"] - m[k]; print(f"     vote - {k}: {d.mean():+.3f} [{ci(d, t)[0]:+.3f}, {ci(d, t)[1]:+.3f}]", end="")
            print(f"\n     vote share as confidence: AUROC {auroc(m['share'], m['vote']):.2f};", " ".join(
                f"share {lo:.1f}-{hi:.1f}: {m['vote'][q].mean():.2f} (n={q.sum()})" for lo, hi in ((0, .5), (.5, .8), (.8, .999), (.999, 1.01)) if (q := (m['share'] >= lo) & (m['share'] < hi)).any()))
