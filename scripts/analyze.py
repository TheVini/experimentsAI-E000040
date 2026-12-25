"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Ratio of test nRMSE = treatment / baseline (< 1: treatment better), Welch on log nRMSE, Cohen's d (pooled SD of the logs), TOST margin ln 1.10.
Confirmatory family: maxplus / tanh on narma10 and on mackey_glass, Holm over 2. Rule: Holm-significant and |ln ratio| >= ln 1.10 -> difference (the lower nRMSE wins);
TOST significant -> equivalent; else inconclusive. Exploratory (uncorrected): maxplus / relu, maxplus / rf, tanh / rf, relu / tanh; medians; diverged runs (scored 1.0); seconds."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA, MARGIN = 0.05, math.log(1.10)
TASKS = ["narma10", "mackey_glass"]
ARMS = ["tanh", "relu", "maxplus", "rf"]
CONF = [("maxplus", "tanh")]
EXPL = [("maxplus", "relu"), ("maxplus", "rf"), ("tanh", "rf"), ("relu", "tanh")]


def load(task, arm, key="test_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    pt = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp, "p_raw": p, "p_tost": pt, "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    out = {"cells": {}, "confirmatory": [], "exploratory": []}
    L = ["| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Seconds / run | Tuning: best val / median val (12 trials), trials with a diverged seed |", "|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        for a in ARMS:
            x = load(t, a); dv = int(load(t, a, "diverged").sum()); sec = load(t, a, "train_seconds").mean()
            tr = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{t}_{a}_trial*.json")]
            tu = [v["val_nrmse"] for v in tr]
            out["cells"][f"{t}_{a}"] = {"n": len(x), "median": float(np.median(x)), "gmean": float(np.exp(np.log(x).mean())), "diverged": dv, "seconds": float(sec), "best_val": min(tu)}
            L.append(f"| {t} | {a} | {len(x)} | {np.median(x):.4f} [{x.min():.4f}, {x.max():.4f}] | {np.exp(np.log(x).mean()):.4f} | {dv} | {sec:.1f} | {min(tu):.4f} / {np.median(tu):.4f}, {sum(v['diverged'] for v in tr)} |")
    rows = []
    for (tr_, ba), fam in [(p, "conf") for p in CONF] + [(p, "expl") for p in EXPL]:
        for t in TASKS:
            r = compare(load(t, tr_), load(t, ba)); r.update({"task": t, "pair": f"{tr_}_vs_{ba}", "family": fam}); rows.append(r)
    conf = [r for r in rows if r["family"] == "conf"]
    for r, ph in zip(conf, holm(np.array([r["p_raw"] for r in conf]))):
        r["p_holm"] = float(ph)
        r["verdict"] = (("treatment better" if r["ratio"] < 1 else "baseline better") if (ph < ALPHA and r["beyond_margin"]) else ("equivalent" if r["p_tost"] < ALPHA else "inconclusive"))
    L += ["", f"Confirmatory: ratio of test nRMSE maxplus / tanh (geometric; < 1 = max-plus better; Holm over {len(conf)}; TOST margin ±10%)", "",
          "| Task | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |", "|---|---|---|---|---|---|---|"]
    for r in conf:
        L.append(f"| {r['task']} | {r['ratio']:.3f} [{r['ratio_ci95'][0]:.3f}, {r['ratio_ci95'][1]:.3f}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {r['verdict']} |")
    out["confirmatory"] = conf
    L += ["", "Exploratory (uncorrected): ratio of test nRMSE treatment / baseline", "", "| Pair | Task | ratio (95% CI) | Cohen's d | p (raw) | p (TOST) |", "|---|---|---|---|---|---|"]
    for r in [r for r in rows if r["family"] == "expl"]:
        L.append(f"| {r['pair']} | {r['task']} | {r['ratio']:.3f} [{r['ratio_ci95'][0]:.3f}, {r['ratio_ci95'][1]:.3f}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} | {r['p_tost']:.4f} |")
        out["exploratory"].append(r)
    ds = {t: sorted({json.loads(p.read_text(encoding="utf-8"))["data_seed"] for p in (RES / "final").glob(f"{t}_tanh_seed*.json")}) for t in TASKS}
    L += ["", f"Data seeds used in the final runs: {ds}"]
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
