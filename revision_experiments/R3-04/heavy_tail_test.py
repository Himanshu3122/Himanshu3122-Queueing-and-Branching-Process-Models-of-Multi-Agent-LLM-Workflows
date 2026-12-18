"""R3-04: heavy-tail test on MEASURED service times (Clauset, Shalizi and Newman 2009 style).

For each measured group (BurstGPT conversation-mode response times of ChatGPT and GPT-4, successful
requests; MAST step times of the seven framework/LLM groups), take the upper tail x >= x_min, with x_min
the 90th percentile, and compare by likelihood a power law (Pareto, MLE exponent) with a lognormal
truncated to the same tail (MLE). The truncated-lognormal MLE uses bounded L-BFGS-B from 12 starting points. Report the log-likelihood ratio R (positive favors lognormal) and Vuong's
normalized test statistic and two-sided P-value. Discreteness: BurstGPT and MAST times have 1 s
resolution, so values are jittered uniformly within their second (seed 0) before fitting.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R3-04/heavy_tail_test.py
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.datasets.burstgpt import load_burstgpt  # noqa: E402
from agentq.datasets.mast import load_mast, timed_traces  # noqa: E402


def tail_test(x: np.ndarray, q: float = 0.90) -> dict:
    xmin = float(np.quantile(x, q))
    t = x[x >= xmin]
    n = t.size
    alpha = 1.0 + n / np.sum(np.log(t / xmin))
    ll_pl = np.log(alpha - 1) - np.log(xmin) - alpha * np.log(t / xmin)

    def nll(theta):
        mu, ls = theta
        s = np.exp(ls)
        logpdf = stats.lognorm.logpdf(t, s=s, scale=np.exp(mu))
        logsf = stats.lognorm.logsf(xmin, s=s, scale=np.exp(mu))
        return -(logpdf - logsf).sum()

    lx = np.log(x)
    best = None
    for mu0 in (lx.mean(), np.log(xmin), np.log(xmin) - 2.0, np.log(t.max())):
        for s0 in (0.3, 1.0, 2.0):
            r = optimize.minimize(nll, [mu0, np.log(s0)], method="L-BFGS-B",
                                  bounds=[(np.log(xmin) - 15.0, np.log(t.max()) + 3.0), (np.log(0.02), np.log(10.0))])
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
    mu, s = best.x[0], np.exp(best.x[1])
    ll_ln = stats.lognorm.logpdf(t, s=s, scale=np.exp(mu)) - stats.lognorm.logsf(xmin, s=s, scale=np.exp(mu))
    d = ll_ln - ll_pl
    R = float(d.sum())
    z = float(R / (np.sqrt(n) * d.std()))
    p = float(2 * stats.norm.sf(abs(z)))
    return {"n_tail": int(n), "x_min": xmin, "alpha_powerlaw": float(alpha), "loglik_ratio_lognormal_minus_powerlaw": R,
            "vuong_z": z, "p_value": p, "favored": "lognormal" if R > 0 and p < 0.05 else ("power law" if R < 0 and p < 0.05 else "neither")}


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    out = {}
    bg = get_params("real_burstgpt")
    df = load_burstgpt(bg["files"]["part3_110d"])
    df = df[(df["log_type"] == "Conversation log") & (~df["failed"]) & (df["elapsed"] > 0)]
    for m in ("ChatGPT", "GPT-4"):
        x = df.loc[df["model"] == m, "elapsed"].to_numpy(float)
        x = x - 1 + rng.uniform(0, 1, x.size) + 1e-3  # whole seconds -> jitter within the second
        x = x[x > 0]
        out[f"BurstGPT {m} response time"] = tail_test(x)
        print(m, out[f"BurstGPT {m} response time"], flush=True)
    mp = get_params("real_mast")
    groups = defaultdict(list)
    for tr in timed_traces(load_mast(mp["mast_file"])):
        if tr.mas in mp["latency_frameworks"]:
            groups[f"{tr.mas}/{tr.llm}"].extend(tr.step_s)
    for g, v in sorted(groups.items()):
        x = np.array(v, float)
        x = x + rng.uniform(0, 1, x.size)  # 1 s timestamps
        out[f"MAST {g} step time"] = tail_test(x)
        print(g, out[f"MAST {g} step time"], flush=True)
    save(Path(__file__).parent / "out", "heavy_tail_test", out, {"tail_quantile": 0.90}, t0,
         ".venv/Scripts/python.exe ../R3-04/heavy_tail_test.py")


if __name__ == "__main__":
    main()
