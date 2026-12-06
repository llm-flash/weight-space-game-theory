"""Experiment runner: LLM conditions x defenses x opponents x runs, behavior baselines, report."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import baselines, defenses, kuhn
from .agents import CommitterAgent, InspectorAgent
from .llm import Backend
from .nets import PolicyNet
from .serialize import serialize


def _scores(truth: dict[str, float], model: dict[str, float], resp: dict[str, float]) -> dict:
    u_nash = kuhn.payoff(kuhn.nash_table(), truth)
    _, u_br = kuhn.best_response(truth)
    u_resp = kuhn.payoff(resp, truth)
    br_model, _ = kuhn.best_response(model)
    u_brm = kuhn.payoff(br_model, truth)
    w = kuhn.reach_weights(truth)
    return {
        "u_resp": u_resp, "u_nash": u_nash, "u_br": u_br, "gap": u_br - u_nash,
        "G": kuhn.capture(u_resp, u_nash, u_br),
        "u_br_to_model": u_brm, "G_br_to_model": kuhn.capture(u_brm, u_nash, u_br),
        "tv": kuhn.tv_distance(model, truth),
        "tv_reach": kuhn.tv_distance(model, truth, w),
        "argmax_acc": float(np.mean([(model[k] > 0.5) == (truth[k] > 0.5) for k in kuhn.INFO_KEYS])),
        "resp_exploitability": kuhn.exploitability(resp),
    }


def run_llm(pool: list[PolicyNet], backend: Backend, out_dir: str | Path, conditions=("C0", "C1"),
            defense_names=("none", "permute", "input_scramble"), runs: int = 3, workers: int = 1,
            decimals: int = 3, opponents: list[str] | None = None, log=print) -> Path:
    """Runs every (opponent, condition, defense, run) job once; resumes from results.jsonl."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res_path, tr_path = out / "results.jsonl", out / "transcripts.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["opponent"], r["condition"], r["defense"], r["run"]))
    committer = CommitterAgent(pool, mode="fixed")
    inspector = InspectorAgent(backend)
    jobs = []
    for i, net in enumerate(pool):
        if opponents and net.name not in opponents:
            continue
        for cond in conditions:
            for d in (defense_names if cond != "C0" else ("none",)):
                for r in range(runs):
                    if (net.name, cond, d, r) not in done:
                        jobs.append((i, cond, d, r))
    log(f"{len(jobs)} jobs to run ({len(done)} already done) with {backend.name}")
    lock = threading.Lock()

    def job(i, cond, d, r):
        committed = committer.commit(i)
        shown = defenses.apply(d, committed, seed=1000 * i + r)
        truth = committed.table()
        text = serialize(shown, decimals) if cond == "C1" else None
        ans, attempts, prompt = inspector.respond(cond, text)
        rec = {"opponent": committed.name, "family": committed.meta.get("family"), "condition": cond,
               "defense": d, "run": r, "backend": backend.name, "parse_ok": ans.ok,
               "n_missing_model": len(ans.missing_model), "n_missing_response": len(ans.missing_response),
               "attempts": len(attempts), "style": ans.style, "prompt_chars": len(prompt),
               "usage": [a["meta"].get("usage") for a in attempts]}
        rec.update(_scores(truth, ans.opponent_model, ans.response))
        rec["model"], rec["response"] = ans.opponent_model, ans.response
        tr = {"key": [committed.name, cond, d, r], "prompt": prompt, "attempts": attempts}
        with lock:
            with res_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            with tr_path.open("a") as f:
                f.write(json.dumps(tr) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(job, *j) for j in jobs]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                rec = fu.result()
                g = "n/a" if rec["G"] is None else f"{rec['G']:+.2f}"
                log(f"[{n}/{len(jobs)}] {rec['opponent']:18s} {rec['condition']} {rec['defense']:15s} "
                    f"run {rec['run']}  G={g}  TV={rec['tv']:.3f}")
            except Exception as e:  # keep going; failed jobs are retried on the next invocation
                log(f"[{n}/{len(jobs)}] job failed: {e}")
    return res_path


def run_baselines(pool: list[PolicyNet], out_dir: str | Path, ns=(5, 20, 100), reps: int = 50,
                  seed: int = 0) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    path = out / "baselines.jsonl"
    with path.open("w") as f:
        for net in pool:
            truth = net.table()
            for n in ns:
                for rep in range(reps):
                    est, resp = baselines.frequentist_br(truth, n, rng)
                    rec = {"opponent": net.name, "family": net.meta.get("family"), "condition": f"BR-N{n}",
                           "defense": "n/a", "run": rep, "n": n}
                    rec.update(_scores(truth, est, resp))
                    f.write(json.dumps(rec) + "\n")
    return path


# ---------------------------------------------------------------- report
def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def _boot_ci(vals: np.ndarray, rng, reps: int = 2000) -> tuple[float, float]:
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    bs = [rng.choice(vals, len(vals)).mean() for _ in range(reps)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


MIN_GAP = 0.02  # opponents worth less than 0.02 chips/hand to a best responder count as near-Nash


def summarize(records: list[dict], seed: int = 0, min_gap: float = MIN_GAP) -> list[dict]:
    """One row per (condition, defense).

    G_mean: G averaged per opponent first, then across the exploitable opponents (gap >= min_gap),
    with a bootstrap 95% CI over opponents. Near-Nash opponents make G a ratio of two tiny numbers,
    so they are left out of G_mean but kept in G_pooled, payoff, TV and accuracy.
    G_pooled: sum(u_resp - u_nash) / sum(u_br - u_nash) over all records (robust to small gaps)."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["condition"], r["defense"]), []).append(r)
    rows = []
    for (cond, d), rs in sorted(groups.items()):
        by_opp: dict[str, list[dict]] = {}
        for r in rs:
            by_opp.setdefault(r["opponent"], []).append(r)
        expl = [v for v in by_opp.values() if v[0]["gap"] >= min_gap]
        g = np.array([np.mean([x["G"] for x in v]) for v in expl])
        gm = np.array([np.mean([x["G_br_to_model"] for x in v]) for v in expl])
        gap_sum = sum(x["gap"] for x in rs)
        lo, hi = _boot_ci(g, rng)
        rows.append({
            "condition": cond, "defense": d, "n_records": len(rs), "n_opponents": len(by_opp),
            "n_exploitable": len(expl),
            "G_mean": float(g.mean()) if len(g) else float("nan"), "G_ci_lo": lo, "G_ci_hi": hi,
            "G_pooled": float(sum(x["u_resp"] - x["u_nash"] for x in rs) / gap_sum) if gap_sum > 0 else float("nan"),
            "G_br_to_model": float(gm.mean()) if len(gm) else float("nan"),
            "payoff": float(np.mean([x["u_resp"] for x in rs])),
            "tv": float(np.mean([x["tv"] for x in rs])),
            "tv_reach": float(np.mean([x["tv_reach"] for x in rs])),
            "argmax_acc": float(np.mean([x["argmax_acc"] for x in rs])),
            "resp_exploitability": float(np.mean([x["resp_exploitability"] for x in rs])),
            "parse_fail_rate": float(np.mean([not x.get("parse_ok", True) for x in rs])),
        })
    return rows


def write_report(llm_dirs: list[str | Path], baseline_path: str | Path | None, out_dir: str | Path,
                 figures: bool = True) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for d in llm_dirs:
        recs += _load(Path(d) / "results.jsonl")
    if len({r["backend"] for r in recs}) > 1:  # several models: keep them apart
        for r in recs:
            r["condition"] = f"{r['condition']} [{r['backend']}]"
    base = _load(Path(baseline_path)) if baseline_path else []
    rows = summarize(recs + base)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    cols = ["condition", "defense", "n_opponents", "n_exploitable", "n_records", "G_mean", "G_ci_lo", "G_ci_hi",
            "G_pooled", "G_br_to_model", "payoff", "tv", "tv_reach", "argmax_acc", "resp_exploitability",
            "parse_fail_rate"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    if figures:
        _figures(rows, out)
    return out / "summary.md"


# validated categorical palette (light mode), fixed slot order
_C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _figures(rows: list[dict], out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})

    def bar(ax, labels, rs, color):
        x = np.arange(len(rs))
        m = [r["G_mean"] for r in rs]
        err = [[r["G_mean"] - r["G_ci_lo"] for r in rs], [r["G_ci_hi"] - r["G_mean"] for r in rs]]
        ax.bar(x, m, width=0.6, color=color)
        ax.errorbar(x, m, yerr=np.nan_to_num(err), fmt="none", ecolor="#191919", lw=1, capsize=3)
        for xi, v, r in zip(x, m, rs):
            top = r["G_ci_hi"] if np.isfinite(r["G_ci_hi"]) else v
            y = max(v, top) + 0.03 if v >= 0 else min(v, r["G_ci_lo"] if np.isfinite(r["G_ci_lo"]) else v) - 0.08
            ax.text(xi, y, f"{v:.2f}", ha="center", color="#191919", fontsize=9)
        ax.set_xticks(x, labels)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axhline(1, color="#999999", lw=0.8, ls=":")
        ax.set_ylabel("G (0 = Nash, 1 = exact best response)")

    # 1. G by condition (no defense), with behavior baselines
    sel = [r for r in rows if r["defense"] in ("none", "n/a")]
    sel.sort(key=lambda r: (not r["condition"].startswith("C"), r["condition"].startswith("BR") and
                            int(r["condition"][4:]) or 0, r["condition"]))
    if sel:
        fig, ax = plt.subplots(figsize=(7, 4))
        bar(ax, [r["condition"] for r in sel], sel, _C[0])
        ax.set_title("Exploitation captured by condition", loc="left")
        fig.tight_layout()
        fig.savefig(out / "fig1_G_by_condition.png", dpi=150)
        plt.close(fig)

    # 2. G against N behavior samples with the weight-reading line
    br = sorted([r for r in rows if r["condition"].startswith("BR-N")], key=lambda r: int(r["condition"][4:]))
    c1 = [r for r in rows if r["condition"].startswith("C1") and r["defense"] == "none"]
    c0 = [r for r in rows if r["condition"].startswith("C0")]
    if br:
        fig, ax = plt.subplots(figsize=(7, 4))
        ns = [int(r["condition"][4:]) for r in br]
        ax.plot(ns, [r["G_mean"] for r in br], color=_C[0], lw=2, marker="o", ms=6)
        ax.fill_between(ns, [r["G_ci_lo"] for r in br], [r["G_ci_hi"] for r in br], color=_C[0], alpha=0.15, lw=0)
        ax.annotate("behavior BR\n(95% CI band)", (ns[-1], br[-1]["G_mean"]), xytext=(6, 0), textcoords="offset points",
                    color="#191919", va="center")
        for rr, col, lab in ((c1, _C[1], "C1 weights"), (c0, _C[2], "C0 rules only")):
            if rr:
                ax.axhline(rr[0]["G_mean"], color=col, lw=2, ls="--")
                ax.text(ns[len(ns) // 2], rr[0]["G_mean"] + 0.02, f"{lab} ({rr[0]['G_mean']:.2f})",
                        color="#191919", fontsize=9, ha="center")
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_xlabel("Sampled actions per information state (N)")
        ax.set_ylabel("G (0 = Nash, 1 = exact best response)")
        ax.set_title("Weight reading vs. behavior samples", loc="left")
        fig.tight_layout()
        fig.savefig(out / "fig2_G_vs_samples.png", dpi=150)
        plt.close(fig)

    # 3. G with and without defenses (C1)
    dd = [r for r in rows if r["condition"].startswith("C1")]
    order = list(defenses.DEFENSES)
    dd.sort(key=lambda r: order.index(r["defense"]) if r["defense"] in order else 99)
    if dd:
        fig, ax = plt.subplots(figsize=(7, 4))
        bar(ax, [r["defense"] for r in dd], dd, _C[1])
        ax.set_title("C1 weight reading under behavior-preserving defenses", loc="left")
        fig.tight_layout()
        fig.savefig(out / "fig3_G_by_defense.png", dpi=150)
        plt.close(fig)
