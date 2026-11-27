"""Summaries, figures and LaTeX tables from the raw CSV files.

    python analysis/analyze.py

Reads   results/raw_times.csv, raw_dask_phases.csv, raw_dask_tasks.csv, memory.csv,
        dask_startup.csv, run_status.csv
Writes  results/summary.csv          median, quartiles, IQR, speedup, efficiency
        results/dask_summary.csv     median phase times, transfers, worker busy time
        results/memory_summary.csv   peak memory per configuration
        results/report_numbers.txt   numbers quoted in the report
        results/fig_*.png            figures
        results/tables/*.tex         tables included by the report

Only the measured runs are used (warm-ups are kept in the raw files but excluded).
Speedup S(p) = median sequential time / median time with p threads or workers;
efficiency E(p) = S(p) / p. Both use the medians of the same n.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

RES = Path(__file__).resolve().parent.parent / "results"
TAB = RES / "tables"
COLORS = {"blocked": "#555555", "blocked_omp": "#1f77b4", "dask": "#d62728"}
LABELS = {"blocked": "Sequential (blocked)", "blocked_omp": "OpenMP (threads)",
          "dask": "Dask (worker processes)"}
MB = 1e6


def q1(x):
    return x.quantile(0.25)


def q3(x):
    return x.quantile(0.75)


def load():
    t = pd.read_csv(RES / "raw_times.csv")
    t = t[t.phase == "measured"]
    ph = pd.read_csv(RES / "raw_dask_phases.csv")
    ph = ph[ph.phase == "measured"]
    tk = pd.read_csv(RES / "raw_dask_tasks.csv")
    tk = tk[tk.phase == "measured"]
    mem = pd.read_csv(RES / "memory.csv")
    st = pd.read_csv(RES / "dask_startup.csv")
    return t, ph, tk, mem, st


def summary(t):
    g = t.groupby(["experiment", "method", "n", "p", "q"], dropna=False)["time_s"]
    s = g.agg(runs="count", median="median", q1=q1, q3=q3, min="min", max="max").reset_index()
    s["iqr"] = s.q3 - s.q1
    s["iqr_pct"] = 100 * s.iqr / s["median"]
    seq = s[s.method == "blocked"].set_index("n")["median"]
    s["speedup"] = s.n.map(seq) / s["median"]
    s["efficiency"] = s.speedup / s.p
    s["gflops"] = 2 * s.n.astype(float) ** 3 / s["median"] / 1e9
    return s


def dask_summary(ph, tk):
    cols = ["split_s", "scatter_s", "compute_s", "gather_s", "assemble_s", "end_to_end_s",
            "transfer_bytes", "n_transfers"]
    d = ph.groupby(["experiment", "n", "workers", "q"])[cols].median().reset_index()
    # busy time of every worker in every run = sum of its task compute intervals
    busy = tk.groupby(["experiment", "n", "workers", "q", "rep", "worker"])["compute_s"].sum()
    per_run = busy.groupby(["experiment", "n", "workers", "q", "rep"]).agg(["sum", "max",
                                                                             "count"])
    per_run.columns = ["busy_sum_s", "busy_max_s", "busy_workers"]
    d = d.merge(per_run.groupby(["experiment", "n", "workers", "q"]).median().reset_index())
    # transfer_s of a task: time it waited for blocks from other workers (these waits
    # overlap with each other and with computation on other workers, so they are summed
    # only as an indicator, never added to the end-to-end time)
    tasks = tk.groupby(["experiment", "n", "workers", "q", "rep"]).agg(
        tasks=("compute_s", "count"), task_compute_median_s=("compute_s", "median"),
        task_transfer_sum_s=("transfer_s", "sum")).groupby(
        ["experiment", "n", "workers", "q"]).median()
    d = d.merge(tasks.reset_index())
    return d


def memory_summary(mem):
    rows = []
    for (exp, method, n, p, q), g in mem.groupby(["experiment", "method", "n", "p", "q"],
                                                 dropna=False):
        workers = g[g.process.str.startswith("worker")]
        client = g[g.process.isin(["client", "process"])]
        rows.append({
            "experiment": exp, "method": method, "n": n, "p": p, "q": q,
            "matrix_MB": g.matrix_bytes.iloc[0] / MB,
            "client_or_process_peak_MB": client.peak_wset_bytes.sum() / MB,
            "worker_peak_max_MB": workers.peak_wset_bytes.max() / MB if len(workers) else np.nan,
            "worker_peak_sum_MB": workers.peak_wset_bytes.sum() / MB if len(workers) else np.nan,
            "worker_idle_mean_MB": workers.idle_wset_bytes.mean() / MB if len(workers) else np.nan,
            "total_peak_MB": g.peak_wset_bytes.sum() / MB,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def fig_times(s):
    strong = s[s.experiment == "strong"]
    sizes = sorted(strong.n.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.2))
    for ax, n in zip(np.atleast_1d(axes), sizes):
        d = strong[strong.n == n]
        seq = d[d.method == "blocked"]["median"].iloc[0]
        ax.axhline(seq, color=COLORS["blocked"], ls="--", lw=1, label=LABELS["blocked"])
        for m in ("blocked_omp", "dask"):
            e = d[d.method == m].sort_values("p")
            ax.errorbar(e.p, e["median"], yerr=[e["median"] - e.q1, e.q3 - e["median"]],
                        marker="o", ms=4, capsize=2, color=COLORS[m], label=LABELS[m])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="y", which="minor", labelsize=6)
        ax.set_title(f"n = {n}")
        ax.set_xlabel("threads / workers")
        ax.grid(alpha=0.3, which="both")
    np.atleast_1d(axes)[0].set_ylabel("median time (s), log scale")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "fig_times.png", dpi=160)
    plt.close(fig)


def fig_speedup(s):
    strong = s[(s.experiment == "strong") & (s.method != "blocked")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    ps = [1, 2, 4, 8, 16]
    for ax, m in zip(axes, ("blocked_omp", "dask")):
        ax.plot(ps, ps, color="k", lw=0.8, ls=":", label="ideal S(p) = p")
        for i, n in enumerate(sorted(strong.n.unique())):
            e = strong[(strong.method == m) & (strong.n == n)].sort_values("p")
            ax.plot(e.p, e.speedup, marker="o", ms=4, label=f"n = {n}",
                    color=plt.cm.viridis(i / 4))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
        ax.set_title(LABELS[m])
        ax.set_xlabel("threads / workers p")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("speedup vs sequential kernel")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "fig_speedup.png", dpi=160)
    plt.close(fig)


def fig_phases(d):
    strong = d[d.experiment == "strong"]
    sizes = sorted(strong.n.unique())
    phases = ["split_s", "scatter_s", "compute_s", "gather_s", "assemble_s"]
    names = ["split", "scatter (client to workers)", "compute (tasks + worker transfers)",
             "gather (workers to client)", "assemble"]
    colors = ["#bbbbbb", "#ff7f0e", "#d62728", "#2ca02c", "#888888"]
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.3))
    for ax, n in zip(np.atleast_1d(axes), sizes):
        e = strong[strong.n == n].sort_values("workers")
        e_tot = e[phases].sum(axis=1)
        bottom = np.zeros(len(e))
        x = np.arange(len(e))
        for ph, nm, c in zip(phases, names, colors):
            frac = 100 * e[ph].to_numpy() / e_tot.to_numpy()
            ax.bar(x, frac, bottom=bottom, color=c, label=nm, width=0.7)
            bottom += frac
        ax.set_xticks(x, e.workers.astype(str))
        ax.set_title(f"n = {n}")
        ax.set_xlabel("workers")
        ax.set_ylim(0, 100)
    np.atleast_1d(axes)[0].set_ylabel("% of end-to-end time (medians)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(RES / "fig_phases.png", dpi=160)
    plt.close(fig)


def fig_memory(ms):
    strong = ms[ms.experiment == "strong"]
    sizes = sorted(strong.n.unique())
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, n in enumerate(sizes):
        c = plt.cm.viridis(i / 4)
        e = strong[(strong.method == "dask") & (strong.n == n)].sort_values("p")
        ax.plot(e.p, e.total_peak_MB, marker="o", ms=4, color=c, label=f"Dask, n = {n}")
        o = strong[(strong.method == "blocked_omp") & (strong.n == n)].sort_values("p")
        ax.plot(o.p, o.total_peak_MB, marker="s", ms=3, ls="--", color=c, alpha=0.7)
    ax.plot([], [], "k--s", ms=3, label="OpenMP (same colours)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("workers / threads")
    ax.set_ylabel("sum of peak working sets (MB)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "fig_memory.png", dpi=160)
    plt.close(fig)


def fig_grain(s, d):
    g = s[(s.experiment == "grain")].sort_values("q")
    dg = d[d.experiment == "grain"].sort_values("q")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar(g.q, g["median"], yerr=[g["median"] - g.q1, g.q3 - g["median"]],
                marker="o", capsize=3, color=COLORS["dask"], label="end-to-end time")
    ax.set_xscale("log", base=2)
    ax.set_xticks(g.q, [f"{int(q)}x{int(q)}\n({int(q*q)} tasks)" for q in g.q])
    ax.set_xlabel("block grid q x q")
    ax.set_ylabel("median end-to-end time (s)")
    ax2 = ax.twinx()
    ax2.plot(dg.q, dg.transfer_bytes / MB, marker="s", ls="--", color="#2ca02c",
             label="worker-to-worker transfer")
    ax2.set_ylabel("transferred between workers (MB)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center")
    ax.set_title("n = 4000, 8 workers", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "fig_grain.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ tables

def fmt(x):
    return f"{x:.3g}" if x < 10 else f"{x:.1f}"


def write_tables(s, d, ms, st):
    TAB.mkdir(exist_ok=True)
    strong = s[s.experiment == "strong"]
    sizes = sorted(strong.n.unique())
    lines = [r"\begin{tabular}{ll" + "r" * len(sizes) + "}", r"\hline",
             "Method & $p$ & " + " & ".join(f"$n={n}$" for n in sizes) + r" \\", r"\hline"]
    order = [("blocked", 1)] + [("blocked_omp", p) for p in (1, 2, 4, 8, 16)] + \
            [("dask", p) for p in (1, 2, 4, 8, 16)]
    for m, p in order:
        cells = []
        for n in sizes:
            r = strong[(strong.method == m) & (strong.p == p) & (strong.n == n)]
            cells.append(f"{fmt(r['median'].iloc[0])} ({r.iqr_pct.iloc[0]:.0f}\\%)"
                         if len(r) else "--")
        label = {"blocked": "Sequential", "blocked_omp": "OpenMP", "dask": "Dask"}[m]
        lines.append(f"{label} & {p} & " + " & ".join(cells) + r" \\")
        if (m, p) in (("blocked", 1), ("blocked_omp", 16)):
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    (TAB / "times.tex").write_text("\n".join(lines) + "\n")

    big = max(sizes)
    lines = [r"\begin{tabular}{rrrrrrrr}", r"\hline",
             r"Workers & Speedup & Eff. & Scatter & Compute & Gather & Moved & Task time \\",
             r" & & & (s) & (s) & (s) & (MB) & (s) \\", r"\hline"]
    for w in (1, 2, 4, 8, 16):
        r = d[(d.experiment == "strong") & (d.n == big) & (d.workers == w)]
        sr = strong[(strong.method == "dask") & (strong.n == big) & (strong.p == w)]
        if not len(r):
            continue
        r, sr = r.iloc[0], sr.iloc[0]
        lines.append(f"{w} & {sr.speedup:.2f} & {sr.efficiency:.2f} & {r.scatter_s:.2f} & "
                     f"{r.compute_s:.2f} & {r.gather_s:.2f} & {r.transfer_bytes / MB:.0f} & "
                     f"{r.task_compute_median_s:.2f}" + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (TAB / "dask_breakdown.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{rlrrrr}", r"\hline",
             r"$n$ & Configuration & Matrices & Largest process & All processes & Idle worker \\",
             r" & & (MB) & (MB) & (MB) & (MB) \\", r"\hline"]
    for n in sizes:
        e = ms[(ms.experiment == "strong") & (ms.n == n)]
        for m, p in (("blocked_omp", 8), ("dask", 1), ("dask", 8), ("dask", 16)):
            r = e[(e.method == m) & (e.p == p)]
            if not len(r):
                continue
            r = r.iloc[0]
            largest = max(r.client_or_process_peak_MB,
                          0 if np.isnan(r.worker_peak_max_MB) else r.worker_peak_max_MB)
            idle = "--" if np.isnan(r.worker_idle_mean_MB) else f"{r.worker_idle_mean_MB:.0f}"
            name = "OpenMP, 8 threads" if m == "blocked_omp" else f"Dask, {p} worker" + ("s" if p > 1 else "")
            lines.append(f"{n} & {name} & {r.matrix_MB:.0f} & {largest:.0f} & "
                         f"{r.total_peak_MB:.0f} & {idle}" + r" \\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}"]
    (TAB / "memory.tex").write_text("\n".join(lines) + "\n")


def report_numbers(s, d, ms, st, status):
    out = []
    strong = s[s.experiment == "strong"]
    out.append("status counts: " + status.status.value_counts().to_dict().__repr__())
    out.append(f"measured runs per configuration: {sorted(s.runs.unique())}")
    out.append(f"max IQR/median: {s.iqr_pct.max():.1f} % "
               f"({s.loc[s.iqr_pct.idxmax(), ['method', 'n', 'p', 'q']].to_dict()})")
    out.append(f"median IQR/median: {s.iqr_pct.median():.1f} %")
    out.append(f"dask start-up: median {st.startup_s.median():.2f} s, "
               f"range {st.startup_s.min():.2f}-{st.startup_s.max():.2f} s")
    for n in sorted(strong.n.unique()):
        e = strong[strong.n == n].set_index(["method", "p"])
        out.append(f"\nn = {n}: sequential {e.loc[('blocked', 1), 'median']:.4f} s")
        for m in ("blocked_omp", "dask"):
            for p in (1, 2, 4, 8, 16):
                r = e.loc[(m, p)]
                out.append(f"  {m:<12} p={p:<2} median {r['median']:.4f} s  IQR "
                           f"{r.iqr_pct:.1f}%  S={r.speedup:.2f}  E={r.efficiency:.2f}")
        dd = d[(d.experiment == "strong") & (d.n == n)].sort_values("workers")
        for _, r in dd.iterrows():
            ov = r.end_to_end_s - r.compute_s
            out.append(f"  dask w={int(r.workers):<2} phases: split {r.split_s:.3f} scatter "
                       f"{r.scatter_s:.3f} compute {r.compute_s:.3f} gather {r.gather_s:.3f} "
                       f"assemble {r.assemble_s:.3f}; non-compute {ov:.3f} s "
                       f"({100 * ov / r.end_to_end_s:.0f}%); transfer "
                       f"{r.transfer_bytes / MB:.0f} MB in {r.n_transfers:.0f} transfers; "
                       f"busy sum {r.busy_sum_s:.3f} s, busy max {r.busy_max_s:.3f} s, "
                       f"busy workers {r.busy_workers:.0f}, tasks {r.tasks:.0f}, median task compute "
                       f"{r.task_compute_median_s:.3f} s, task transfer sum "
                       f"{r.task_transfer_sum_s:.3f} s, compute phase - busy max "
                       f"{r.compute_s - r.busy_max_s:.3f} s")
    out.append("\ngranularity (n=4000, 8 workers):")
    for _, r in d[d.experiment == "grain"].sort_values("q").iterrows():
        sr = s[(s.experiment == "grain") & (s.q == r.q)].iloc[0]
        out.append(f"  q={int(r.q):<2} median {sr['median']:.3f} s IQR {sr.iqr_pct:.1f}% "
                   f"compute {r.compute_s:.3f} transfer {r.transfer_bytes / MB:.0f} MB, "
                   f"busy max {r.busy_max_s:.3f}, busy sum {r.busy_sum_s:.3f}, "
                   f"busy workers {r.busy_workers:.0f}")
    out.append("\nmemory (MB):")
    out.append(ms.round(1).to_string(index=False))
    (RES / "report_numbers.txt").write_text("\n".join(out) + "\n")


def main():
    t, ph, tk, mem, st = load()
    status = pd.read_csv(RES / "run_status.csv")
    s = summary(t)
    d = dask_summary(ph, tk)
    ms = memory_summary(mem)
    s.to_csv(RES / "summary.csv", index=False)
    d.to_csv(RES / "dask_summary.csv", index=False)
    ms.to_csv(RES / "memory_summary.csv", index=False)
    # every measured run of a given n must give the same checksum
    chk = t.groupby("n")["checksum"].nunique()
    assert (chk == 1).all(), f"different checksums: {chk}"
    fig_times(s)
    fig_speedup(s)
    fig_phases(d)
    fig_memory(ms)
    fig_grain(s, d)
    write_tables(s, d, ms, st)
    report_numbers(s, d, ms, st, status)
    print((RES / "report_numbers.txt").read_text())


if __name__ == "__main__":
    main()
