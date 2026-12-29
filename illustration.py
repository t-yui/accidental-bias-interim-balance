#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd

N = 100
BLOCK_SIZES = (2, 4, 10, 20, 50, 100)
OUTDIR = Path(__file__).resolve().parent


def ell(n):
    k = np.arange(1, n + 1)
    theta = (2 * k - 1) * np.pi / (2 * n + 1)
    return 1.0 / (4 * np.sin(theta / 2) ** 2)


def h_n(gam, n):
    k = np.arange(1, n + 1)
    c = np.minimum(gam, np.maximum(0, n - (n - k) * gam))
    return (c * ell(n)).sum()


def gamma_star(n, beta):
    if h_n(1.0, n) <= n * beta:
        return 1.0
    lo, hi = 1.0, 2.0
    while h_n(hi, n) > n * beta:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if h_n(mid, n) > n * beta:
            lo = mid
        else:
            hi = mid
    return hi


def block_moment_matrix(n, size):
    m = np.zeros((n, n))
    for start in range(0, n, size):
        b = slice(start, start + size)
        m[b, b] = -1 / (size - 1)
    np.fill_diagonal(m, 1.0)
    return m


def average_interim_imbalance(m):
    u = np.tril(np.ones_like(m))
    return float(np.trace(u @ m @ u.T)) / m.shape[0]


def compute():
    rows = []
    for size in BLOCK_SIZES:
        m = block_moment_matrix(N, size)
        lam = float(np.linalg.eigvalsh(m)[-1])
        beta = average_interim_imbalance(m)
        bound = gamma_star(N, beta)
        rows.append(
            dict(
                block_size=size,
                lam=lam,
                beta=beta,
                bound=bound,
                # minimum over all designs, available for 1/2 <= beta <= 5/6
                exact_min=(
                    3 - 2 * beta if 0.5 - 1e-9 <= beta <= 5 / 6 + 1e-9 else np.nan
                ),
            )
        )
    return pd.DataFrame(rows)


def coordinates(xs, ys):
    return " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(xs, ys))


def write_figure(res, path):
    grid = np.logspace(np.log10(0.5), np.log10(30), 81)
    bound = [gamma_star(N, b) for b in grid]
    exact = np.linspace(0.5, 5 / 6, 21)
    labels = "\n".join(
        f"\\node[anchor=south west, font=\\scriptsize, inner sep=1.5pt] "
        f"at (axis cs:{r['beta']:.4f},{r['lam']:.4f}) "
        f"{{$L = {int(r['block_size'])}$}};"
        for _, r in res.iterrows()
    )
    lines = [
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "    width=9cm, height=6.5cm,",
        "    xmode=log, log basis x=10,",
        "    xmin=0.42, xmax=32, ymin=0.95, ymax=2.15,",
        "    xtick={0.5,1,2,5,10,20},",
        "    xticklabels={0.5,1,2,5,10,20},",
        "    minor xtick={},",
        "    ytick={1,1.2,1.4,1.6,1.8,2},",
        "    yticklabel style={/pgf/number format/fixed,"
        " /pgf/number format/precision=1, /pgf/number format/fixed zerofill},",
        "    axis x line*=bottom, axis y line*=left, tick align=outside,",
        "    tick label style={font=\\footnotesize},",
        "    label style={font=\\small},",
        "    xlabel={Average interim imbalance, $\\beta$},",
        "    ylabel={Maximum vulnerability, $\\lambda_{\\max}(M)$},",
        "    legend style={draw=none, fill=none, font=\\footnotesize,"
        " at={(0.98,0.98)}, anchor=north east, cells={anchor=west}},",
        "]",
        "\\addplot[black, dashed, thick] coordinates {"
        f"{coordinates(grid, bound)}}};",
        "\\addlegendentry{Lower bound $\\gamma_{100}^*(\\beta)$}",
        "\\addplot[black, thick] coordinates {"
        f"{coordinates(exact, 3 - 2 * exact)}}};",
        "\\addlegendentry{Minimum $3 - 2\\beta$}",
        "\\addplot[only marks, mark=*, mark size=1.8pt, black] coordinates {"
        f"{coordinates(res['beta'], res['lam'])}}};",
        "\\addlegendentry{Permuted blocks}",
        labels,
        "\\end{axis}",
        "\\end{tikzpicture}",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    res = compute()
    print(res.round(4).to_string(index=False))
    res.to_csv(OUTDIR / "results.csv", index=False)
    write_figure(res, OUTDIR / "figure1.tex")


if __name__ == "__main__":
    main()
