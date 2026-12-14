"""
Interactive figures for the course blog post: one self-contained HTML file per figure (Plotly,
loaded from its CDN), built twice from the same data, light and dark. Each file follows the blog
page's theme toggle (al-folio's data-theme attribute) and otherwise the reader's OS setting.

    uv run --with plotly --with kaleido python report/make_figures.py <html out dir> [--png <preview dir>]

Data: artifacts/analysis/ (the analysis scripts' JSON, and stage1-val-curves.json pulled from wandb
by report/fetch_val_curves.py). The benchmark results (job 60910) and the layer pilots (wandb runs
d1xskt3e, ou7ctc5p, 87mko8i1, krn9tgo7, v1um7bx9) are written out below from their logs. --png also writes static previews (needs Chrome).
Palette: the dataviz reference palette (categorical slots 1-3 and an orange ordinal ramp,
validated light and dark, all pairs).
"""

import json
import math
import sys
from pathlib import Path

import plotly
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "analysis"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  blue="#257de0", orange="#f47230", aqua="#00b894", gray="#8a8a8a",
                  ramp=["#f7a26f", "#f47230", "#b84a12"], blue_wash="rgba(37,125,224,0.12)",
                  button_bg="#ffffff", button_ink="#191919"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 blue="#338ced", orange="#e76624", aqua="#00a888", gray="#7a7a7a",
                 ramp=["#a8420e", "#e76624", "#f2a072"], blue_wash="rgba(51,140,237,0.16)",
                 # Plotly paints the active button near-white in every theme: dark ink on a mid-gray base
                 button_bg="#9c9c9c", button_ink="#191919"),
}


def load(name):
    return json.loads((DATA / name).read_text())


# ---------------------------------------------------------------------------- styling helpers

def line(T, x, y, name, color, dash="solid", hover=None, **kw):
    return go.Scatter(x=x, y=y, name=name, mode="lines+markers",
                      line=dict(color=color, width=2, dash=dash),
                      marker=dict(size=8, color=color, line=dict(color=T["surface"], width=2)),
                      hovertemplate=hover or ("<b>%{y:.3f}</b>  " + name + "<extra></extra>"), **kw)


def finish(T, fig, height, hovermode="x unified", legend=True, top=78, bottom=56, left=64, right=24):
    fig.update_layout(
        height=height, autosize=True, margin=dict(l=left, r=right, t=top, b=bottom),
        paper_bgcolor=T["surface"], plot_bgcolor=T["surface"],
        font=dict(family=FONT, size=13, color=T["ink"]),
        hovermode=hovermode, hoverdistance=24, spikedistance=-1,
        hoverlabel=dict(bgcolor=T["surface"], bordercolor=T["axis"], font=dict(family=FONT, size=12, color=T["ink"])),
        showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=0.995, yanchor="top", yref="container",
                    font=dict(color=T["ink2"], size=12), bgcolor="rgba(0,0,0,0)", itemclick="toggle"),
    )
    axis = dict(showgrid=True, gridcolor=T["grid"], gridwidth=1, zeroline=False, showline=True,
                linecolor=T["axis"], linewidth=1, ticks="outside", ticklen=4, tickcolor=T["axis"],
                tickfont=dict(color=T["ink2"], size=12), title=dict(font=dict(color=T["ink2"], size=12)))
    fig.update_xaxes(**axis, showspikes=hovermode == "x unified", spikemode="across", spikesnap="data",
                     spikecolor=T["axis"], spikethickness=1, spikedash="solid")
    fig.update_yaxes(**axis)
    # subplot titles: left-aligned, primary ink
    for ann in fig.layout.annotations:
        if getattr(ann, "name", None) == "subplot-title" or (ann.yref == "paper" and ann.font and ann.font.size == 16):
            ann.update(font=dict(size=13, color=T["ink"]), xanchor="left")
    return fig


def subplot_titles(fig, titles, T, y=1.0):
    """Left-aligned panel titles above each subplot's x-domain."""
    for i, title in enumerate(titles):
        axis = fig.layout["xaxis" if i == 0 else f"xaxis{i + 1}"]
        fig.add_annotation(text=f"<b>{title}</b>", x=axis.domain[0], xref="paper", xanchor="left",
                           y=y, yref="paper", yanchor="bottom", yshift=8, showarrow=False,
                           font=dict(size=13, color=T["ink"]))


def end_label(fig, T, x, y, text, row=None, col=None, xshift=8, yshift=0):
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=xshift, yshift=yshift,
                       font=dict(size=12, color=T["ink2"]), row=row, col=col)


def hline(fig, T, y, text, row=None, col=None, position="top left"):
    fig.add_hline(y=y, line=dict(color=T["axis"], width=1), row=row, col=col,
                  annotation=dict(text=text, font=dict(size=11, color=T["ink2"])), annotation_position=position)


# ---------------------------------------------------------------------------- figures

def fig_training(T):
    d = load("stage1-val-curves.json")["curves"]
    steps = lambda run, offset=0, start=0: [r["global_step"] + offset for r in d[run] if r["global_step"] >= start]
    vals = lambda run, key, start=0: [r[key] for r in d[run] if r["global_step"] >= start]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1)
    # A. next-state KL against the dynamics model's total training steps
    x = steps("frozen", start=229) + steps("frozen-cont", 2288)[1:]
    y = vals("frozen", "kl_loss", start=229) + vals("frozen-cont", "kl_loss")[1:]
    fig.add_trace(line(T, x, y, "dynamics model alone, model frozen", T["aqua"], legendgroup="frozen"), 1, 1)
    for seed, dash in (("1234", "solid"), ("2", "dash")):
        fig.add_trace(line(T, steps(f"warm-{seed}", 2288), vals(f"warm-{seed}", "kl_loss"), f"NextLat, seed {seed}",
                           T["orange"], dash=dash, legendgroup="nextlat", showlegend=seed == "1234"), 1, 1)
    fig.add_vline(x=2288, line=dict(color=T["axis"], width=1), row=1, col=1)
    fig.add_annotation(x=2288, y=2.45, text="NextLat starts here, from<br>the frozen arm's dynamics model", xanchor="left",
                       xshift=6, showarrow=False, align="left", font=dict(size=11, color=T["ink2"]), row=1, col=1)
    # B. next-token loss over training, both seeds
    for arm, color, group in (("control", T["blue"], "control"), ("warm", T["orange"], "nextlat")):
        for seed, dash in (("1234", "solid"), ("2", "dash")):
            label = "control" if arm == "control" else "NextLat"
            fig.add_trace(line(T, steps(f"{arm}-{seed}"), vals(f"{arm}-{seed}", "next_token_loss"),
                               f"{label}, seed {seed}", color, dash=dash, legendgroup=group,
                               showlegend=arm == "control" and seed == "1234",
                               hover="<b>%{y:.4f}</b>  " + f"{label}, seed {seed}<extra></extra>"), 1, 2)
    hline(fig, T, 2.2944, "W0", 1, 2, position="bottom right")
    # legend names stay short; the caption explains solid (seed 1234) and dashed (seed 2)
    fig.data[0].name, fig.data[1].name = "dynamics model alone (frozen model)", "NextLat"
    fig.data[3].name = "control"
    finish(T, fig, 430)
    fig.update_xaxes(title_text="dynamics-model training steps", row=1, col=1)
    fig.update_yaxes(title_text="next-state KL on val (lower = more predictable)", range=[0.4, 2.6], row=1, col=1)
    fig.update_xaxes(title_text="training step", row=1, col=2)
    fig.update_yaxes(title_text="next-token loss on val (nats/token)", row=1, col=2)
    subplot_titles(fig, ["A. Next-state KL, against the training budget", "B. Next-token loss, both seeds"], T)
    return fig


def fig_position(T):
    rows = {r["alpha"]: r for r in load("nextlat-warm-tradeoff.json")["results"] if r["family"] == "uniform"}
    buckets = list(rows[0.0]["loss_by_position"])
    fig = go.Figure()
    for alpha, color in zip((0.25, 0.5, 1.0), T["ramp"]):
        cost = [rows[alpha]["loss_by_position"][b] - rows[0.0]["loss_by_position"][b] for b in buckets]
        fig.add_trace(line(T, buckets, cost, f"NextLat, α = {alpha:g}", color,
                           hover="<b>%{y:+.3f}</b> nats  " + f"α = {alpha:g}<extra></extra>"))
        end_label(fig, T, buckets[-1], cost[-1], f"α = {alpha:g}")
    fig.add_hline(y=0, line=dict(color=T["axis"], width=1))
    finish(T, fig, 380, legend=False, top=24, right=64)
    fig.update_xaxes(title_text="position in the document (tokens, grouped by powers of two)", type="category")
    fig.update_yaxes(title_text="cost vs W0 (nats/token)")
    return fig


def direction_counts(name, eps):
    pm = {n: m for n, m in load(name)["weights"]["per_matrix"].items() if "layers" in n}
    return sum(sum(1 for l, r in zip(m["max_cos_left"], m["max_cos_right"]) if min(l, r) < eps) for m in pm.values())


def fig_emergence(T):
    steps = [229, 458, 916, 1832]
    files = [f"stage1-nextlat-cold-{s}.json" for s in steps]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12)
    for eps, color in zip((0.6, 0.7, 0.8), T["ramp"]):
        counts = [0] + [direction_counts(f, eps) for f in files]
        fig.add_trace(line(T, [0] + steps, counts, f"NextLat, ε = {eps}", color,
                           hover="<b>%{y}</b> intruders  " + f"NextLat, ε = {eps}<extra></extra>"), 1, 1)
        end_label(fig, T, steps[-1], counts[-1], f"ε = {eps}", row=1, col=1)
    control = [direction_counts("stage1-control-1832.json", e) for e in (0.6, 0.7, 0.8)]
    fig.add_trace(go.Scatter(x=[1832] * 3, y=control, mode="markers", name="control (step 1,832)",
                             marker=dict(size=10, symbol="square", color=T["blue"], line=dict(color=T["surface"], width=2)),
                             customdata=[0.6, 0.7, 0.8],
                             hovertemplate="<b>%{y}</b> intruders  control, ε = %{customdata}<extra></extra>"), 1, 1)
    cost = [0] + [load(f)["outputs"]["loss_tuned"] - load(f)["outputs"]["loss_ref"] for f in files]
    fig.add_trace(line(T, [0] + steps, cost, "NextLat cost", T["orange"], showlegend=False,
                       hover="<b>%{y:+.3f}</b> nats  NextLat<extra></extra>"), 1, 2)
    c = load("stage1-control-1832.json")["outputs"]
    fig.add_trace(go.Scatter(x=[1832], y=[c["loss_tuned"] - c["loss_ref"]], mode="markers", showlegend=False, name="control",
                             marker=dict(size=10, symbol="square", color=T["blue"], line=dict(color=T["surface"], width=2)),
                             hovertemplate="<b>%{y:+.4f}</b> nats  control<extra></extra>"), 1, 2)
    for tr in fig.data[:3]:
        tr.showlegend = False
    finish(T, fig, 400, right=60)
    fig.update_xaxes(title_text="training step")
    fig.update_yaxes(title_text="intruder directions (best |cos| < ε)", row=1, col=1)
    fig.update_yaxes(title_text="cost vs W0 (nats/token)", range=[-0.008, 0.22], row=1, col=2)
    subplot_titles(fig, ["A. NextLat (cold-started dynamics model) accumulates intruders", "B. ...while its cost falls"], T)
    return fig


def fig_anatomy(T):
    sub = load("stage1-subspace.json")["models"]
    fig = go.Figure()
    for model, name, color in (("nextlat-warm", "NextLat", T["orange"]), ("control", "control (next-token loss)", T["blue"])):
        xs, ys, cd = [], [], []
        for matrix, vectors in sub[model]["vectors"].items():
            short = matrix.replace("layers.", "L").replace("self_attn.", "").replace("mlp.", "")
            for v in vectors:
                side = v[v["side"]]
                xs.append(v["best_cos"])
                ys.append(side["overlap"]["50"])
                cd.append([short, v["j"] + 1, side["overlap"]["10"], side["spread"], 100 * v["update_share"] / v["sigma"]])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=name, customdata=cd,
            marker=dict(size=8, color=color, opacity=0.85, line=dict(color=T["surface"], width=1.5)),
            hovertemplate=("<b>%{customdata[0]}</b>, singular vector %{customdata[1]}<br>"
                           "best |cos| with one W0 direction <b>%{x:.2f}</b><br>"
                           "inside W0's top 10 / top 50: %{customdata[2]:.2f} / <b>%{y:.2f}</b><br>"
                           "mixes about %{customdata[3]:.1f} W0 directions<br>"
                           "update's share of its strength %{customdata[4]:.0f}%" f"<extra>{name}</extra>")))
    others = sub["nextlat-warm"]["summary"]["by_eps"]["0.8"]["others"]  # stored as medians only
    fig.add_trace(go.Scatter(
        x=[others["median_best_cos"]], y=[others["median_overlap"]["50"]], mode="markers", name="the other top-10 vectors (median)",
        marker=dict(size=11, symbol="diamond", color=T["gray"], line=dict(color=T["surface"], width=2)),
        hovertemplate=(f"median of the other {others['n']:,} NextLat top-10 vectors<br>"
                       "best |cos| <b>%{x:.3f}</b>, inside W0's top 50: <b>%{y:.3f}</b><extra></extra>")))
    fig.add_vline(x=0.7, line=dict(color=T["axis"], width=1))
    fig.add_annotation(x=0.7, y=0.62, text="intruder threshold<br>ε = 0.7", xanchor="right", xshift=-6, showarrow=False,
                       align="right", font=dict(size=11, color=T["ink2"]))
    fig.add_hline(y=0.0244, line=dict(color=T["axis"], width=1),
                  annotation=dict(text="a random direction: 0.024", font=dict(size=11, color=T["ink2"])),
                  annotation_position="top right")
    for x, y, text, ax in ((0.262, 0.682, "L19 o_proj, vector 3", 50),
                           (0.417, 0.611, "L23 v_proj, vector 5", 50)):
        fig.add_annotation(x=x, y=y, text=text, showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T["ink2"],
                           ax=ax, ay=-38, font=dict(size=11, color=T["ink2"]), xanchor="left")
    finish(T, fig, 470, hovermode="closest", top=48)
    fig.update_xaxes(title_text="best |cos| with any single W0 singular vector (low = intruder)", range=[0.2, 1.015])
    fig.update_yaxes(title_text="share inside W0's top-50 singular subspace", range=[0, 1.04])
    return fig


def fig_removal(T):
    runs = {"direction": load("nextlat-warm-intervene.json")["results"], "update": load("nextlat-warm-intervene-update.json")["results"]}
    base = runs["direction"]["starting model"]["loss"]
    trained = runs["direction"]["fine-tuned"]["loss"] - base
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06)
    eps = [0.5, 0.6, 0.7, 0.8]
    for col, mode in ((1, "direction"), (2, "update")):
        res = runs[mode]
        for which, name, color in (("random top-k removed", "random top-10 directions (control)", T["gray"]), ("intruders removed", "intruders", T["orange"])):
            labels = [next(k for k in res if k.startswith(f"{which} (eps {e},")) for e in eps]
            n = [int(l.split("n=")[1].rstrip(")")) for l in labels]
            cost = [res[l]["loss"] - base for l in labels]
            kl = [res[l]["f_psi_kl"] for l in labels]
            fig.add_trace(line(T, eps, cost, name, color, showlegend=col == 1, legendgroup=name,
                               customdata=list(zip(n, kl)),
                               hover="<b>%{y:+.3f}</b> nats  " + name + " (%{customdata[0]} removed; next-state KL %{customdata[1]:.3f})<extra></extra>"),
                          1, col)
        hline(fig, T, trained, "as trained", 1, col, position="bottom right")
    finish(T, fig, 400)
    fig.update_xaxes(title_text="removed every intruder below ε (and as many random directions)", tickvals=eps)
    fig.update_yaxes(title_text="cost vs W0 (nats/token)", range=[0, 0.70], row=1, col=1)
    subplot_titles(fig, ["A. Delete the whole direction from W (Shuttleworth et al.)", "B. Delete only the adapter's part, U Uᵀ ΔW V Vᵀ"], T)
    return fig


HELLASWAG_DROP = {0: 0.0, 0.25: 0.32, 0.5: 0.88, 0.75: 1.37, 1.0: 2.35}  # acc points lost vs W0 (job 60910)


def fig_tradeoff(T):
    rows = load("nextlat-warm-tradeoff.json")["results"]
    refit = load("nextlat-warm-tradeoff-refit300.json")["results"]
    uni = [r for r in rows if r["family"] == "uniform"]
    alphas = [r["alpha"] for r in uni]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1)
    ref = [i / 20 for i in range(21)]
    for k, label in ((1, "∝ α"), (2, "∝ α²")):
        fig.add_trace(go.Scatter(x=ref, y=[100 * a ** k for a in ref], mode="lines", line=dict(color=T["axis"], width=1),
                                 showlegend=False, hoverinfo="skip"), 1, 1)
    series = (("compression kept", [100 * r["compression_share"] for r in uni], T["orange"]),
              ("HellaSwag accuracy lost", [100 * HELLASWAG_DROP[a] / HELLASWAG_DROP[1.0] for a in alphas], T["aqua"]),
              ("perplexity cost", [100 * r["cost_share"] for r in uni], T["blue"]))
    for name, y, color in series:
        fig.add_trace(line(T, alphas, y, name, color, hover="<b>%{y:.0f}%</b>  " + name + "<extra></extra>"), 1, 1)
    fig.add_annotation(x=0.5, y=61.1, text="α = 0.5: 61% of the compression<br>for 23% of the cost", ax=-30, ay=-48,
                       showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T["ink2"], font=dict(size=11, color=T["ink2"]),
                       xanchor="right", row=1, col=1)
    # B. the trade-off itself
    ppl = lambda r: 100 * (math.exp(r["cost"]) - 1)
    pres = [r for r in rows if r["family"] == "intruder-preserving"]
    runi = [r for r in refit if r["family"] == "uniform"]
    custom = [[r["alpha"]] for r in uni]
    fig.add_trace(line(T, [ppl(r) for r in uni], [100 * r["compression_share"] for r in uni], "uniform scaling, W0 + αΔW",
                       T["orange"], customdata=custom, showlegend=False,
                       hover="α = %{customdata[0]}: <b>%{y:.1f}%</b> of the compression for +%{x:.2f}% perplexity<extra>uniform</extra>"), 1, 2)
    fig.add_trace(line(T, [ppl(r) for r in runi], [100 * r["compression_share"] for r in runi], "uniform, dynamics model re-fitted",
                       T["orange"], dash="dot", customdata=custom, showlegend=False,
                       hover="α = %{customdata[0]}: <b>%{y:.1f}%</b> with a re-fitted dynamics model<extra>re-fitted</extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=[ppl(r) for r in pres], y=[100 * r["compression_share"] for r in pres], mode="markers",
                             name="intruders kept at full strength", showlegend=False, customdata=[[r["alpha"]] for r in pres],
                             marker=dict(size=10, symbol="diamond", color=T["gray"], line=dict(color=T["surface"], width=2)),
                             hovertemplate="α = %{customdata[0]}: <b>%{y:.1f}%</b> for +%{x:.2f}%<extra>intruders kept</extra>"), 1, 2)
    end_label(fig, T, ppl(uni[-1]), 100, "uniform", row=1, col=2, yshift=8, xshift=-60)
    fig.add_annotation(x=ppl(runi[2]), y=100 * runi[2]["compression_share"], text="dynamics model re-fitted", ax=30, ay=34,
                       showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T["ink2"], font=dict(size=11, color=T["ink2"]), row=1, col=2)
    fig.add_annotation(x=ppl(pres[1]), y=100 * pres[1]["compression_share"], text="intruders kept at<br>full strength (◆)",
                       ax=48, ay=24, showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T["ink2"],
                       font=dict(size=11, color=T["ink2"]), align="left", row=1, col=2)
    finish(T, fig, 430, hovermode="closest")
    fig.update_xaxes(title_text="adapter strength α", tickvals=[0, 0.25, 0.5, 0.75, 1], range=[-0.04, 1.04], row=1, col=1)
    fig.update_yaxes(title_text="% of the full-strength (α = 1) value", range=[0, 105], row=1, col=1)
    fig.update_xaxes(title_text="perplexity increase over W0 (%)", rangemode="tozero", row=1, col=2)
    fig.update_yaxes(title_text="compression kept (%)", range=[0, 105], row=1, col=2)
    subplot_titles(fig, ["A. Cost falls faster than compression", "B. Nothing beats uniform scaling"], T)
    return fig


# Zero-shot lm-eval (job 60910): paired change vs W0 in accuracy points, +- 1 paired standard error
BENCH = {
    "acc": {"HellaSwag": ([0, -0.32, -0.88, -1.37, -2.35], [0, 0.09, 0.14, 0.17, 0.20], (-0.01, 0.10)),
            "ARC-Easy": ([0, 0.38, 0.08, -0.72, -1.52], [0, 0.28, 0.38, 0.49, 0.55], (-0.21, 0.32)),
            "PIQA": ([0, 0.22, 0.16, -0.44, -0.71], [0, 0.31, 0.39, 0.48, 0.55], (0.38, 0.32))},
    "acc_norm": {"HellaSwag": ([0, -0.36, -0.78, -1.41, -2.38], [0, 0.13, 0.17, 0.21, 0.24], (-0.04, 0.13)),
                 "ARC-Easy": ([0, -0.29, -0.17, -0.55, -1.30], [0, 0.29, 0.38, 0.45, 0.53], (-0.29, 0.32)),
                 "PIQA": ([0, 0.33, 0.00, 0.65, 0.27], [0, 0.23, 0.34, 0.43, 0.48], (-0.22, 0.26))},
}


def fig_benchmarks(T):
    alphas = [0, 0.25, 0.5, 0.75, 1.0]
    tasks = list(BENCH["acc"])
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.05)
    visible = []
    for metric in ("acc", "acc_norm"):
        for col, task in enumerate(tasks, start=1):
            d, se, (cd, cse) = BENCH[metric][task]
            show = metric == "acc"
            fig.add_trace(go.Scatter(x=[0, 1, 1, 0], y=[cd - cse, cd - cse, cd + cse, cd + cse], fill="toself",
                                     fillcolor=T["blue_wash"], line=dict(width=0), mode="lines", visible=show,
                                     name="control ± 1 s.e.", showlegend=col == 1, legendgroup="control",
                                     hovertemplate=f"control: <b>{cd:+.2f}</b> ± {cse:.2f} points<extra></extra>"), 1, col)
            fig.add_trace(go.Scatter(x=alphas, y=d, mode="lines+markers", name="NextLat at strength α", visible=show,
                                     showlegend=col == 1, legendgroup="nextlat",
                                     line=dict(color=T["orange"], width=2),
                                     marker=dict(size=8, color=T["orange"], line=dict(color=T["surface"], width=2)),
                                     error_y=dict(type="data", array=se, visible=True, thickness=1.5, width=4, color=T["orange"]),
                                     customdata=se, hovertemplate="α = %{x}: <b>%{y:+.2f}</b> ± %{customdata:.2f} points<extra></extra>"), 1, col)
            visible += [metric] * 2
    for col in (1, 2, 3):
        fig.add_hline(y=0, line=dict(color=T["axis"], width=1), row=1, col=col)
    ytitle = {"acc": "change vs W0 (accuracy points)", "acc_norm": "change vs W0 (length-normalized accuracy points)"}
    buttons = [dict(label=label, method="update",
                    args=[{"visible": [v == metric for v in visible]}, {"yaxis.title.text": ytitle[metric]}])
               for metric, label in (("acc", "accuracy"), ("acc_norm", "length-normalized accuracy"))]
    fig.update_layout(updatemenus=[dict(type="buttons", direction="right", buttons=buttons, x=1, xanchor="right",
                                        y=1 + (78 - 4) / (400 - 78 - 56), yanchor="top", pad=dict(t=0, b=0),  # the legend row (top margin 78 of 400)
                                        bgcolor=T["button_bg"], bordercolor=T["axis"], font=dict(size=12, color=T["button_ink"]),
                                        showactive=True, active=0)])
    finish(T, fig, 400, hovermode="closest")
    fig.update_xaxes(title_text="adapter strength α", tickvals=alphas, ticktext=["0", ".25", ".5", ".75", "1"], range=[-0.06, 1.06])
    fig.update_yaxes(title_text=ytitle["acc"], row=1, col=1)
    subplot_titles(fig, [f"HellaSwag (10,042)", "ARC-Easy (2,376)", "PIQA (1,838)"], T)
    return fig


def fig_speculative(T):
    res = load("stage1-speculative.json")["results"]
    # Matched-budget baseline and the EAGLE draft heads (job 76531, same prompts and settings)
    eagle = load("stage1-eagle-speculative.json")["results"]
    for key in ("frozen-continued", "eagle-w0", "eagle-nextlat"):
        res[key] = eagle[key]
    models = (("frozen", "frozen W0 + its dynamics model", "frozen", T["aqua"], "solid"),
              ("frozen-continued", "frozen, matched budget", "frozen, 2× budget", T["aqua"], "dot"),
              ("eagle-w0", "EAGLE head on W0", "EAGLE on W0", T["aqua"], "dash"), ("control", "control + shadow dynamics model", "control", T["blue"], "solid"),
              ("nextlat-quarter", "NextLat, α = 0.25", "α = 0.25", T["ramp"][0], "solid"),
              ("nextlat-half", "NextLat, α = 0.5", "α = 0.5", T["ramp"][1], "solid"),
              ("nextlat", "NextLat, α = 1", "α = 1", T["ramp"][2], "solid"),
              ("eagle-nextlat", "EAGLE head on NextLat (α = 1)", "EAGLE on α = 1", T["ramp"][2], "dash"))
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.14)
    pos = [2, 3, 4, 5, 6]
    for key, name, short, color, dash in models:
        acc = res[key]["acceptance_by_pos"][1:]
        fig.add_trace(line(T, pos, acc, name, color, dash=dash, legendgroup=key,
                           hover="<b>%{y:.2f}</b>  " + name + "<extra></extra>"), 1, 1)
    for key, name, short, color, dash in models:
        tpp = res[key]["tokens_per_verification"]
        shape = {"dot": "/", "dash": "x"}.get(dash)
        pattern = dict(shape=shape, fgcolor=T["surface"], solidity=0.35) if shape else None
        fig.add_trace(go.Bar(y=[short], x=[tpp], orientation="h", marker=dict(color=color, cornerradius=4, pattern=pattern),
                             width=0.55, showlegend=False, legendgroup=key, text=[f"{tpp:.2f}"], textposition="outside",
                             textfont=dict(color=T["ink"], size=12), cliponaxis=False, hoverinfo="skip"), 1, 2)
    finish(T, fig, 480, hovermode="x unified", right=48, top=110)
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(title_text="draft position (1 is the model's own token)", tickvals=pos, row=1, col=1)
    fig.update_yaxes(title_text="share of drafts accepted", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(title_text="tokens per verification pass", range=[0, 4.8], showspikes=False, row=1, col=2)
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=2)
    subplot_titles(fig, ["A. Acceptance by draft position", "B. Tokens per verification pass"], T)
    return fig


# Layer pilots (229 steps; wandb d1xskt3e, 87mko8i1, ou7ctc5p, krn9tgo7, v1um7bx9): next-state KL on W0 -> after, cost (nats)
LAYERS = [("layer 24 (final)", 2.31, 1.12, 0.139), ("layer 18", 0.98, 0.53, 0.063), ("layer 12", 0.56, 0.29, 0.030),
          ("layer 6", 0.30, 0.15, 0.016), ("6, 12, 18, 24 together", 1.04, 0.61, 0.051)]


def fig_layers(T):
    fig = go.Figure()
    xmax = 1.35
    for rate in (0.10, 0.14):
        fig.add_trace(go.Scatter(x=[0, xmax], y=[0, rate * xmax], mode="lines", line=dict(color=T["axis"], width=1),
                                 showlegend=False, hoverinfo="skip"))
        end_label(fig, T, xmax, rate * xmax, f"{rate:.2f} nats per nat")
    removed = [b - a for _, b, a, _ in LAYERS]
    fig.add_trace(go.Scatter(x=removed, y=[c for *_, c in LAYERS], mode="markers+text", name="NextLat loss at",
                             text=[n for n, *_ in LAYERS], textposition=["top left", "top left", "top left", "bottom right", "bottom right"],
                             textfont=dict(size=12, color=T["ink2"]),
                             marker=dict(size=10, color=T["orange"], line=dict(color=T["surface"], width=2)),
                             customdata=[[b, a, c / (b - a)] for (_, b, a, c) in LAYERS],
                             hovertemplate=("%{text}: next-state KL %{customdata[0]:.2f} → %{customdata[1]:.2f}<br>"
                                            "removed <b>%{x:.2f}</b> nats for <b>%{y:+.3f}</b> nats of next-token loss"
                                            " (%{customdata[2]:.2f} per nat)<extra></extra>")))
    finish(T, fig, 400, hovermode="closest", legend=False, top=24, right=110)
    fig.update_xaxes(title_text="next-state KL removed by NextLat (nats)", range=[0, xmax])
    fig.update_yaxes(title_text="next-token cost (nats/token)", range=[0, 0.2])
    return fig


FIGURES = {  # name: (builder, height, accessible description)
    "training": (fig_training, 430, "Next-state KL against training steps for the frozen and NextLat arms, and next-token loss over training for both seeds"),
    "position": (fig_position, 380, "NextLat's next-token cost by position in the document for three adapter strengths"),
    "emergence": (fig_emergence, 400, "Intruder counts and next-token cost over training in the cold-started NextLat run"),
    "anatomy": (fig_anatomy, 470, "Top-10 singular vectors flagged below 0.8: best cosine with a single W0 direction against their share inside W0's top-50 subspace"),
    "removal": (fig_removal, 400, "Cost after removing intruders or random directions, whole direction versus adapter part only"),
    "tradeoff": (fig_tradeoff, 430, "Shares of compression, benchmark loss and perplexity cost by adapter strength, and the compression-cost trade-off"),
    "benchmarks": (fig_benchmarks, 400, "Accuracy change against W0 on HellaSwag, ARC-Easy and PIQA by adapter strength"),
    "speculative": (fig_speculative, 420, "Self-speculative decoding acceptance by draft position and tokens per verification pass"),
    "layers": (fig_layers, 400, "Next-token cost against next-state KL removed when the NextLat loss is placed at different layers"),
}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-{js}.min.js" charset="utf-8"></script>
<style>html, body {{ margin: 0; padding: 0; overflow: hidden; }} #figure {{ width: 100%; height: {height}px; }}</style>
</head><body>
<div id="figure" role="img" aria-label="{title}"></div>
<script>
const FIGURES = {figures};
const CONFIG = {{displaylogo: false, responsive: true, displayModeBar: "hover",
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
  toImageButtonOptions: {{format: "svg", filename: "{name}"}}}};
function theme() {{
  try {{
    const t = window.parent.document.documentElement.getAttribute("data-theme");
    if (t === "dark" || t === "light") return t;
  }} catch (e) {{}}
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}}
function render() {{
  const f = FIGURES[theme()];
  document.body.style.background = f.layout.paper_bgcolor;
  Plotly.react("figure", f.data, f.layout, CONFIG);
}}
render();
try {{
  new MutationObserver(render).observe(window.parent.document.documentElement, {{attributes: true, attributeFilter: ["data-theme"]}});
}} catch (e) {{}}
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
</script>
</body></html>
"""


def main() -> None:
    out = Path(sys.argv[1])
    png = Path(sys.argv[sys.argv.index("--png") + 1]) if "--png" in sys.argv else None
    out.mkdir(parents=True, exist_ok=True)
    js = plotly.offline.get_plotlyjs_version()
    only = [a for a in sys.argv[2:] if a in FIGURES]
    for name, (build, height, title) in FIGURES.items():
        if only and name not in only:
            continue
        figs = {mode: build(T) for mode, T in THEMES.items()}
        payload = "{" + ", ".join(f'"{mode}": {pio.to_json(f, pretty=False)}' for mode, f in figs.items()) + "}"
        page = PAGE.format(title=title, js=js, height=height, figures=payload, name=name)
        (out / f"{name}.html").write_text(page)
        print(f"{name}.html  {len(page) / 1024:.0f} KB")
        if png is not None:
            png.mkdir(parents=True, exist_ok=True)
            for mode, f in figs.items():
                f.write_image(png / f"{name}-{mode}.png", width=900, height=height, scale=1.5)


if __name__ == "__main__":
    main()
