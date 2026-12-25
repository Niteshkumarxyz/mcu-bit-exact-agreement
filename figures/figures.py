"""Draws Figures 1 to 8 of the paper from results/ (run host/ and boards/ first).  usage: python3 figures/figures.py [1 2 ...]"""
import json, os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); C = ROOT + "/results/"; OUT = ROOT + "/figures/"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titlelocation": "left", "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": .6, "patch.linewidth": .6, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "mathtext.fontset": "stix", "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
def letter(ax, s, dx=-.18, dy=1.02): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")
MK = ["ic", "kws", "vww", "ad"]; NAME = {"ic": "IC", "kws": "KWS", "vww": "VWW", "ad": "AD"}; B, R, G, V = "#0072B2", "#D55E00", "#009E73", "#7F3C8D"

def fig1():
    """The three ways of sharing a network; a drawing without data."""
    N1, N2, L1, L2 = B, R, "#CFE3F1", "#F7DCCB"; fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.1), gridspec_kw=dict(width_ratios=[1, 1.02, 1.62], left=.005, right=.995, bottom=.01, top=.9, wspace=.05))
    def box(ax, x, y, w, h, fc, ec, t, fs=7.5, ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.09", fc=fc, ec=ec, lw=.9, ls=ls)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
    def arr(ax, a, b, c="0.2", st="-|>", lw=.9): ax.add_patch(FancyArrowPatch(a, b, arrowstyle=st, mutation_scale=7, lw=lw, color=c, shrinkA=0, shrinkB=0))
    ax = axs[0]; ax.set_xlim(0, 6); ax.set_ylim(0, 4)
    for x0, nm, c, l, ops in ((.1, "node 1", N1, L1, ("$f_1$", "$f_2$", "$f_3$")), (3.45, "node 2", N2, L2, ("$f_4$", "$f_5$", "$f_6$"))):
        ax.add_patch(FancyBboxPatch((x0, 1.35), 2.45, 1.75, boxstyle="round,pad=0,rounding_size=.12", fc="white", ec=c, lw=1.1)); ax.text(x0 + 1.22, 3.33, nm, ha="center", color=c, fontsize=7.5)
        for i, o in enumerate(ops): box(ax, x0 + .17 + .74 * i, 1.85, .62, .75, l, c, o)
    arr(ax, (2.55, 2.22), (3.45, 2.22), lw=1.3); ax.text(3, .92, "tensor and its digest", ha="center", va="center", fontsize=7); ax.plot([3, 3], [1.12, 2.1], color="0.55", lw=.5); ax.text(3, .25, "no operator is computed twice", ha="center", fontsize=7, color="0.35")
    ax = axs[1]; ax.set_xlim(0, 6.2); ax.set_ylim(0, 4)
    for x0 in (.55, 4.3):
        for r in range(6): ax.add_patch(Rectangle((x0, 1.05 + .36 * (5 - r)), 1.35, .36, fc=L1 if r < 2 else L2, ec=N1 if r < 2 else N2, lw=.7))
    ax.text(1.22, 3.42, "rows of $f_k$", ha="center", fontsize=7.5); ax.text(4.97, 3.42, "whole tensor", ha="center", fontsize=7.5); arr(ax, (1.98, 2.85), (4.2, 2.85), N1, "<|-|>", 1.1); arr(ax, (1.98, 1.77), (4.2, 1.77), N2, "<|-|>", 1.1)
    ax.text(3.09, 2.98, "node 1", ha="center", va="bottom", color=N1, fontsize=7.5); ax.text(3.09, 1.64, "node 2", ha="center", va="top", color=N2, fontsize=7.5); ax.text(3.09, 2.31, "exchange", ha="center", va="center", fontsize=7); ax.text(3.1, .25, "both nodes then hold equal tensors", ha="center", fontsize=7, color="0.35")
    ax = axs[2]; ax.set_xlim(-1.15, 9.95); ax.set_ylim(0, 4); segs = [(0, "segment 1"), (2.45, "segment 2"), (4.9, "segment 2"), (7.35, "segment 3")]
    for y, nm, c, l in ((2.45, "node 1", N1, L1), (1.15, "node 2", N2, L2)):
        ax.text(-.14, y + .34, nm, ha="right", va="center", color=c, fontsize=7.5)
        for i, (x, t) in enumerate(segs): box(ax, x, y, 2, .68, l if i != 2 else "white", c, t, 7, "-" if i != 2 else (0, (3, 1.5)))
    for i, (x, t) in enumerate(segs): arr(ax, (x + 2.22, 1.83), (x + 2.22, 2.45), "0.2", "<|-|>"); ax.text(x + 2.22, 3.36, "=" if i != 1 else "$\\neq$", ha="center", va="center", fontsize=8, color="black" if i != 1 else "#B00020", fontweight="bold")
    ax.text(-.14, 3.36, "digests", ha="right", va="center", fontsize=7); ax.add_patch(Polygon([[3.62, 1.02], [3.42, .66], [3.56, .68], [3.46, .38], [3.76, .76], [3.62, .74], [3.76, 1.02]], fc="#B00020", ec="none")); ax.text(3.9, .62, "fault", va="center", fontsize=7, color="#B00020"); ax.text(5.9, .62, "repeated from the checkpoint", va="center", fontsize=7, color="0.35"); ax.plot([5.9, 5.9], [.78, 1.1], color="0.55", lw=.5)
    for i, (a, t) in enumerate(zip(axs, ("Split between operators", "Rows shared inside an operator", "Replication with digests"))): a.axis("off"); a.text(0, 1.015, "abc"[i], transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom"); a.text(.055 if i < 2 else .036, 1.02, t, transform=a.transAxes, fontsize=8, va="bottom")
    return fig
def fig2():
    """a: offsets of Proposition 1.  b: differing values per input at each operator, observed against Eq. (3)."""
    sys.path.insert(0, ROOT + "/host"); from common import lam; SP = json.load(open(C + "spec.json")); RC = dict(D=B, S=R, U=G, T=V); off = {"D": (-.5, .5), "S": (0, 0), "U": (-.5, -.5), "T": (0, 1)}
    fig = plt.figure(figsize=(7.0, 2.75), layout="constrained"); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=.08)
    for row, lab in enumerate(("tie above zero ($t_j>0$)", "tie below zero ($t_j<0$)")):
        ax = fig.add_subplot(gs[row, 0]); ax.set_xlim(-2.15, 2.15); ax.set_ylim(-.75, 3.8)
        for q, (r, o) in enumerate(off.items()): y = 3 - q; d = o[row]; ax.plot([-2, d, d, 2], [y, y, y + .55, y + .55], color=RC[r], lw=1.3); ax.text(-2.08, y + .02, r, color=RC[r], ha="right", va="center", fontweight="bold"); ax.text(2.06, y + .55, "$j+1$", va="center", fontsize=7); ax.text(-1.95, y + .1, "$j$", va="bottom", fontsize=7)
        a, b = sorted((off["D"][row], off["S"][row])); ax.axvspan(a, b, color="#BDBDBD", alpha=.45, lw=0, zorder=0); ax.axvline(0, color="0.45", lw=.7, ls=(0, (3, 2)), zorder=0); ax.set_yticks([]); ax.set_xticks([-2, -1, -.5, 0, .5, 1, 2]); ax.spines["left"].set_visible(False); ax.set_title(lab, pad=2)
        if row == 0: ax.set_xticklabels([]); letter(ax, "a", -.07, 1.04); ax.text(.12, -.28, "shaded: D and S differ", fontsize=7, va="center")
        else: ax.set_xlabel("exact scaled product relative to the tie, $v-t_j$")
    ax = fig.add_subplot(gs[:, 1])
    for m, mk, c in zip(MK, "os^D", (B, R, G, V)):
        e = np.load(C + f"splits_{m}.npz"); q = [(lam(e, k, r).mean(), e["iso"][:, k].mean()) for k, r in enumerate(SP[m]) if "mult" in r]; ax.plot(*zip(*q), mk, ms=4, mfc="none", mec=c, mew=.9, label=NAME[m])
    lim = (3e-3, 400); ax.plot(lim, lim, color="0.4", lw=.7, zorder=0); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); t = [.01, .1, 1, 10, 100]; ax.set_xticks(t, ["0.01", "0.1", "1", "10", "100"]); ax.set_yticks(t, ["0.01", "0.1", "1", "10", "100"]); ax.minorticks_off()
    ax.set_xlabel("predicted differing values per input, $\\lambda$"); ax.set_ylabel("observed differing values per input"); ax.legend(loc="upper left", handletextpad=.3, borderaxespad=.3); letter(ax, "b", -.2, 1.01); return fig
def fig3():
    """Inputs whose output belongs to neither class when the network is cut between classes D and S."""
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.95), layout="constrained", sharey=True, gridspec_kw=dict(width_ratios=[15, 12, 30, 9]))
    for ax, m in zip(axs, MK):
        e = np.load(C + f"splits_{m}.npz"); pd, ps = e["pd"].astype(int), e["ps"].astype(int); nc = e["ds"].shape[1] - 1
        for nm, k, c, mk in (("first part D, rest S", "ds", B, "o"), ("first part S, rest D", "sd", R, "s")): a = e[k].astype(int)[:, 1:nc]; ax.plot(np.arange(1, nc), 100 * ((a != pd[:, None]).any(2) & (a != ps[:, None]).any(2)).mean(0), "-" if mk == "o" else "--", marker=mk, ms=2.8, lw=1, color=c, mfc=c if mk == "o" else "white", label=nm)
        ax.set_title(NAME[m]); ax.set_xlim(.3, nc - .3); ax.set_ylim(-3, 100); ax.set_xticks([1, 5, 10] if m != "vww" else [1, 10, 20, 30]); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="y", lw=.4, color="0.88")
    axs[0].set_ylabel("outputs equal to\nneither class (%)"); axs[2].legend(loc="upper left", handlelength=2.2); fig.supxlabel("cut after operator", fontsize=8); return fig
def fig4():
    """a: median latency by cut.  b: time per inference in a pipeline.  Lines: model without fitted parameters."""
    S, P, OT = json.load(open(C + "board_split.json")), json.load(open(C + "board_pipe.json")), json.load(open(C + "board_cycles.json")); col, mk = dict(E=B, S=R), dict(E="o", S="s"); fig, ax = plt.subplots(2, 4, figsize=(6.95, 3.35), layout="constrained", sharex="col"); fig.get_layout_engine().set(wspace=.04, hspace=.03)
    for m in range(4):
        a, b = ax[0, m], ax[1, m]
        for key, h, t in (("E", "ESP32", "S3"), ("S", "S3", "ESP32")):
            d = S[f"A2 split head {h} tail {t}|{m}"]; a.plot(d["cut"][:-1], d["model"][:-1], color=col[key], lw=.9, zorder=1); a.plot(d["cut"], d["median"], mk[key], ms=2.9, mfc="white", mec=col[key], mew=.8, zorder=3)
            q = P[f"A3 pipe head {h} tail {t}|{m}"]; b.plot(q["cut"], q["model"], color=col[key], lw=.9, zorder=1); b.plot(q["cut"], q["period"], mk[key], ms=2.9, mfc="white", mec=col[key], mew=.8, zorder=3)
        b.axhline(sum(OT[f"S|{m}"]) / 240e3, color="0.45", lw=.8, ls=(0, (4, 2)), zorder=0); n = d["cut"][-1]; a.set_title(NAME[MK[m]]); b.set_xlim(-.04 * n - .3, n * 1.04 + .3); b.set_xticks({16: [0, 4, 8, 12, 16], 13: [0, 4, 8, 12], 31: [0, 10, 20, 30], 10: [0, 2, 4, 6, 8, 10]}[n])
        for z in (a, b): z.margins(y=.06); z.set_ylim(0, z.get_ylim()[1] * 1.06)
    ax[0, 0].set_ylabel("latency (ms)"); ax[1, 0].set_ylabel("time per inference\nin a pipeline (ms)"); fig.supxlabel("cut after operator", fontsize=8)
    h = [plt.Line2D([], [], marker=mk[k], lw=.9, color=col[k], mfc="white", mec=col[k], mew=.8, ms=3.4, label=t) for k, t in (("E", "first part on ESP32, rest on ESP32-S3"), ("S", "first part on ESP32-S3, rest on ESP32"))] + [plt.Line2D([], [], color="0.45", lw=.8, ls=(0, (4, 2)), label="ESP32-S3 alone")]
    fig.legend(handles=h, loc="outside upper center", ncols=3, handlelength=2.2, columnspacing=1.6); letter(ax[0, 0], "a", -.36, 1.04); letter(ax[1, 0], "b", -.36, 1.02); return fig
def fig5():
    """Time of a replicated inference that is hit by one bit flip, for three schemes."""
    O, S1, S4 = (np.load(C + f"board_faults_{k}.npy") for k in ("outputs", "seg1", "seg4")); T = json.load(open(C + "board_times.json"))["E"]; fig, ax = plt.subplots(1, 4, figsize=(6.95, 1.95), layout="constrained", sharey=True); fig.get_layout_engine().set(wspace=.04)
    for m, a in enumerate(ax):
        for v, c, ls, lb in ((O[O[:, 0] == m, 6], "0.45", (0, (4, 1.5)), "final outputs compared"), (S1[S1[:, 0] == m, 8], R, (0, (1.2, 1)), "digests, 1 segment"), (S4[S4[:, 0] == m, 8], B, "-", "digests, 4 segments")): x = np.sort(v) / T[MK[m]]; a.step(np.r_[1, x, 2.6], np.r_[0, np.arange(1, len(x) + 1) / len(x) * 100, 100], where="post", color=c, ls=ls, lw=1.4, label=lb)
        a.set_title(NAME[MK[m]]); a.set_xlim(1, 2.6); a.set_ylim(-2, 102); a.set_xticks([1, 1.5, 2, 2.5]); a.set_yticks([0, 25, 50, 75, 100]); a.grid(axis="y", color="0.88", lw=.6); a.set_axisbelow(True)
    ax[0].set_ylabel("faults (%)"); fig.supxlabel("time to the final verdict, relative to one inference on the ESP32 alone", fontsize=8); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, handlelength=2.6, columnspacing=2); return fig
def fig7():
    """False alarms and missed faults when the final outputs of a class D and a class S replica are compared with a tolerance."""
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0), layout="constrained"); t = np.arange(0, 129)
    for ax, m in zip(axs, MK):
        F = np.load(C + f"faults_{m}.npy"); e = np.load(C + f"splits_{m}.npz"); cs = np.abs(e["pd"].astype(int) - e["ps"].astype(int)).max(1); st, ch, lb = F[:, 9], F[:, 6] == 1, F[:, 8] == 1
        for y, c, lw, ls, nm in (([(cs > x).mean() for x in t], R, 1.4, "-", "false alarms, fault-free inputs"), ([(st[ch] <= x).mean() for x in t], "0.45", 1.1, (0, (4, 1.5)), "missed: output changed"), ([(st[lb] <= x).mean() for x in t], B, 1.4, (0, (1.2, 1)), "missed: label changed")): ax.step(t, 100 * np.array(y), where="post", color=c, lw=lw, ls=ls, label=nm)
        ax.axvline(cs.max(), color="0.6", lw=.7, ls=":"); ax.set_xscale("symlog", linthresh=1, linscale=.5); ax.set_xlim(0, 128); ax.set_ylim(-2, 102); ax.set_xticks([0, 1, 2, 5, 10, 20, 50, 100], ["0", "1", "2", "5", "10", "20", "50", "100"]); ax.minorticks_off(); ax.set_title(NAME[m]); ax.set_xlabel("tolerance $\\tau$ (steps)"); ax.grid(axis="y", lw=.4, color="0.88")
    axs[0].set_ylabel("share (%)"); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); return fig
def fig8():
    """Projected gain of a pipeline over several ESP32-S3 boards on one channel; a model, not a measurement."""
    J = json.load(open(C + "projection.json")); fig, ax = plt.subplots(figsize=(3.35, 1.95), layout="constrained"); x = np.arange(1, 9); ax.plot([1, 4.3], [1, 4.3], color="0.6", lw=.8, zorder=0); ax.text(3.55, 3.95, "ideal", ha="right", va="center", fontsize=7, color="0.35")
    for k, c, mk, ls in (("vww", G, "^", "-"), ("ad", V, "D", (0, (5, 1.5))), ("ic", B, "o", (0, (3, 1, 1, 1))), ("kws", R, "s", (0, (1.5, 1.2)))): g = J[k][0] / np.array(J[k]); ax.plot(x, g, ls=ls, color=c, lw=1.1, marker=mk, ms=3.6, mfc="white", mec=c, mew=.9); ax.text(8.2, g[-1], NAME[k], color=c, va="center", fontsize=8)
    ax.set_xlim(.7, 9.25); ax.set_ylim(.8, 4.4); ax.set_xticks(x); ax.set_yticks([1, 2, 3, 4]); ax.set_xlabel("ESP32-S3 boards in the pipeline"); ax.set_ylabel("projected gain in throughput"); return fig
def trace(b, name, k, nth=0):
    """Samples (ms, mA) of the k-th current trace in a run of the power logs."""
    sys.path.insert(0, ROOT + "/boards"); from boardlog import load; R = load(f"E{b}")[0][name]; it = [i for i in R["items"] if i["c"].startswith("TRACE " + k)][nth]
    a = np.array([[float(x) for x in q.split(":")[:2]] for o in it["out"] if o[0] == "j" for q in o[1:]]); return a[:, 0] / 1e3, np.abs(a[:, 1]) / 10
def has(b, name):
    sys.path.insert(0, ROOT + "/boards"); from boardlog import load; R = load(f"E{b}")[0]; return name in R and any(i["c"].startswith("TRACE SEGQ") for i in R[name]["items"])
def fig6():
    """Supply current of both boards during replicated IC inferences with four segments, over the wire and over the radio."""
    fig, ax = plt.subplots(2, 1, figsize=(3.35, 2.25), layout="constrained", sharex=True, sharey=True); T = 364
    for a, b, nm in zip(ax, (0, 1), ("ESP32-S3", "ESP32")):
        for w, c, lb, lw in ((", start", "0.45", "wired link, radio off", 1.0), (", radio end" if b else ", end", B, "radio link", 1.2)):
            if not has(b, f"E{b} power of the {nm}{w}"): continue
            t, i = trace(b, f"E{b} power of the {nm}{w}", "SEGQ"); q = (t > -4) & (t < T); a.plot(t[q], i[q], color=c, lw=lw, label=lb, marker="." if b == 0 else None, ms=2.6)
        a.set_ylim(0, 260 if b else 260); a.set_yticks([0, 100, 200]); a.set_xlim(0, T); a.grid(axis="y", color="0.88", lw=.5); a.set_axisbelow(True); a.text(.01, .97, nm, transform=a.transAxes, va="top", fontsize=8); a.set_ylabel("current (mA)")
    ax[1].set_xlabel("time (ms)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, handlelength=2, columnspacing=1.5); return fig
if __name__ == "__main__":
    for i in [int(a) for a in sys.argv[1:]] or range(1, 9): f = globals()[f"fig{i}"](); f.savefig(OUT + f"Figure_{i}.pdf", metadata={"CreationDate": None}); plt.close(f); print("Figure", i)
