"""Re-draw the paper figures with TrueType (Type 42) fonts instead of Type 3, and draw versions of Figs. 2-4
(tb_primary_lncs, sc_contrast_lncs, sc_line_lncs) at the exact printed width of the Springer LNCS text block, so that
their text prints at 8-9 pt (camera-ready, reviewer 4). The existing figure scripts are run unchanged
(scripts/17_testbed_figures.py, 20_studyC_figures.py, 23_pipeline_figure.py); only the PDF font embedding differs,
so the plotted content is identical. Then the five figures used by the paper are copied to paper_overleaf/figs/.
Reads only stored results. Afterwards run scripts/28_to_lncs.py to refresh paper_lncs/.
usage: python scripts/29_paper_figures_embed.py"""
import json, os, runpy, shutil, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
EMBED = {"pdf.fonttype": 42, "ps.fonttype": 42}
PAPER_FIGS = ("pipeline", "tb_primary", "tb_aug", "sc_contrast", "sc_line", "sc_line_lncs", "tb_primary_lncs",
              "sc_contrast_lncs")
LNCS_W = 4.8                                                    # \textwidth of llncs: 122 mm
LNCS_RC = {**EMBED, "savefig.bbox": None, "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"}   # no rescaling


def run(script):
    """run a figure script as __main__ with TrueType embedding (its own style is applied on top)"""
    matplotlib.rcParams.update(EMBED)
    argv = sys.argv; sys.argv = [script]
    try:
        g = runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = argv
    return g


def redraw(module, draw, height, name):
    """Call an existing figure function, catch its figure before it is saved and lay it out again at printed size:
    same data and marks, only the canvas and the text sizes change."""
    caught = []
    old, module.save = module.save, lambda fig, _: caught.append(fig)
    with matplotlib.rc_context(LNCS_RC):
        draw()
        module.save = old
        fig, ax = caught[0], caught[0].axes[0]
        fig.set_size_inches(LNCS_W, height)
        ax.tick_params(labelsize=9, pad=2, length=2.5); ax.xaxis.label.set_size(9); ax.xaxis.labelpad = 2
        leg = ax.get_legend(); h, l = ax.get_legend_handles_labels(); leg.remove()
        ax.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=9, borderaxespad=0.1,
                  handletextpad=0.2, columnspacing=1.5, markerscale=1.3)
        bottom, top = ax.get_ylim(); ax.set_ylim(bottom + 0.1, top - 0.35)             # y axis is inverted
        for ln in ax.lines:                                                            # points above arrows
            if ln.get_marker() not in (None, "None", ""):
                ln.set_zorder(5)
        fig.tight_layout(pad=0.2)
        module.save(fig, name)


def sc_line_lncs(g):
    """Fig. 4 at LNCS width: same data and layout as sc_line, shorter labels."""
    F, TB, plt, per, GROUPS, LABEL = g["F"], g["TB"], g["plt"], g["per"], g["GROUPS"], g["LABEL"]
    o = json.load(open("results/studyC/summary.json"))
    num = lambda v: f"{v:+.2f}".replace("-", "\u2212")
    with matplotlib.rc_context(LNCS_RC):
        fig, axs = plt.subplots(2, len(GROUPS), figsize=(LNCS_W, 2.5), squeeze=False)
        for col, grp_name in enumerate(GROUPS):
            for row, sh in enumerate(("temporal_clean", "real_faults")):
                ax, p = axs[row, col], per(o, grp_name, sh)
                recs, _ = TB.load_records(f"results/studyC/{grp_name}__{sh}__r0")
                R = [r for r in recs if r.get("ok")]
                x = np.log([max(r["id_loss"], 1e-6) for r in R]); y = np.log([max(r["ood_loss"], 1e-6) for r in R])
                for grp, c in F.GCOL.items():
                    m = np.array([F.GROUP[r["family"]] == grp for r in R])
                    if m.any():
                        ax.scatter(x[m], y[m], s=4, color=c, alpha=0.75, lw=0.2, edgecolor="white",
                                   label="k-NN" if grp == "nearest neighbours" else grp)
                stats = f"r={num(p['line_r'])}, \u03c1={num(p['rho']['v2_axis'])}"
                ax.set_title((LABEL[grp_name] + "\n" if row == 0 else "") + stats, fontsize=8, pad=2.5)
                if col == 0:
                    ax.set_ylabel("clean shift" if row == 0 else "recorded faults", fontsize=9, labelpad=1.5)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
                ax.tick_params(labelsize=8.5, pad=1.5, length=2); F.hide(ax)
        fig.supxlabel("log ID loss", fontsize=9, y=0.005); fig.supylabel("log OOD loss", fontsize=9, x=0.003)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.tight_layout(pad=0.2, h_pad=0.5, w_pad=0.35, rect=(0.012, 0.012, 0.995, 0.925))      # strip for the legend
        fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), markerscale=2.4, fontsize=9,
                   handletextpad=0.0, columnspacing=0.7, borderaxespad=0.1)
        F.save(fig, "sc_line_lncs")


def lncs_versions():
    g = runpy.run_path("scripts/20_studyC_figures.py", run_name="sc_figs")        # functions and constants only
    F = g["F"]
    b, c = json.load(open("results/testbed/summary.json")), json.load(open("results/studyC/summary.json"))
    redraw(F, lambda: F.fig_primary(b), 2.5, "tb_primary_lncs")
    redraw(F, lambda: g["fig_contrast"](c, b), 1.95, "sc_contrast_lncs")
    sc_line_lncs(g)


if __name__ == "__main__":
    for s in ("scripts/17_testbed_figures.py", "scripts/20_studyC_figures.py", "scripts/23_pipeline_figure.py"):
        run(s)
    lncs_versions()
    for name in PAPER_FIGS:
        shutil.copy(f"figs/{name}.pdf", f"paper_overleaf/figs/{name}.pdf")
    print("copied to paper_overleaf/figs:", ", ".join(PAPER_FIGS))
