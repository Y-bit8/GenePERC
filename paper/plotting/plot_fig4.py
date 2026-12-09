"""Figure 4: cross-cohort consistency of regulatory correction gains."""
import numpy as np
import matplotlib.pyplot as plt
from common import PURPLE, GRAY, initialize, read, dump, save


def main():
    source, out = initialize("fig4", 10)
    panels = read(source / "panels.json")
    fig = plt.figure(figsize=(7.8, 2.75), facecolor="white")
    axes = {
        "A": fig.add_axes([.080, .265, .245, .605]),
        "B": fig.add_axes([.410, .265, .245, .605]),
        "C": fig.add_axes([.770, .265, .210, .605]),
    }
    output_panels = {}
    for letter, title in [("A", "MAGE pooled"), ("B", "MAGE within-ancestry centered")]:
        ax = axes[letter]
        data = panels[letter]
        points = ax.scatter(data["x"], data["y"], s=15, color=PURPLE, alpha=.72, linewidths=0)
        np.testing.assert_array_equal(points.get_offsets(), np.column_stack([data["x"], data["y"]]))
        ax.axhline(0, color=".65", linewidth=.7)
        ax.axvline(0, color=".65", linewidth=.7)
        ax.set_xlim(data["xlim"])
        ax.set_ylim(data["ylim"])
        ax.set_xlabel("GEUVADIS correction gain", fontsize=9.5)
        ax.set_ylabel("MAGE correction gain", fontsize=9.5)
        ax.set_title(title, fontsize=10.0, pad=9)
        ax.tick_params(labelsize=8.5)
        ax.text(.98, .04, rf'$\rho={data["rho"]:.4f}$', transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5)
        output_panels[letter] = data

    ax = axes["C"]
    ax.set_yticks(np.arange(4), panels["C"]["pooled"]["labels"], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_title("Gain-pattern sensitivity", fontsize=10.0, pad=9)
    ax.grid(axis="x", color="#eeeeee", linewidth=.6)
    ax.set_axisbelow(True)
    for group, color, label in [("pooled", PURPLE, "Pooled"),
                                ("pooled_population_demeaned", GRAY, "Within-ancestry centered")]:
        data = panels["C"][group]
        points, = ax.plot(data["rho"], data["positions"], "o", markersize=4, color=color, label=label)
        np.testing.assert_array_equal(points.get_xdata(), data["rho"])
        np.testing.assert_array_equal(points.get_ydata(), data["positions"])
        for x, y in zip(data["rho"], data["positions"]):
            ax.text(x+.003, y, f"{x:.3f}", va="center", fontsize=7.5)
    ax.set_xlim(panels["C"]["xlim"])
    ax.set_ylim(panels["C"]["ylim"])
    ax.set_xticks([.45, .50, .55, .60])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Cross-cohort Spearman\ncorrelation", fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(-.20, -.40), fontsize=8.0,
              frameon=False, ncol=1, handlelength=1.1, labelspacing=.25, borderaxespad=0)
    output_panels["C"] = panels["C"]
    for letter, x in [("A", .010), ("B", .340), ("C", .675)]:
        fig.text(x, .985, letter, fontweight="bold", fontsize=13, ha="left", va="top")
    fig.canvas.draw()
    save(fig, out, "fig4_cross_cohort_combined")
    dump(out / "fig4_values.json", output_panels)


if __name__ == "__main__":
    main()
