"""V3 testbed topology figure (static diagram; no data)."""
from pathlib import Path

from nwdaf.common import RESULTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = RESULTS / "analysis" / "v3"


def box(ax, x, y, w, h, text, fc="#eef3ee", ec="#1f5f3a", fs=6.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, a, b, text="", style="-|>", color="#333", fs=5.2, dy=0.012):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, lw=0.7, color=color))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, color=color)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.45, 2.35)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.01, 0.30), 0.98, 0.68, boxstyle="round,pad=0.005", fc="#fafafa", ec="#999", lw=0.5, ls="--"))
    ax.text(0.02, 0.955, "core SBI network 10.55.0.0/24 (HTTP/2)", fontsize=5.2, color="#666")
    for i, nf in enumerate(["AUSF", "UDM", "UDR", "PCF", "NSSF", "BSF"]):
        box(ax, 0.03 + i * 0.075, 0.82, 0.068, 0.09, nf, fs=5.0, fc="#f2f2f2", ec="#777")
    box(ax, 0.50, 0.82, 0.10, 0.09, "NRF", fs=6, bold=True)
    box(ax, 0.66, 0.74, 0.31, 0.19, "NWDAF-AIaaS mgmt NF\nMLO  MRV  FA\nDAaaS  TrainCluster", fc="#e3efe6", bold=False, fs=5.6)
    box(ax, 0.03, 0.50, 0.12, 0.10, "AMF", fs=6)
    box(ax, 0.21, 0.64, 0.12, 0.10, "SMF", fs=6)
    ax.add_patch(FancyBboxPatch((0.42, 0.355), 0.38, 0.255, boxstyle="round,pad=0.005", fc="#fff", ec="#1f5f3a", lw=0.8))
    ax.text(0.43, 0.362, "UPF network namespace", fontsize=4.6, color="#1f5f3a", va="bottom")
    box(ax, 0.44, 0.40, 0.15, 0.17, "DEE\nsidecar\n(ONNX)", fs=5.8, fc="#e3efe6")
    box(ax, 0.64, 0.40, 0.14, 0.17, "UPF\n(ogstun)", fs=5.8, fc="#f2f2f2", ec="#777")
    box(ax, 0.86, 0.38, 0.12, 0.17, "DN\nUDP sink\niperf3", fs=5.2, fc="#f2f2f2", ec="#777")
    box(ax, 0.03, 0.06, 0.13, 0.12, "UE\n(UERANSIM)", fs=5.6, fc="#f2f2f2", ec="#777")
    box(ax, 0.24, 0.06, 0.14, 0.12, "gNB\n(UERANSIM)", fs=5.6, fc="#f2f2f2", ec="#777")
    arrow(ax, (0.16, 0.12), (0.24, 0.12), "Uu (sim)", style="<|-|>")
    arrow(ax, (0.29, 0.18), (0.09, 0.50), "", style="<|-|>")
    ax.text(0.12, 0.33, "NGAP/\nSCTP", fontsize=5.2, ha="right")
    arrow(ax, (0.36, 0.18), (0.70, 0.40), "", style="<|-|>")
    ax.text(0.56, 0.25, "N3 GTP-U", fontsize=5.2)
    arrow(ax, (0.33, 0.69), (0.73, 0.57), "", style="<|-|>")
    ax.text(0.36, 0.635, "N4 PFCP", fontsize=5.2)
    arrow(ax, (0.64, 0.485), (0.59, 0.485), "", style="-|>")
    ax.text(0.615, 0.575, "counters", fontsize=4.4, ha="center")
    arrow(ax, (0.78, 0.485), (0.86, 0.485), "N6", style="<|-|>", dy=0.005)
    arrow(ax, (0.53, 0.57), (0.76, 0.74), "", style="<|-|>", color="#1f5f3a")
    ax.text(0.665, 0.655, "MTCP/MEP\n(mTLS)", fontsize=5, color="#1f5f3a")
    arrow(ax, (0.48, 0.57), (0.53, 0.82), "", style="-|>", color="#1f5f3a")
    ax.text(0.525, 0.70, "NRF\ndisc.", fontsize=5, color="#1f5f3a", ha="left")
    arrow(ax, (0.66, 0.865), (0.60, 0.865), "", style="-|>", color="#1f5f3a")
    ax.text(0.63, 0.915, "reg.+HB", fontsize=4.4, color="#1f5f3a", ha="center", va="bottom")
    fig.tight_layout(pad=0.1); fig.savefig(OUT / "fig_v3_topology.pdf"); fig.savefig(OUT / "fig_v3_topology.png", dpi=200)


if __name__ == "__main__":
    main()
