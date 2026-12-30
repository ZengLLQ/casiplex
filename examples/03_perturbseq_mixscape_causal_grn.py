"""Example 3: Single-cell Perturb-seq deconvolution and interventional NOTEARS causal GRN."""

from __future__ import annotations

import numpy as np

from casiplex.ascii_viz import render_causal_dag_edges
from casiplex.causal_grn import infer_causal_grn
from casiplex.perturbseq import analyze_perturbseq, simulate_perturbseq


def main() -> None:
    data = simulate_perturbseq(n_genes=6, cells_per_target=55, n_ntc_cells=90, escape_rate=0.30, seed=42)
    ps = analyze_perturbseq(data, seed=42)
    print(
        f"Guide EM accuracy={ps.assignment_accuracy:.3f} | "
        f"MIMOSCA GCV lambda={ps.mimosca_lambda:.3f} | "
        f"Mixscape escape AUROC={ps.mixscape_auroc:.3f}"
    )
    sig_targets = int(np.sum(ps.energy_qvalues < 0.05))
    print(f"E-test significant perturbations (q < 0.05): {sig_targets}/{len(data.gene_names)}")

    grn = infer_causal_grn(data, ps.assigned_guide, escaped_mask=ps.mixscape_escaped_mask)
    print(
        f"\nObservational NOTEARS: F1={grn.metrics_obs['f1']:.3f}, SHD={grn.metrics_obs['shd']:.0f}, "
        f"h={grn.acyclicity_obs:.2e}"
    )
    print(
        f"Interventional NOTEARS: F1={grn.metrics_int['f1']:.3f}, SHD={grn.metrics_int['shd']:.0f}, "
        f"h={grn.acyclicity_int:.2e}"
    )
    print(f"PC partial-corr baseline: F1={grn.metrics_pc['f1']:.3f}, SHD={grn.metrics_pc['shd']:.0f}")
    print("\n" + render_causal_dag_edges(grn.gene_names, grn.w_interventional))
    print(
        "\nHill ODE TF1 knockdown final state: "
        + ", ".join(f"{g}={v:.2f}" for g, v in zip(grn.gene_names, grn.ode_knockdown_trajectories[-1]))
    )


if __name__ == "__main__":
    main()
