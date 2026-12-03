"""Self-contained quickstart illustrating SmallRegNet and its uniform-anchor variant.

Both matrices follow the package convention:
- prior_weights: shape (n_targets, n_regulators)
- expression matrices (regulators, targets): shape (n_samples, n_features)
"""
import numpy as np
import pandas as pd

from smallregnet import SmallRegNet


def make_synthetic_cohort():
    rng = np.random.default_rng(42)
    n_tfs, n_targets = 40, 24
    tfs = [f"TF_{i:02d}" for i in range(n_tfs)]
    targets = [f"GENE_{i:02d}" for i in range(n_targets)]

    # Sparse reference network W0 (targets x regulators)
    w0 = rng.normal(scale=0.5, size=(n_targets, n_tfs)) * (rng.uniform(size=(n_targets, n_tfs)) > 0.85)
    prior_df = pd.DataFrame(w0, index=targets, columns=tfs)

    # Normal reference cohort (large sample size n0 = 120)
    r_ref = pd.DataFrame(rng.normal(size=(120, n_tfs)), columns=tfs)
    x_ref = pd.DataFrame(
        r_ref.to_numpy() @ w0.T + rng.normal(scale=0.15, size=(120, n_targets)),
        columns=targets,
    )

    # Target disease network W_tumor = W0 + selective rewiring + systematic expression offsets
    w_tumor = w0.copy()
    mask = np.abs(w0) > 1e-6
    w_tumor[mask] += rng.normal(scale=0.35, size=int(mask.sum()))
    offsets = rng.normal(loc=0.8, scale=0.4, size=n_targets)

    # Small adaptation cohort (N = 20 < n_tfs = 40) and held-out test donors (N_eval = 50)
    r_adapt = pd.DataFrame(rng.normal(size=(20, n_tfs)), index=[f"ADAPT_{i:02d}" for i in range(20)], columns=tfs)
    x_adapt = pd.DataFrame(
        r_adapt.to_numpy() @ w_tumor.T + offsets + rng.normal(scale=0.15, size=(20, n_targets)),
        index=r_adapt.index,
        columns=targets,
    )
    r_eval = pd.DataFrame(rng.normal(size=(50, n_tfs)), index=[f"EVAL_{i:02d}" for i in range(50)], columns=tfs)
    x_eval = pd.DataFrame(
        r_eval.to_numpy() @ w_tumor.T + offsets + rng.normal(scale=0.15, size=(50, n_targets)),
        index=r_eval.index,
        columns=targets,
    )
    silver_df = pd.DataFrame(w_tumor, index=targets, columns=tfs)
    return prior_df, r_ref, x_ref, r_adapt, x_adapt, r_eval, x_eval, silver_df


def main():
    prior_df, r_ref, x_ref, r_adapt, x_adapt, r_eval, x_eval, silver_df = make_synthetic_cohort()

    # 1. Primary manuscript SmallRegNet: CVAE predictive-variance discrepancy + intercept (fast demo steps)
    vae_model = SmallRegNet(
        scoring="vae",
        intercept=True,
        gated=False,
        reference_steps=400,
        warmup_steps=50,
    )
    vae_model.fit(prior_df, r_ref, x_ref, r_adapt, x_adapt)
    vae_eval = vae_model.evaluate_ranking(silver_df)
    vae_mse = float(np.square(x_eval - vae_model.predict(r_eval)).to_numpy().mean())

    # 2. VAE-free Uniform-Anchor ablation: constant mu_i = mu_0 across target genes + intercept
    uniform_model = SmallRegNet(scoring="uniform", intercept=True, gated=False)
    uniform_model.fit_adaptation(r_adapt, x_adapt, prior_weights=prior_df)
    uni_eval = uniform_model.evaluate_ranking(silver_df)
    uni_mse = float(np.square(x_eval - uniform_model.predict(r_eval)).to_numpy().mean())

    print("=== SmallRegNet (VAE discrepancy + intercept) ===")
    print(f"Selected mu0={vae_model.selected_strength_:g}, nAP={vae_eval['nAP']:.4f}, held-out MSE={vae_mse:.4f}")
    print("\nTop 5 adapted edge changes (|delta_ij|):")
    print(vae_model.top_edge_changes(5).to_string(index=False))
    print("\nTop 5 adapted edges in edge-list export (|weight| > 1e-6):")
    print(vae_model.to_edge_list(cutoff=1e-6).head(5).to_string(index=False))

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        exported = vae_model.export_network(tmpdir, cutoff=1e-6, prefix="demo")
        print("\nExported artifacts:", {k: v.name for k, v in exported.items()})

    print("\n=== Uniform Anchor (VAE-free + intercept) ===")
    print(f"Selected mu0={uniform_model.selected_strength_:g}, nAP={uni_eval['nAP']:.4f}, held-out MSE={uni_mse:.4f}")


if __name__ == "__main__":
    main()
