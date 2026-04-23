# run_experiments.py
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src import sft_pde
from src.config import Config
from src.train import train_model
from src.plot import generate_all_plots
from src.utils import compute_lat_grid, compute_dipole_moment
# from src.extract import plot_synoptic_map  # optional: only if you want the WSO map figure

def main():
    quenching_types = ["TQ+LQ"]  # keep as-is; not used by current PDE but fine to label outputs
    results = {}

    for qtype in quenching_types:
        print(f"Running: {qtype}")

        # ---- set up config ----
        config = Config(mode="fast", output_dir=f"results/q_{qtype}", quenching_type=qtype)

        # ensure deterministic-ish runs
        np.random.seed(config.seed if hasattr(config, "seed") else 42)
        base_gauss = np.random.normal(loc=0.0, scale=0.13, size=config.num_cycles)
        sft_pde.random_array_tf = tf.convert_to_tensor(base_gauss, dtype=tf.float32)

        # (optional) track source amps
        if hasattr(sft_pde, "ampl_used_by_time"):
            sft_pde.ampl_used_by_time.clear()

        # IMPORTANT: DO NOT call build_synoptic_source here.
        # train_model(config) already builds it exactly once with config.num_lats & source_scale.

        # ---- train ----
        model, train_state = train_model(config)

        # ---- plots & saved arrays ----
        generate_all_plots(config, model, train_state)
        # By design, generate_all_plots saves:
        #   B_model_units.npy  (shape: [Nlat, Ntime], units: Gauss / B_unit)
        #   B_gauss.npy        (shape: [Nlat, Ntime], units: Gauss)

        # ---- diagnostics: dipole & polar mean ----
        lat_deg, polar_mask = compute_lat_grid(config)  # lat_deg: (Nlat,)
        B_model = np.load(os.path.join(config.output_dir, "field.npy"))  # (Nlat, Ntime)

        # Dipole expects B in model units and latitude in degrees, with B shaped (Nt, Nlat)
        dipole_22 = compute_dipole_moment(B_model, lat_deg, config)  # (Ntime,)

        # Polar-cap mean in Gauss for readability
        B_gauss = B_model * config.B_unit
        polar_mean_gauss = B_gauss[:, polar_mask].mean(axis=1)

        # Save diagnostics (optional)
        np.save(os.path.join(config.output_dir, "dipole_1e22.npy"), dipole_22)
        np.save(os.path.join(config.output_dir, "polar_cap_mean_gauss.npy"), polar_mean_gauss)

        # Store minimal summary
        results[qtype] = {
            "dipole_peak_1e22": float(np.max(np.abs(dipole_22))),
            "polar_mean_range_G": [float(polar_mean_gauss.min()), float(polar_mean_gauss.max())],
        }

        # Optional: plot the raw WSO synoptic map used (commented to avoid re-reading files)
        # plot_synoptic_map(
        #     data_dir=config.wso_path,
        #     save_path=os.path.join(config.output_dir, f"{os.path.basename(config.wso_path)}_map.png"),
        # )

    print("Summary:", results)

if __name__ == "__main__":
    main()
