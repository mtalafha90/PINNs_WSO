# plot.py
import os
import numpy as np
import matplotlib.pyplot as plt

from .utils import compute_lat_grid, compute_dipole_moment
from .extract import get_wso_map_for_comparison


def _compute_error_metrics(y_true, y_pred):
    """
    y_true, y_pred : 1D arrays
    Returns dict with MAE, RMSE, Corr, R2
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mae = np.mean(np.abs(y_pred - y_true))
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))

    # Correlation
    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        corr = np.corrcoef(y_true, y_pred)[0, 1]
    else:
        corr = np.nan

    # R^2
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Corr": corr,
        "R2": r2,
    }


def _compute_net_flux(B_model, lat_deg, config):
    """
    Compute net signed surface flux from longitudinally averaged Br.

    B_model : (Nt, Nlat) in model units
    lat_deg : (Nlat,) degrees
    Returns : (Nt,) net flux in Mx
    """
    B_phys = B_model * config.B_unit  # Gauss
    mu = np.sin(np.deg2rad(lat_deg))   # monotonic if lat sorted
    R = float(config.L_unit)

    # Full-surface net flux:
    # Phi = 2*pi*R^2 * integral B(mu,t) dmu
    Phi = 2.0 * np.pi * R**2 * np.trapz(B_phys, mu, axis=1)
    return Phi


def _zero_crossing_time(t_years, y):
    """
    Return first zero-crossing time using linear interpolation.
    If no crossing exists, return None.
    """
    y = np.asarray(y)
    t_years = np.asarray(t_years)

    s = np.sign(y)
    for i in range(len(y) - 1):
        if s[i] == 0:
            return t_years[i]
        if s[i] * s[i + 1] < 0:
            # linear interpolation
            x0, x1 = t_years[i], t_years[i + 1]
            y0, y1 = y[i], y[i + 1]
            return x0 - y0 * (x1 - x0) / (y1 - y0)
    return None


def generate_all_plots(config, model, train_state):
    os.makedirs(config.output_dir, exist_ok=True)

    # ----------------------------
    # 1) Predict PINN field
    # ----------------------------
    lat_deg, polar_mask = compute_lat_grid(config)
    lat_rad = np.deg2rad(lat_deg)
    time_array = np.linspace(0, config.Tmax, config.num_time_points + 1)
    time_years = time_array * config.simul_time

    B_pred_list = []
    for lam_norm in lat_rad / np.pi:
        lam = np.ones_like(time_array) * lam_norm
        coords = np.stack((lam, time_array), axis=1)
        B_pred_list.append(model.predict(coords).ravel())

    B_pred = np.array(B_pred_list).T   # shape (Nt, Nlat) in model units
    np.save(os.path.join(config.output_dir, "field.npy"), B_pred)

    # ----------------------------
    # 2) Load observed WSO map on same grid
    # ----------------------------
    t_obs_norm, lat_obs_deg, B_obs = get_wso_map_for_comparison(
        Tmax=config.Tmax,
        lat_points=config.num_lats,
        time_steps=config.num_time_points + 1,
        B_unit=config.B_unit,
        data_dir=config.wso_path,
    )

    # Safety check: make sure shapes match
    Nt = min(B_pred.shape[0], B_obs.shape[0])
    Nlat = min(B_pred.shape[1], B_obs.shape[1])

    B_pred = B_pred[:Nt, :Nlat]
    B_obs = B_obs[:Nt, :Nlat]
    lat_deg = lat_deg[:Nlat]
    polar_mask = polar_mask[:Nlat]
    time_years = time_years[:Nt]

    # Convert to Gauss for plotting
    B_pred_G = B_pred * config.B_unit
    B_obs_G = B_obs * config.B_unit
    residual_G = B_pred_G - B_obs_G

    # ----------------------------
    # 3) Reconstructed magnetic field
    # ----------------------------
    plt.figure(figsize=(7, 5))
    plt.imshow(
        B_pred_G.T,
        aspect="auto",
        origin="lower",
        extent=[time_years[0], time_years[-1], lat_deg[0], lat_deg[-1]],
        cmap="RdBu_r",
    )
    plt.colorbar(label="Magnetic field [G]")
    plt.xlabel("Time [yr]")
    plt.ylabel("Latitude [deg]")
    plt.title("PINN Reconstructed Surface Magnetic Field")
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "magnetic_field.png"), dpi=300)
    plt.close()

    # ----------------------------
    # 4) Residual map
    # ----------------------------
    vmax = np.nanpercentile(np.abs(residual_G), 98)
    plt.figure(figsize=(7, 5))
    plt.imshow(
        residual_G.T,
        aspect="auto",
        origin="lower",
        extent=[time_years[0], time_years[-1], lat_deg[0], lat_deg[-1]],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    plt.colorbar(label=r"$\Delta B_r$ [G]")
    plt.xlabel("Time [yr]")
    plt.ylabel("Latitude [deg]")
    plt.title(r"Residual Map: $B_r^{\rm PINN} - B_r^{\rm WSO}$")
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "residual_map.png"), dpi=300)
    plt.close()

    # ----------------------------
    # 5) Scatter plot
    # ----------------------------
    x = B_obs_G.ravel()
    y = B_pred_G.ravel()

    xy_min = min(np.nanmin(x), np.nanmin(y))
    xy_max = max(np.nanmax(x), np.nanmax(y))

    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(x, y, s=5, alpha=0.35)
    plt.plot([xy_min, xy_max], [xy_min, xy_max], "k--", linewidth=1.2)
    plt.xlabel(r"Observed $B_r^{\rm WSO}$ [G]")
    plt.ylabel(r"Reconstructed $B_r^{\rm PINN}$ [G]")
    plt.title("Point-by-Point Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "scatter_pinn_vs_wso.png"), dpi=300)
    plt.close()

    # ----------------------------
    # 6) Error metrics panel
    # ----------------------------
    metrics = _compute_error_metrics(x, y)

    fig = plt.figure(figsize=(5.2, 3.0))
    ax = fig.add_subplot(111)
    ax.axis("off")

    text = (
        "Validation Metrics\n\n"
        f"MAE   = {metrics['MAE']:.3f} G\n"
        f"RMSE  = {metrics['RMSE']:.3f} G\n"
        f"Corr  = {metrics['Corr']:.4f}\n"
        f"R$^2$ = {metrics['R2']:.4f}"
    )
    ax.text(
        0.05, 0.95, text,
        va="top", ha="left", fontsize=12,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9)
    )
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "error_metrics_panel.png"), dpi=300)
    plt.close()

    # Also save metrics to text file
    with open(os.path.join(config.output_dir, "error_metrics.txt"), "w") as f:
        f.write("Validation metrics\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    # ----------------------------
    # 7) Polar-cap mean field: PINN vs WSO
    # ----------------------------
    polar_mean_pred = np.mean(B_pred_G[:, polar_mask], axis=1)
    polar_mean_obs = np.mean(B_obs_G[:, polar_mask], axis=1)

    plt.figure(figsize=(7, 3.8))
    plt.plot(time_years, polar_mean_obs, label="WSO")
    plt.plot(time_years, polar_mean_pred, label="PINN")
    plt.axhline(0.0, linestyle="--", color="k", linewidth=1.0)
    plt.xlabel("Time [yr]")
    plt.ylabel(r"Polar-cap mean field [G]")
    plt.title(r"Polar-cap Mean Field ($|\lambda| \geq 60^\circ$)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "polar_cap_mean_comparison.png"), dpi=300)
    plt.close()
    # ----------------------------
    # 8) Polarity reversal consistency check
    # ----------------------------
    t_rev_obs = _zero_crossing_time(time_years, polar_mean_obs)
    t_rev_pred = _zero_crossing_time(time_years, polar_mean_pred)

    plt.figure(figsize=(7, 3.8))
    plt.plot(time_years, polar_mean_obs, label="WSO")
    plt.plot(time_years, polar_mean_pred, label="PINN")
    plt.axhline(0.0, linestyle="--", color="k", linewidth=1.0)

    if t_rev_obs is not None:
        plt.axvline(t_rev_obs, linestyle="--", linewidth=1.2, label=f"WSO reversal: {t_rev_obs:.2f} yr")
    if t_rev_pred is not None:
        plt.axvline(t_rev_pred, linestyle=":", linewidth=1.5, label=f"PINN reversal: {t_rev_pred:.2f} yr")

    plt.xlabel("Time [yr]")
    plt.ylabel(r"Polar-cap mean field [G]")
    plt.title("Polarity-Reversal Consistency Check")
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "polarity_reversal_check.png"), dpi=300)
    plt.close()

    # ----------------------------
    # 9) Dipole moment
    # ----------------------------
    dip_pred = compute_dipole_moment(B_pred, lat_deg, config)

    plt.figure(figsize=(7, 4))
    plt.plot(time_years, dip_pred)
    plt.axhline(0.0, color="k", linestyle="--")
    plt.xlabel("Time [yr]")
    plt.ylabel(r"Dipole moment [$10^{22}$ Mx cm]")
    plt.title("Axial Dipole Moment Evolution")
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "dipole_moment.png"), dpi=300)
    plt.close()

    # ----------------------------
    # 10) Flux-balance check
    # ----------------------------
    net_flux = _compute_net_flux(B_pred, lat_deg, config)

    plt.figure(figsize=(7, 3.8))
    plt.plot(time_years, net_flux)
    plt.axhline(0.0, linestyle="--", color="k", linewidth=1.0)
    plt.xlabel("Time [yr]")
    plt.ylabel("Net signed flux [Mx]")
    plt.title("Flux-Balance Check")
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "flux_balance_check.png"), dpi=300)
    plt.close()