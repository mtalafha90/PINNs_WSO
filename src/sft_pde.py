# sft_pde.py
import numpy as np
import deepxde as dde
from deepxde.backend import tf
import src.extract as extract

random_array_tf = tf.constant(np.zeros(32), dtype=tf.float32)
bjoy = 0.15
blat = 2.4
ampl_used_by_time = []

LAM90_RAD = tf.constant(np.pi / 2.0, dtype=tf.float32)

initial_lats_deg = None
initial_profile_model = None

def make_pde(config):
    L_unit   = float(config.L_unit)
    T_unit   = float(config.T_unit)

    eta_phys = 350e10
    u0_phys  = -11.0e2
    tau_yrs  = getattr(config, "tau_decay_years", 8.0)
    tau_phys = tau_yrs * 365.25 * 24.0 * 3600.0

    eta_nd = eta_phys * T_unit / (L_unit**2)
    u0_nd  = u0_phys * T_unit / L_unit
    tau_nd = tau_phys / T_unit

    def adv(lam_rad):
        u = u0_nd * tf.sin(lam_rad / LAM90_RAD)
        return tf.where(tf.abs(lam_rad) < LAM90_RAD, u, tf.zeros_like(u))

    def pde_SFT(x, y):
        dB_t = dde.grad.jacobian(y, x, j=1)
        dB1_lam = dde.grad.jacobian(
            y * (adv(np.pi * x[:, 0:1]) - eta_nd * tf.tan(np.pi * x[:, 0:1])),
            x, j=0
        ) / np.pi
        dB2_lam = dde.grad.hessian(y, x, i=0, j=0) / (np.pi ** 2)

        # no observational source here
        S = dB_t - dB1_lam - eta_nd * dB2_lam - y / tau_nd
        return S

    return pde_SFT

def init(x):
    global initial_lats_deg, initial_profile_model
    if initial_lats_deg is None or initial_profile_model is None:
        raise RuntimeError("Initial profile not set from train.py")

    x = np.asarray(x)
    lat_deg = x[:, 0] * 180.0
    vals = np.interp(lat_deg, initial_lats_deg, initial_profile_model)
    return vals.reshape(-1, 1).astype(np.float32)

def boundary(x, on_boundary):
    return on_boundary
