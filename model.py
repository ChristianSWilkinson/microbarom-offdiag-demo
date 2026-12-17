import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SourceSpec:
    azimuth_deg: float       # Initial back-azimuth (degrees clockwise from North)
    rel_power: float         # Relative power weight
    c_app_ms: float = 340.0  # Apparent phase velocity (m/s)


@dataclass
class SimConfig:
    n_sensors: int = 8
    median_dist_m: float = 300.0
    array_seed: int = 7
    noise_type: str = "Kolmogorov Wind (f^-5/3)"
    wind_speed_ms: float = 10.0
    snr_db: float = -12.0
    sources: List[SourceSpec] = field(default_factory=lambda: [SourceSpec(270.0, 1.0)])
    steer_az_deg: float = 270.0
    obs_time_s: float = 10000.0
    win_len_s: float = 100.0
    # Non-stationary source options
    non_stationary: bool = False
    drift_deg_per_hr: float = 8.0    # Azimuth drift rate (deg / hour)
    fading_depth: float = 0.5        # Fractional amplitude modulation (0 to 1)
    # Imperfect detector options
    imperfect_sensors: bool = False
    gain_mismatch_pct: float = 15.0  # Std of per-sensor gain error (%)
    phase_mismatch_deg: float = 20.0 # Std of per-sensor phase error (deg)
    # Band & RNG
    f_peak: float = 0.20
    f_sigma: float = 0.015
    data_seed: int = 42


def generate_random_array(n_sensors: int, median_dist_m: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Draw M random 2D sensor coordinates and rescale to match the target median pairwise distance."""
    rng = np.random.default_rng(seed)
    coords = rng.normal(0.0, 1.0, size=(n_sensors, 2))
    coords -= coords.mean(axis=0)

    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    triu_dists = dists[np.triu_indices(n_sensors, k=1)]
    current_median = np.median(triu_dists)

    if current_median > 0:
        scale = median_dist_m / current_median
        coords *= scale
        dists *= scale

    return coords, dists


def generate_sensor_responses(cfg: SimConfig) -> np.ndarray:
    """Complex per-sensor calibration mismatch g_i = (1 + dg_i) * exp(j * dphi_i)."""
    if not cfg.imperfect_sensors:
        return np.ones(cfg.n_sensors, dtype=np.complex128)
    rng = np.random.default_rng(cfg.array_seed + 1000)
    gains = np.clip(1.0 + rng.normal(0.0, cfg.gain_mismatch_pct / 100.0, size=cfg.n_sensors), 0.1, 3.0)
    phases = np.deg2rad(rng.normal(0.0, cfg.phase_mismatch_deg, size=cfg.n_sensors))
    return gains * np.exp(1j * phases)


def steering_vector(coords: np.ndarray, freq: float, az_deg: float, c_app_ms: float = 340.0) -> np.ndarray:
    """Plane-wave steering vector for a single back-azimuth (shape: M)."""
    az_rad = np.deg2rad(az_deg)
    sx = -np.sin(az_rad) / c_app_ms
    sy = -np.cos(az_rad) / c_app_ms
    delays = coords[:, 0] * sx + coords[:, 1] * sy
    return np.exp(-1j * 2.0 * np.pi * freq * delays)


def steering_matrix_time(coords: np.ndarray, freq: float, az_deg_t: np.ndarray, c_app_ms: float = 340.0) -> np.ndarray:
    """Time-varying steering matrix for K snapshots (shape: M x K)."""
    az_rad = np.deg2rad(az_deg_t)
    sx = -np.sin(az_rad) / c_app_ms  # (K,)
    sy = -np.cos(az_rad) / c_app_ms  # (K,)
    delays = coords[:, 0:1] * sx[None, :] + coords[:, 1:2] * sy[None, :]  # (M, K)
    return np.exp(-1j * 2.0 * np.pi * freq * delays)


def build_noise_covariance(dists: np.ndarray, freq: float, cfg: SimConfig) -> np.ndarray:
    """Construct the M x M spatial noise covariance matrix R_noise(f)."""
    m = cfg.n_sensors
    if cfg.noise_type == "Kolmogorov Wind (f^-5/3)":
        s_n = (freq / cfg.f_peak) ** (-5.0 / 3.0)
        gamma = np.exp(-2.0 * freq * dists / cfg.wind_speed_ms)
    elif cfg.noise_type == "White Wind (Coherent)":
        s_n = 1.0
        gamma = np.exp(-2.0 * freq * dists / cfg.wind_speed_ms)
    else:  # "White (Uncorrelated)"
        s_n = 1.0
        gamma = np.eye(m)

    return s_n * gamma + 1e-10 * np.eye(m)


def offdiag_beam_power(r_mat: np.ndarray, w: np.ndarray) -> float:
    """Diagonal-removed beamformed power: Re(w^H (R - diag(R)) w) / (M * (M - 1))."""
    m = r_mat.shape[0]
    r_off = r_mat - np.diag(np.diag(r_mat))
    return float(np.real(w.conj() @ r_off @ w) / (m * (m - 1)))


def synthesize_snapshots(
    coords: np.ndarray,
    dists: np.ndarray,
    sensor_g: np.ndarray,
    freq: float,
    k_snaps: int,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize M x K complex snapshots x(f) with optional source drift and sensor mismatch."""
    m = cfg.n_sensors
    t_hours = (np.arange(k_snaps) * cfg.win_len_s) / 3600.0

    # 1. Spatially correlated noise snapshots
    r_noise = build_noise_covariance(dists, freq, cfg)
    chol_n = np.linalg.cholesky(r_noise)
    z_n = (rng.standard_normal((m, k_snaps)) + 1j * rng.standard_normal((m, k_snaps))) / np.sqrt(2.0)
    x_raw = chol_n @ z_n

    # 2. Signal snapshots (stationary or drifting/fading)
    s_total_peak = 10.0 ** (cfg.snr_db / 10.0)
    env = np.exp(-0.5 * ((freq - cfg.f_peak) / cfg.f_sigma) ** 2)
    total_w = sum(max(s.rel_power, 0.0) for s in cfg.sources)

    if total_w > 0 and env > 1e-6:
        if cfg.non_stationary and cfg.fading_depth > 0:
            mod = 1.0 + cfg.fading_depth * np.cos(2.0 * np.pi * np.arange(k_snaps) / max(k_snaps, 1))
            mod = np.maximum(mod, 0.05)
        else:
            mod = np.ones(k_snaps)

        for src in cfg.sources:
            p_src = s_total_peak * (max(src.rel_power, 0.0) / total_w) * env
            if cfg.non_stationary and cfg.drift_deg_per_hr != 0.0:
                az_t = src.azimuth_deg + cfg.drift_deg_per_hr * t_hours
                a_mat = steering_matrix_time(coords, freq, az_t, src.c_app_ms)
            else:
                a_mat = steering_vector(coords, freq, src.azimuth_deg, src.c_app_ms)[:, None]

            u_k = (rng.standard_normal(k_snaps) + 1j * rng.standard_normal(k_snaps)) / np.sqrt(2.0)
            u_k *= np.sqrt(p_src * mod)
            x_raw += a_mat * u_k[None, :]

    # 3. Apply per-sensor calibration mismatch
    x_meas = sensor_g[:, None] * x_raw
    return x_meas, r_noise


def run_simulation(cfg: SimConfig):
    coords, dists = generate_random_array(cfg.n_sensors, cfg.median_dist_m, cfg.array_seed)
    sensor_g = generate_sensor_responses(cfg)
    k_snaps = max(4, int(round(cfg.obs_time_s / cfg.win_len_s)))
    m = cfg.n_sensors

    freqs = np.linspace(0.05, 0.40, 71)
    rng = np.random.default_rng(cfg.data_seed)

    psd_single = np.zeros_like(freqs)
    csd_offdiag = np.zeros_like(freqs)
    true_steered_sig = np.zeros_like(freqs)
    true_wind_bias = np.zeros_like(freqs)

    s_total_peak = 10.0 ** (cfg.snr_db / 10.0)
    total_w = sum(max(s.rel_power, 0.0) for s in cfg.sources)

    # 1. Frequency-domain synthesis
    for idx, f in enumerate(freqs):
        x, r_noise = synthesize_snapshots(coords, dists, sensor_g, f, k_snaps, cfg, rng)
        r_hat = (x @ x.conj().T) / k_snaps
        w = steering_vector(coords, f, cfg.steer_az_deg)

        psd_single[idx] = float(np.real(np.mean(np.diag(r_hat))))
        csd_offdiag[idx] = offdiag_beam_power(r_hat, w)

        # Ideal stationary reference curves
        true_wind_bias[idx] = offdiag_beam_power(r_noise, w)
        env = np.exp(-0.5 * ((f - cfg.f_peak) / cfg.f_sigma) ** 2)
        r_sig_ideal = np.zeros((m, m), dtype=np.complex128)
        if total_w > 0:
            for src in cfg.sources:
                p_src = s_total_peak * (max(src.rel_power, 0.0) / total_w) * env
                a = steering_vector(coords, f, src.azimuth_deg, src.c_app_ms)
                r_sig_ideal += p_src * np.outer(a, a.conj())
        true_steered_sig[idx] = offdiag_beam_power(r_sig_ideal, w)

    # 2. Detailed snapshot bank at f_peak for Azimuth Scan & Sub-Window Spread
    x_peak, _ = synthesize_snapshots(coords, dists, sensor_g, cfg.f_peak, k_snaps, cfg, rng)
    r_hat_peak = (x_peak @ x_peak.conj().T) / k_snaps

    az_grid = np.linspace(0, 360, 181)
    beam_offdiag = np.zeros_like(az_grid)
    for i, az in enumerate(az_grid):
        w_az = steering_vector(coords, cfg.f_peak, az)
        beam_offdiag[i] = offdiag_beam_power(r_hat_peak, w_az)

    # 3. Empirical spread across sub-windows vs sub-window duration T_sub
    w_steer = steering_vector(coords, cfg.f_peak, cfg.steer_az_deg)
    wx = w_steer.conj() @ x_peak
    p_per_snap = (np.abs(wx) ** 2 - np.sum(np.abs(x_peak) ** 2, axis=0)) / (m * (m - 1))

    max_block = max(1, k_snaps // 4)
    block_sizes = sorted(set(np.unique(np.geomspace(1, max_block, num=12).astype(int))))

    sub_times_s = []
    sub_spread_std = []
    sub_emp_snr = []
    mean_est = float(np.mean(p_per_snap))

    for b_size in block_sizes:
        n_blocks = k_snaps // b_size
        if n_blocks < 4:
            continue
        trimmed = p_per_snap[: n_blocks * b_size].reshape(n_blocks, b_size)
        block_means = trimmed.mean(axis=1)
        std_emp = float(np.std(block_means, ddof=1))
        sub_times_s.append(b_size * cfg.win_len_s)
        sub_spread_std.append(std_emp)
        sub_emp_snr.append(abs(mean_est) / std_emp if std_emp > 0 else 0.0)

    return {
        "coords": coords,
        "sensor_g": sensor_g,
        "freqs": freqs,
        "psd_single": psd_single,
        "csd_offdiag": csd_offdiag,
        "true_steered_sig": true_steered_sig,
        "true_wind_bias": true_wind_bias,
        "az_grid": az_grid,
        "beam_offdiag": beam_offdiag,
        "sub_times_s": np.array(sub_times_s, dtype=float),
        "sub_spread_std": np.array(sub_spread_std, dtype=float),
        "sub_emp_snr": np.array(sub_emp_snr, dtype=float),
        "k_snaps": k_snaps,
        "total_drift_deg": cfg.drift_deg_per_hr * (cfg.obs_time_s / 3600.0) if cfg.non_stationary else 0.0,
    }
