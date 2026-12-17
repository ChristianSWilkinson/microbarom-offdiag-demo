import math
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
    noise_type: str = "White (Uncorrelated)"
    wind_speed_ms: float = 10.0
    snr_db: float = -12.0
    sources: List[SourceSpec] = field(default_factory=list)
    steer_az_deg: float = 270.0
    obs_time_s: float = 10000.0
    win_len_s: float = 100.0          # Base snapshot duration (1 independent look)
    clamp_win_s: float = 200.0        # Window length before applying max(0, s2)
    # Non-stationary source options
    non_stationary: bool = False
    drift_deg_per_hr: float = 8.0
    fading_depth: float = 0.5
    # Imperfect detector options
    imperfect_sensors: bool = False
    gain_mismatch_pct: float = 15.0
    phase_mismatch_deg: float = 20.0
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


def build_signal_covariance(
    coords: np.ndarray,
    freq: float,
    cfg: SimConfig,
    t_hours: float = 0.0,
    mod_factor: float = 1.0,
) -> np.ndarray:
    """Construct the M x M signal covariance matrix at a given frequency and time."""
    m = cfg.n_sensors
    r_sig = np.zeros((m, m), dtype=np.complex128)
    if not cfg.sources:
        return r_sig

    s_total_peak = 10.0 ** (cfg.snr_db / 10.0)
    env = np.exp(-0.5 * ((freq - cfg.f_peak) / cfg.f_sigma) ** 2)
    total_w = sum(max(s.rel_power, 0.0) for s in cfg.sources)
    if total_w <= 0 or env <= 1e-8:
        return r_sig

    for src in cfg.sources:
        p_src = s_total_peak * (max(src.rel_power, 0.0) / total_w) * env * mod_factor
        az = src.azimuth_deg + (cfg.drift_deg_per_hr * t_hours if cfg.non_stationary else 0.0)
        a = steering_vector(coords, freq, az, src.c_app_ms)
        r_sig += p_src * np.outer(a, a.conj())

    return r_sig


def sample_covariance_wishart(r_true: np.ndarray, k_snaps: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Complex Wishart sample covariance matrix via Bartlett decomposition (O(M^3) for any K)."""
    m = r_true.shape[0]
    chol = np.linalg.cholesky(r_true)

    if k_snaps < m:
        z = (rng.standard_normal((m, k_snaps)) + 1j * rng.standard_normal((m, k_snaps))) / np.sqrt(2.0)
        x = chol @ z
        return (x @ x.conj().T) / k_snaps

    a_mat = np.zeros((m, m), dtype=np.complex128)
    for i in range(m):
        nu = float(k_snaps - i)
        if nu > 1e5:
            val = max(1e-6, nu + np.sqrt(nu) * rng.standard_normal())
        else:
            val = rng.gamma(nu, 1.0)
        a_mat[i, i] = np.sqrt(val)
        if i > 0:
            a_mat[i, :i] = (rng.standard_normal(i) + 1j * rng.standard_normal(i)) / np.sqrt(2.0)

    la = chol @ a_mat
    return (la @ la.conj().T) / k_snaps


def apply_sensor_mismatch(r_mat: np.ndarray, sensor_g: np.ndarray) -> np.ndarray:
    """Apply per-sensor complex calibration mismatch G R G^H."""
    return (sensor_g[:, None] * r_mat) * sensor_g.conj()[None, :]


def offdiag_beam_power(r_mat: np.ndarray, w: np.ndarray) -> float:
    """Diagonal-removed beamformed power: Re(w^H (R - diag(R)) w) / (M * (M - 1))."""
    m = r_mat.shape[0]
    r_off = r_mat - np.diag(np.diag(r_mat))
    return float(np.real(w.conj() @ r_off @ w) / (m * (m - 1)))


def clamped_power_stats(
    r_true: np.ndarray,
    w: np.ndarray,
    looks_per_win: float,
    n_windows: float,
) -> Tuple[float, float]:
    """
    Mean (asymptotic pedestal) and std of the per-window clamped estimator
    (1 / N_win) sum_k max(0, P_off_k), where each window has `looks_per_win` looks.
    """
    m = r_true.shape[0]
    a_op = (np.outer(w, w.conj()) - np.eye(m)) / (m * (m - 1))
    ar = a_op @ r_true
    mu = float(np.real(np.trace(ar)))
    var_1 = max(float(np.real(np.trace(ar @ ar))) / max(looks_per_win, 1.0), 1e-18)
    sig_1 = math.sqrt(var_1)

    z = mu / sig_1
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    e_pos = mu * cdf + sig_1 * phi
    e_pos2 = (mu * mu + var_1) * cdf + mu * sig_1 * phi
    var_pos = max(e_pos2 - e_pos * e_pos, 0.0)
    std_mean = math.sqrt(var_pos / max(n_windows, 1.0))
    return e_pos, std_mean


def draw_record_covariance(
    coords: np.ndarray,
    r_noise: np.ndarray,
    sensor_g: np.ndarray,
    freq: float,
    k_snaps: int,
    cfg: SimConfig,
    rng: np.random.Generator,
    n_drift_chunks: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw the sample covariance matrix over K snapshots and return (R_hat, R_true_avg)."""
    if not cfg.non_stationary or not cfg.sources:
        r_sig = build_signal_covariance(coords, freq, cfg)
        r_true = apply_sensor_mismatch(r_noise + r_sig, sensor_g)
        r_hat = sample_covariance_wishart(r_noise + r_sig, k_snaps, rng)
        return apply_sensor_mismatch(r_hat, sensor_g), r_true

    n_chunks = min(k_snaps, n_drift_chunks)
    k_per_chunk = max(1, k_snaps // n_chunks)
    r_acc = np.zeros_like(r_noise, dtype=np.complex128)
    r_true_acc = np.zeros_like(r_noise, dtype=np.complex128)
    total_hours = (k_snaps * cfg.win_len_s) / 3600.0

    for c in range(n_chunks):
        frac = (c + 0.5) / n_chunks
        t_hr = frac * total_hours
        mod = max(0.05, 1.0 + cfg.fading_depth * np.cos(2.0 * np.pi * frac)) if cfg.fading_depth > 0 else 1.0
        r_sig = build_signal_covariance(coords, freq, cfg, t_hours=t_hr, mod_factor=mod)
        r_tot = r_noise + r_sig
        r_true_acc += r_tot
        r_acc += sample_covariance_wishart(r_tot, k_per_chunk, rng)

    return apply_sensor_mismatch(r_acc / n_chunks, sensor_g), apply_sensor_mismatch(r_true_acc / n_chunks, sensor_g)


def run_simulation(cfg: SimConfig):
    coords, dists = generate_random_array(cfg.n_sensors, cfg.median_dist_m, cfg.array_seed)
    sensor_g = generate_sensor_responses(cfg)
    k_snaps = max(8, int(round(cfg.obs_time_s / cfg.win_len_s)))

    looks_per_clamp_win = max(1.0, cfg.clamp_win_s / cfg.win_len_s)
    n_clamp_wins = max(1.0, cfg.obs_time_s / cfg.clamp_win_s)

    freqs = np.linspace(0.05, 0.40, 71)
    rng = np.random.default_rng(cfg.data_seed)

    psd_single = np.zeros_like(freqs)
    csd_offdiag = np.zeros_like(freqs)
    csd_clamped = np.zeros_like(freqs)
    true_steered_sig = np.zeros_like(freqs)
    true_wind_bias = np.zeros_like(freqs)

    # 1. Frequency-domain synthesis
    for idx, f in enumerate(freqs):
        r_noise = build_noise_covariance(dists, f, cfg)
        r_hat, r_true_eff = draw_record_covariance(coords, r_noise, sensor_g, f, k_snaps, cfg, rng)
        w = steering_vector(coords, f, cfg.steer_az_deg)

        psd_single[idx] = float(np.real(np.mean(np.diag(r_hat))))
        csd_offdiag[idx] = offdiag_beam_power(r_hat, w)

        e_c, std_c = clamped_power_stats(r_true_eff, w, looks_per_clamp_win, n_clamp_wins)
        csd_clamped[idx] = max(0.0, e_c + rng.standard_normal() * std_c)

        true_wind_bias[idx] = offdiag_beam_power(r_noise, w)
        r_sig_ideal = build_signal_covariance(coords, f, cfg)
        true_steered_sig[idx] = offdiag_beam_power(r_sig_ideal, w)

    # 2. Sub-segmented covariance bank at f_peak (Azimuth Scan, Corr Matrix, Clamped Azimuth, Sub-Window Spread)
    r_noise_peak = build_noise_covariance(dists, cfg.f_peak, cfg)
    n_seg = 2 ** int(np.floor(np.log2(min(k_snaps, 128))))
    k_per_seg = max(1, k_snaps // n_seg)
    total_hours = (n_seg * k_per_seg * cfg.win_len_s) / 3600.0

    w_steer = steering_vector(coords, cfg.f_peak, cfg.steer_az_deg)
    r_hat_peak = np.zeros_like(r_noise_peak, dtype=np.complex128)
    r_true_peak_acc = np.zeros_like(r_noise_peak, dtype=np.complex128)
    p_per_seg = np.zeros(n_seg, dtype=float)

    for s in range(n_seg):
        frac = (s + 0.5) / n_seg
        if cfg.non_stationary and cfg.sources:
            t_hr = frac * total_hours
            mod = max(0.05, 1.0 + cfg.fading_depth * np.cos(2.0 * np.pi * frac)) if cfg.fading_depth > 0 else 1.0
            r_sig_s = build_signal_covariance(coords, cfg.f_peak, cfg, t_hours=t_hr, mod_factor=mod)
        else:
            r_sig_s = build_signal_covariance(coords, cfg.f_peak, cfg)

        r_tot_s = r_noise_peak + r_sig_s
        r_true_peak_acc += r_tot_s
        r_seg = sample_covariance_wishart(r_tot_s, k_per_seg, rng)
        r_seg = apply_sensor_mismatch(r_seg, sensor_g)
        r_hat_peak += r_seg
        p_per_seg[s] = offdiag_beam_power(r_seg, w_steer)

    r_hat_peak /= n_seg
    r_true_peak = apply_sensor_mismatch(r_true_peak_acc / n_seg, sensor_g)

    # Normalized cross-correlation matrix at f_peak
    diag_sqrt = np.sqrt(np.maximum(np.real(np.diag(r_hat_peak)), 1e-12))
    corr_matrix = np.real(r_hat_peak) / np.outer(diag_sqrt, diag_sqrt)

    # Azimuthal beampower scan at f_peak (unclamped + per-window clamped)
    az_grid = np.linspace(0, 360, 181)
    beam_offdiag = np.zeros_like(az_grid)
    beam_clamped = np.zeros_like(az_grid)
    for i, az in enumerate(az_grid):
        w_az = steering_vector(coords, cfg.f_peak, az)
        beam_offdiag[i] = offdiag_beam_power(r_hat_peak, w_az)
        e_c, std_c = clamped_power_stats(r_true_peak, w_az, looks_per_clamp_win, n_clamp_wins)
        # Preserve smooth azimuthal correlation by coupling the clamped fluctuation to beam_offdiag
        beam_clamped[i] = max(0.0, e_c + 0.5 * (beam_offdiag[i] - offdiag_beam_power(r_true_peak, w_az)))

    # 3. Empirical spread across dyadic sub-windows
    sub_times_s = []
    sub_spread_std = []
    sub_emp_snr = []
    mean_est = float(np.mean(p_per_seg))

    group_size = 1
    while n_seg // group_size >= 4:
        n_blocks = n_seg // group_size
        block_means = p_per_seg[: n_blocks * group_size].reshape(n_blocks, group_size).mean(axis=1)
        std_emp = float(np.std(block_means, ddof=1))
        sub_times_s.append(group_size * k_per_seg * cfg.win_len_s)
        sub_spread_std.append(std_emp)
        sub_emp_snr.append(abs(mean_est) / std_emp if std_emp > 0 else 0.0)
        group_size *= 2

    return {
        "coords": coords,
        "sensor_g": sensor_g,
        "freqs": freqs,
        "psd_single": psd_single,
        "csd_offdiag": csd_offdiag,
        "csd_clamped": csd_clamped,
        "true_steered_sig": true_steered_sig,
        "true_wind_bias": true_wind_bias,
        "az_grid": az_grid,
        "beam_offdiag": beam_offdiag,
        "beam_clamped": beam_clamped,
        "corr_matrix": corr_matrix,
        "sub_times_s": np.array(sub_times_s, dtype=float),
        "sub_spread_std": np.array(sub_spread_std, dtype=float),
        "sub_emp_snr": np.array(sub_emp_snr, dtype=float),
        "k_snaps": k_snaps,
        "total_drift_deg": cfg.drift_deg_per_hr * (cfg.obs_time_s / 3600.0) if cfg.non_stationary else 0.0,
    }
