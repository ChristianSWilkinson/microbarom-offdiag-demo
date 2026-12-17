import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from model import SimConfig, SourceSpec, run_simulation

st.set_page_config(page_title="2D Array Off-Diagonal Recovery", layout="wide")
st.title("2D Infrasound Array: Off-Diagonal Recovery & Sub-Window Spread")


def format_duration(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} hours"
    if seconds < 86400 * 365:
        return f"{seconds / 86400:.1f} days"
    return f"{seconds / (86400 * 365):.2f} years"


with st.expander("📐 Mathematical Model & Key Equations", expanded=False):
    st.markdown("**1. Spatial Covariance Matrix at Frequency $f$**")
    st.latex(r"\mathbf{R}(f) = \mathbf{R}_{\text{sig}}(f) + \mathbf{R}_{\text{noise}}(f), \quad \mathbf{R}_{\text{sig}}(f) = \sum_{s} P_s(f)\,\mathbf{a}(\theta_s, f)\mathbf{a}(\theta_s, f)^H")
    st.markdown("In the frequency domain, time delays $\\tau_m = \\mathbf{r}_m \\cdot \\mathbf{s}(\\theta)$ become complex phase shifts in the steering vector:")
    st.latex(r"a_m(\theta, f) = \exp\!\left(-j 2\pi f\,\mathbf{r}_m \cdot \mathbf{s}(\theta)\right), \quad \mathbf{s}(\theta) = -\frac{1}{c_{\text{app}}}\begin{bmatrix}\sin\theta \\ \cos\theta\end{bmatrix}")

    st.markdown("**2. Wind Noise Spectrum & Spatial Coherence**")
    st.latex(r"[\mathbf{R}_{\text{noise}}(f)]_{ij} = S_n(f)\,\gamma_{\text{wind}}(f, d_{ij}), \quad \gamma_{\text{wind}}(f, d_{ij}) = \exp\!\left(-\frac{2 f d_{ij}}{U}\right)")
    st.markdown("with $S_n(f) = 1$ (white) or $S_n(f) = (f / 0.20)^{-5/3}$ (Kolmogorov turbulence).")

    st.markdown("**3. Unclamped (Signed) Off-Diagonal Power & Equivalence to MCML**")
    st.latex(r"\hat{P}_{\text{off}}(\theta, f) = \frac{S_N(\theta, f) - T_N(f)}{M(M-1)} = \frac{\mathbf{w}^H \left[\hat{\mathbf{R}}(f) - \operatorname{diag}(\hat{\mathbf{R}}(f))\right] \mathbf{w}}{M(M-1)}")
    st.markdown(
        "where $S_N = \\mathbf{w}^H \\hat{\\mathbf{R}} \\mathbf{w}$ is the steered beam power and "
        "$T_N = \\operatorname{trace}(\\hat{\\mathbf{R}}) = \\mathbf{w}^H \\operatorname{diag}(\\hat{\\mathbf{R}}) \\mathbf{w}$ "
        "is the total sensor power (since $|w_m|^2 = 1$). Because $\\hat{\\mathbf{R}}(f)$ is Hermitian ($\\hat{R}_{lk} = \\hat{R}_{kl}^*$), "
        "the quadratic form is **strictly real**—conjugate sensor pairs cancel their imaginary parts:"
    )
    st.latex(r"\hat{P}_{\text{off}}(\theta, f) = \frac{2}{M(M-1)} \sum_{k < l} \operatorname{Re}\!\left(\hat{R}_{kl}(f)\, e^{j 2\pi f (\tau_k - \tau_l)}\right)")
    st.markdown("*(In the Python code, `np.real(...)` is only applied to strip `1e-17j` floating-point rounding dust.)*")

    st.markdown("**4. Clamped Per-Window Estimator (Pedestal Effect)**")
    st.latex(r"\hat{P}_{\text{clamped}} = \frac{1}{N_{\text{win}}}\sum_{k=1}^{N_{\text{win}}} \max\!\left(0,\;\hat{P}_{\text{off}, k}\right)")
    st.markdown("Keeping negative values makes $\\hat{P}_{\\text{off}}$ asymptotically unbiased ($\\to 0$ under pure white noise). Clamping each window to $\\ge 0$ before averaging creates a permanent positive **pedestal** $\\approx \\sigma_w / \\sqrt{2\\pi}$ that does not vanish as $T \\to \\infty$.")

with st.sidebar:
    st.header("1. Random Array Geometry")
    n_sensors = st.slider("Number of Sensors (M)", 3, 16, 8, 1)
    median_dist_m = st.slider("Median Sensor Spacing (m)", 50, 1500, 300, 25)
    array_seed = st.number_input("Array Draw Seed", min_value=0, max_value=9999, value=7, step=1)

    st.header("2. Noise & Observation Time")
    noise_type = st.selectbox(
        "Noise Model",
        ["White (Uncorrelated)", "White Wind (Coherent)", "Kolmogorov Wind (f^-5/3)"],
    )
    if noise_type != "White (Uncorrelated)":
        wind_speed_ms = st.slider("Wind Speed U (m/s)", 2, 25, 10, 1)
    else:
        wind_speed_ms = 10.0

    log_t = st.slider("Observation Time log10(T [s])", 3.0, 8.0, 4.0, 0.1)
    obs_time_s = 10.0 ** log_t
    st.caption(f"T = {obs_time_s:,.0f} s ({format_duration(obs_time_s)}) | K = {int(round(obs_time_s / 100)):,} looks")

    st.header("3. Directional Sources")
    n_sources = st.slider("Number of Sources (0 = Noise Only)", 0, 3, 0, 1)
    sources = []
    default_az = [270, 110, 30]
    default_pw = [1.0, 0.6, 0.4]

    if n_sources > 0:
        snr_db = st.slider("Total Input SNR at 0.20 Hz (dB)", -25, 0, -12, 1)
        for i in range(n_sources):
            c1, c2 = st.columns(2)
            az = c1.number_input(f"Src {i+1} Az (°)", 0, 359, default_az[i], 5, key=f"az_{i}")
            pw = c2.number_input(f"Src {i+1} Power", 0.1, 5.0, default_pw[i], 0.1, key=f"pw_{i}")
            sources.append(SourceSpec(azimuth_deg=float(az), rel_power=float(pw)))
    else:
        snr_db = -12.0
        st.caption("Noise-only mode: no signal injected.")

    default_steer = int(sources[0].azimuth_deg) if sources else 270
    steer_az_deg = st.slider("Steered Beam Azimuth (°)", 0, 359, default_steer, 5)

    st.header("4. Real-World Imperfections")
    non_stationary = False
    drift_deg_per_hr = 0.0
    fading_depth = 0.0
    if n_sources > 0:
        non_stationary = st.checkbox("Non-Stationary Source (Drift & Fading)", value=False)
        if non_stationary:
            drift_deg_per_hr = st.slider("Azimuth Drift Rate (°/hour)", -30.0, 30.0, 8.0, 1.0)
            fading_depth = st.slider("Power Fading Depth", 0.0, 0.9, 0.5, 0.1)

    imperfect_sensors = st.checkbox("Imperfect / Mismatched Detectors", value=False)
    gain_mismatch_pct = 0.0
    phase_mismatch_deg = 0.0
    if imperfect_sensors:
        gain_mismatch_pct = st.slider("Sensor Gain Mismatch Std (%)", 0, 40, 15, 1)
        phase_mismatch_deg = st.slider("Sensor Phase Mismatch Std (°)", 0, 60, 20, 2)

    st.header("5. Clamping & Display")
    show_clamped = st.checkbox("Show Clamped Estimator (max(0, s²) per window)", value=True)
    clamp_win_s = 200.0
    if show_clamped:
        clamp_win_s = st.slider("Clamping Window Length T_win (s)", 100, 2000, 200, 100)

    lock_y = st.checkbox("Lock Cross-Power Y-Axis (Disable Auto-Scaling)", value=False)
    y_lim = 0.15
    if lock_y:
        y_lim = st.slider("Fixed Y-Axis Limit (±)", 0.01, 0.50, 0.15, 0.01)

    st.divider()
    st.header("6. Feedback & Issues")
    st.caption("Found a bug or have a feature idea?")
    st.link_button(
        "💬 Give Feedback on GitHub",
        "https://github.com/christianswilkinson/microbarom-offdiag-demo/issues/new",
        use_container_width=True,
    )

cfg = SimConfig(
    n_sensors=n_sensors,
    median_dist_m=float(median_dist_m),
    array_seed=int(array_seed),
    noise_type=noise_type,
    wind_speed_ms=float(wind_speed_ms),
    snr_db=float(snr_db),
    sources=sources,
    steer_az_deg=float(steer_az_deg),
    obs_time_s=float(obs_time_s),
    clamp_win_s=float(clamp_win_s),
    non_stationary=non_stationary,
    drift_deg_per_hr=float(drift_deg_per_hr),
    fading_depth=float(fading_depth),
    imperfect_sensors=imperfect_sensors,
    gain_mismatch_pct=float(gain_mismatch_pct),
    phase_mismatch_deg=float(phase_mismatch_deg),
)

res = run_simulation(cfg)

# --- Row 1: Array Map, Cross-Correlation Matrix & Azimuthal Beampower ---
col_arr, col_mat, col_az = st.columns([1, 1, 1.3])

with col_arr:
    fig_arr = go.Figure()
    gains = np.abs(res["sensor_g"])
    phases_deg = np.rad2deg(np.angle(res["sensor_g"]))
    hover_txt = [
        f"S{i+1}<br>Gain: {gains[i]:.2f}x<br>Phase err: {phases_deg[i]:+.1f}°"
        for i in range(n_sensors)
    ]
    fig_arr.add_trace(
        go.Scatter(
            x=res["coords"][:, 0],
            y=res["coords"][:, 1],
            mode="markers+text",
            text=[f"S{i+1}" for i in range(n_sensors)],
            hovertext=hover_txt,
            hoverinfo="text",
            textposition="top center",
            marker=dict(
                size=10 * gains,
                color=phases_deg,
                colorscale="RdBu",
                cmin=-45,
                cmax=45,
                showscale=imperfect_sensors,
            ),
            name="Sensors",
        )
    )
    max_r = max(np.max(np.abs(res["coords"])) * 1.35, 100.0)
    for i, src in enumerate(sources):
        rad = np.deg2rad(src.azimuth_deg)
        fig_arr.add_trace(
            go.Scatter(
                x=[0, max_r * np.sin(rad)],
                y=[0, max_r * np.cos(rad)],
                mode="lines",
                line=dict(dash="dash", width=2),
                name=f"Src {i+1} ({src.azimuth_deg:.0f}°)",
            )
        )
    fig_arr.update_layout(
        title=f"Random Array (Median d = {median_dist_m} m)",
        xaxis_title="East (m)",
        yaxis_title="North (m)",
        yaxis_scaleanchor="x",
        height=380,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_arr, use_container_width=True)

with col_mat:
    labels = [f"S{i+1}" for i in range(n_sensors)]
    corr = res["corr_matrix"]
    fig_mat = go.Figure(
        data=go.Heatmap(
            z=corr,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmin=-1.0,
            zmax=1.0,
            text=np.round(corr, 3),
            texttemplate="%{text}" if n_sensors <= 10 else None,
            hovertemplate="Pair (%{x}, %{y})<br>Corr: %{z:.4f}<extra></extra>",
        )
    )
    fig_mat.update_layout(
        title="Sensor Cross-Correlation Matrix (0.20 Hz)",
        yaxis_autorange="reversed",
        height=380,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_mat, use_container_width=True)

with col_az:
    fig_az = go.Figure()
    fig_az.add_trace(
        go.Scatter(x=res["az_grid"], y=res["beam_offdiag"], name="Unclamped (Signed)", line=dict(color="#2ca02c", width=2.5))
    )
    if show_clamped:
        fig_az.add_trace(
            go.Scatter(x=res["az_grid"], y=res["beam_clamped"], name="Clamped (max(0, s²))", line=dict(color="#9467bd", width=2, dash="dash"))
        )
    for i, src in enumerate(sources):
        fig_az.add_vline(x=src.azimuth_deg, line_dash="dash", line_color="#d62728", annotation_text=f"S{i+1}")
        if non_stationary and res["total_drift_deg"] != 0.0:
            end_az = (src.azimuth_deg + res["total_drift_deg"]) % 360.0
            fig_az.add_vline(x=end_az, line_dash="dot", line_color="#ff7f0e", annotation_text=f"S{i+1} end")
    fig_az.add_vline(x=steer_az_deg, line_dash="dot", line_color="#1f77b4", annotation_text="Steer")
    fig_az.add_hline(y=0, line_color="gray", line_width=1)
    fig_az.update_layout(
        title="Azimuthal Off-Diagonal Beampower at 0.20 Hz",
        xaxis_title="Back-Azimuth (deg)",
        yaxis_title="Cross-Power",
        yaxis_range=[-y_lim, y_lim] if lock_y else None,
        height=380,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_az, use_container_width=True)

# --- Row 2: Single-Sensor PSD & Steered Off-Diagonal CSD ---
fig_spec = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.10,
    subplot_titles=(
        "Mean Single-Sensor PSD (Signal Buried)" if sources else "Mean Single-Sensor PSD (Pure Noise)",
        f"Steered Off-Diagonal Cross-Spectrum (Azimuth = {steer_az_deg}°)",
    ),
)
fig_spec.add_trace(
    go.Scatter(x=res["freqs"], y=res["psd_single"], name="Single-Sensor PSD", line=dict(color="#1f77b4")),
    row=1, col=1,
)
fig_spec.add_trace(
    go.Scatter(x=res["freqs"], y=res["csd_offdiag"], name="Unclamped (Signed) CSD", line=dict(color="#2ca02c")),
    row=2, col=1,
)
if show_clamped:
    fig_spec.add_trace(
        go.Scatter(x=res["freqs"], y=res["csd_clamped"], name="Clamped (Per-Window max(0, s²))", line=dict(color="#9467bd", dash="dash")),
        row=2, col=1,
    )
if sources:
    fig_spec.add_trace(
        go.Scatter(x=res["freqs"], y=res["true_steered_sig"], name="Ideal Stationary Signal", line=dict(color="#d62728", dash="dash")),
        row=2, col=1,
    )
if noise_type != "White (Uncorrelated)":
    fig_spec.add_trace(
        go.Scatter(x=res["freqs"], y=res["true_wind_bias"], name="Wind Coherence Bias", line=dict(color="#ff7f0e", dash="dot")),
        row=2, col=1,
    )
fig_spec.add_hline(y=0, line_color="gray", line_width=1, row=2, col=1)
fig_spec.update_yaxes(
    title_text="PSD",
    type="log" if noise_type.startswith("Kolmogorov") else "linear",
    row=1, col=1,
)
fig_spec.update_yaxes(
    title_text="Cross-Power",
    range=[-y_lim, y_lim] if lock_y else None,
    row=2, col=1,
)
fig_spec.update_xaxes(title_text="Frequency (Hz)", row=2, col=1)
fig_spec.update_layout(height=520, hovermode="x unified", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig_spec, use_container_width=True)

# --- Row 3: Sub-Window Spread & Empirical SNR Scaling ---
st.subheader("Empirical Noise Spread & SNR Scaling (from Sub-Windows at 0.20 Hz)")
c_sub1, c_sub2 = st.columns(2)

if len(res["sub_times_s"]) >= 2:
    t_sub = res["sub_times_s"]
    std_sub = res["sub_spread_std"]
    snr_sub = res["sub_emp_snr"]

    ref_std = std_sub[0] * np.sqrt(t_sub[0] / t_sub)
    ref_snr = snr_sub[0] * np.sqrt(t_sub / t_sub[0])

    with c_sub1:
        fig_std = go.Figure()
        fig_std.add_trace(go.Scatter(x=t_sub, y=std_sub, mode="lines+markers", name="Empirical Sub-Window Std"))
        fig_std.add_trace(go.Scatter(x=t_sub, y=ref_std, mode="lines", line=dict(dash="dash", color="gray"), name="1/√T Reference"))
        fig_std.update_layout(
            title="Estimator Spread (Std) vs. Sub-Window Duration",
            xaxis_title="Sub-Window Duration T_sub (s)",
            yaxis_title="Std(P_off) across Sub-Windows",
            xaxis_type="log",
            yaxis_type="log",
            height=340,
        )
        st.plotly_chart(fig_std, use_container_width=True)

    with c_sub2:
        fig_snr = go.Figure()
        fig_snr.add_trace(go.Scatter(x=t_sub, y=snr_sub, mode="lines+markers", name="Empirical |Mean| / Std", line=dict(color="#2ca02c")))
        fig_snr.add_trace(go.Scatter(x=t_sub, y=ref_snr, mode="lines", line=dict(dash="dash", color="gray"), name="√T Reference"))
        fig_snr.update_layout(
            title="Empirical Detection SNR vs. Sub-Window Duration",
            xaxis_title="Sub-Window Duration T_sub (s)",
            yaxis_title="Empirical SNR (|Mean| / Std)",
            xaxis_type="log",
            yaxis_type="log",
            height=340,
        )
        st.plotly_chart(fig_snr, use_container_width=True)
else:
    st.info("Increase Observation Time T to compute sub-window spread scaling.")
