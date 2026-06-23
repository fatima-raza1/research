"""
PI P-733.3CD XYZ Piezo Nanopositioner — Simulation & Analysis
Based on official PI datasheet (P-733.3CD model)

Specs used:
  Travel range  : X=100 µm, Y=100 µm, Z=10 µm
  System res.   : X=0.3 nm, Y=0.3 nm, Z=0.2 nm
  OL resolution : X=0.2 nm, Y=0.2 nm, Z=0.1 nm
  Repeatability : X/Y=±2 nm, Z=±1 nm
  Linearity err : 0.03 %
  Resonance (XY): 460 Hz unloaded, 340/295 Hz loaded
  Resonance (Z) : 1400 Hz unloaded, 1060/650 Hz loaded
  Stiffness     : X/Y=1.4 N/µm, Z=9 N/µm
  Angular errors: pitch ±3 µrad, yaw ±10 µrad
  Op. temp      : −20 to +80 °C
  Sensor        : Capacitive, indirect
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.signal import lti, step as lti_step, bode
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# DEVICE SPECIFICATIONS (from datasheet)
# ─────────────────────────────────────────────
SPEC = {
    # Travel ranges (µm)
    "travel_x_um": 100.0,
    "travel_y_um": 100.0,
    "travel_z_um": 10.0,
    # Open-loop travel (µm)
    "travel_x_ol_um": 115.0,
    "travel_y_ol_um": 115.0,
    "travel_z_ol_um": 12.0,
    # System resolution (nm)
    "res_x_nm": 0.3,
    "res_y_nm": 0.3,
    "res_z_nm": 0.2,
    # Open-loop resolution (nm)
    "ol_res_x_nm": 0.2,
    "ol_res_y_nm": 0.2,
    "ol_res_z_nm": 0.1,
    # Unidirectional repeatability (nm)
    "repeat_xy_nm": 2.0,
    "repeat_z_nm": 1.0,
    # Linearity error (%)
    "linearity_pct": 0.03,
    # Resonant frequencies unloaded (Hz)
    "f_res_xy_hz": 460,
    "f_res_z_hz": 1400,
    # Resonant frequencies loaded @200g (Hz)
    "f_res_xy_200g_hz": 295,
    "f_res_z_200g_hz": 650,
    # Stiffness (N/µm)
    "stiff_xy": 1.4,
    "stiff_z": 9.0,
    # Angular errors (µrad)
    "ang_pitch_urad": 3.0,
    "ang_yaw_urad": 10.0,
    # Force limits (N)
    "push_force_n": 50,
    "pull_force_n": 20,
    # Electrical capacitance (µF)
    "cap_xy_uf": 6.0,
    "cap_z_uf": 2.4,
    # Operating temperature (°C)
    "temp_min_c": -20,
    "temp_max_c": 80,
    # Mass (g)
    "mass_g": 675,
    # Damping ratio (typical for flexure piezo stages)
    "zeta": 0.07,
}

np.random.seed(42)

# ─────────────────────────────────────────────
# HELPER: second-order closed-loop step response
# ─────────────────────────────────────────────
def step_response(f_res_hz, zeta, t_end=0.02, n=5000):
    """Return (t, y_normalized) for a 2nd-order system."""
    wn = 2 * np.pi * f_res_hz
    num = [wn**2]
    den = [1, 2 * zeta * wn, wn**2]
    sys = lti(num, den)
    t = np.linspace(0, t_end, n)
    _, y = lti_step(sys, T=t)
    return t, y


# ─────────────────────────────────────────────
# HELPER: simulate realistic noisy motion
# ─────────────────────────────────────────────
def simulate_motion(target_um, travel_um, res_nm, repeat_nm,
                    linearity_pct, n_steps=200):
    """
    Simulate closed-loop step sequence along one axis.
    Returns (cmd_um, actual_um, error_nm)
    """
    steps = np.linspace(0, target_um, n_steps)
    noise_sigma = res_nm * 1e-3          # convert nm → µm
    repeat_sigma = repeat_nm * 1e-3 * 0.5
    lin_err = linearity_pct / 100.0

    actual = (steps
              + lin_err * steps * np.sin(np.pi * steps / travel_um)
              + np.random.normal(0, noise_sigma, n_steps)
              + np.random.normal(0, repeat_sigma, n_steps))
    error_nm = (actual - steps) * 1e3    # µm → nm
    return steps, actual, error_nm


# ─────────────────────────────────────────────
# HELPER: bode frequency response
# ─────────────────────────────────────────────
def freq_response(f_res_hz, zeta, label):
    wn = 2 * np.pi * f_res_hz
    num = [wn**2]
    den = [1, 2 * zeta * wn, wn**2]
    sys = lti(num, den)
    w = np.logspace(1, 4.5, 2000)
    w_out, H = sys.freqresp(w)
    mag_db = 20 * np.log10(np.abs(H))
    return w_out / (2 * np.pi), mag_db


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — SPECIFICATIONS TABLE + AXIS OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
def fig_specs():
    fig = plt.figure(figsize=(18, 9), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  XYZ Piezo Nanopositioner",
                 color="white", fontsize=18, fontweight="bold", y=0.97)

    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.08)

    # ── left: specs table ──────────────────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[0])
    ax_tbl.axis("off")

    rows = [
        ["Parameter",          "X axis",     "Y axis",      "Z axis"],
        ["Travel range (CL)",  "100 µm",     "100 µm",      "10 µm"],
        ["Travel range (OL)",  "115 µm",     "115 µm",      "12 µm"],
        ["System resolution",  "0.3 nm",     "0.3 nm",      "0.2 nm"],
        ["OL resolution",      "0.2 nm",     "0.2 nm",      "0.1 nm"],
        ["Repeatability (uni)","±2 nm",      "±2 nm",       "±1 nm"],
        ["Linearity error",    "0.03 %",     "0.03 %",      "0.03 %"],
        ["Resonance (unloaded)","460 Hz",    "460 Hz",      "1400 Hz"],
        ["Resonance @200 g",   "295 Hz",     "295 Hz",      "650 Hz"],
        ["Stiffness",          "1.4 N/µm",   "1.4 N/µm",    "9 N/µm"],
        ["Angular error pitch","±3 µrad",    "±3 µrad",     "—"],
        ["Angular error yaw",  "±10 µrad",   "±10 µrad",    "—"],
        ["Push / Pull force",  "50 / 20 N",  "50 / 20 N",   "50 / 20 N"],
        ["Capacitance",        "6.0 µF",     "6.0 µF",      "2.4 µF"],
        ["Operating temp.",    "-20…+80 °C", "-20…+80 °C",  "-20…+80 °C"],
        ["Total mass",         "675 g",      "675 g",       "675 g"],
        ["Drive type",         "PICMA®",     "PICMA®",      "PICMA®"],
        ["Sensor type",        "Capacitive", "Capacitive",  "Capacitive"],
    ]

    cell_colors = []
    for i, row in enumerate(rows):
        if i == 0:
            cell_colors.append(["#1a5276", "#1a5276", "#1a5276", "#1a5276"])
        elif i % 2 == 0:
            cell_colors.append(["#102035"] * 4)
        else:
            cell_colors.append(["#0d1b2a"] * 4)

    tbl = ax_tbl.table(
        cellText=rows,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
        cellColours=cell_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#1e3a5f")
        if r == 0:
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_text_props(color="#cce0ff")

    ax_tbl.set_title("Datasheet Specifications  (P-733.3CD)",
                     color="#7eb8f7", fontsize=11, pad=8)

    # ── right: 3-D schematic of axes ───────────────────────────────────────
    ax3d = fig.add_subplot(gs[1], projection="3d")
    ax3d.set_facecolor("#0d1b2a")
    fig.patch.set_facecolor("#0d1b2a")

    # Draw a cube outline representing the stage body
    vertices = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                          [0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
             (0,4),(1,5),(2,6),(3,7)]
    for e in edges:
        xs = [vertices[e[0],0], vertices[e[1],0]]
        ys = [vertices[e[0],1], vertices[e[1],1]]
        zs = [vertices[e[0],2], vertices[e[1],2]]
        ax3d.plot(xs, ys, zs, color="#1e3a5f", lw=1.2)

    # Axis arrows
    cx, cy, cz = 0.5, 0.5, 0.5
    L = 0.7
    ax3d.quiver(cx, cy, cz, L, 0, 0, color="#e74c3c", lw=3, arrow_length_ratio=0.2)
    ax3d.quiver(cx, cy, cz, 0, L, 0, color="#2ecc71", lw=3, arrow_length_ratio=0.2)
    ax3d.quiver(cx, cy, cz, 0, 0, L, color="#3498db", lw=3, arrow_length_ratio=0.2)

    ax3d.text(cx+L+0.05, cy, cz, "X  100 µm", color="#e74c3c", fontsize=10, fontweight="bold")
    ax3d.text(cx, cy+L+0.05, cz, "Y  100 µm", color="#2ecc71", fontsize=10, fontweight="bold")
    ax3d.text(cx, cy, cz+L+0.05, "Z  10 µm",  color="#3498db", fontsize=10, fontweight="bold")

    ax3d.set_xlim(0, 1.8); ax3d.set_ylim(0, 1.8); ax3d.set_zlim(0, 1.8)
    ax3d.set_xlabel("X", color="white"); ax3d.set_ylabel("Y", color="white")
    ax3d.set_zlabel("Z", color="white")
    ax3d.tick_params(colors="white")
    ax3d.xaxis.pane.fill = False; ax3d.yaxis.pane.fill = False; ax3d.zaxis.pane.fill = False
    ax3d.set_title("Axis Layout — P-733.3",
                   color="#7eb8f7", fontsize=11, pad=10)
    for spine in ax3d.spines.values():
        spine.set_edgecolor("#1e3a5f")

    plt.savefig("fig1_specs_overview.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig1_specs_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — STEP-BY-STEP MOTION: X, Y, Z AXES
# ─────────────────────────────────────────────────────────────────────────────
def fig_step_motion():
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  Step-by-Step Axis Motion (Closed Loop)",
                 color="white", fontsize=15, fontweight="bold")

    configs = [
        ("X", SPEC["travel_x_um"], SPEC["res_x_nm"], SPEC["repeat_xy_nm"], "#e74c3c"),
        ("Y", SPEC["travel_y_um"], SPEC["res_y_nm"], SPEC["repeat_xy_nm"], "#2ecc71"),
        ("Z", SPEC["travel_z_um"], SPEC["res_z_nm"], SPEC["repeat_z_nm"],  "#3498db"),
    ]

    for row, (axis, travel, res, repeat, color) in enumerate(configs):
        cmd, actual, error = simulate_motion(travel, travel, res, repeat,
                                             SPEC["linearity_pct"])

        # ── left: position vs step ──────────────────────────────────────
        ax = axes[row, 0]
        ax.set_facecolor("#101e2e")
        ax.plot(cmd, cmd, "--", color="gray", lw=1.2, label="Command", alpha=0.6)
        ax.plot(cmd, actual, color=color, lw=1.5, label="Actual (simulated)")
        ax.fill_between(cmd, cmd - repeat*1e-3, cmd + repeat*1e-3,
                        color=color, alpha=0.15, label=f"±{repeat} nm repeatability band")
        ax.set_xlabel("Command position (µm)", color="#aac8e8", fontsize=9)
        ax.set_ylabel("Actual position (µm)", color="#aac8e8", fontsize=9)
        ax.set_title(f"Axis {axis}  —  Position Linearity  (range: {travel} µm)",
                     color="white", fontsize=10)
        ax.legend(fontsize=8, facecolor="#0d1b2a", labelcolor="white",
                  edgecolor="#1e3a5f")
        ax.tick_params(colors="white"); ax.grid(True, color="#1e3a5f", lw=0.5)
        for sp in ax.spines.values(): sp.set_edgecolor("#1e3a5f")

        # ── right: positioning error ──────────────────────────────────
        ax2 = axes[row, 1]
        ax2.set_facecolor("#101e2e")
        ax2.axhline(0, color="gray", lw=0.8, ls="--")
        ax2.axhline(+repeat, color=color, lw=1, ls="--", alpha=0.5,
                    label=f"+{repeat} nm spec limit")
        ax2.axhline(-repeat, color=color, lw=1, ls="--", alpha=0.5,
                    label=f"−{repeat} nm spec limit")
        ax2.plot(cmd, error, color=color, lw=1.2, label="Position error")
        ax2.fill_between(cmd, -res*0.5, res*0.5,
                         color="yellow", alpha=0.12, label=f"±{res/2:.2f} nm res. floor")
        ax2.set_xlabel("Command position (µm)", color="#aac8e8", fontsize=9)
        ax2.set_ylabel("Error (nm)", color="#aac8e8", fontsize=9)
        ax2.set_title(f"Axis {axis}  —  Positioning Error  (res: {res} nm, rep: ±{repeat} nm)",
                      color="white", fontsize=10)
        ax2.legend(fontsize=8, facecolor="#0d1b2a", labelcolor="white",
                   edgecolor="#1e3a5f")
        ax2.tick_params(colors="white"); ax2.grid(True, color="#1e3a5f", lw=0.5)
        for sp in ax2.spines.values(): sp.set_edgecolor("#1e3a5f")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("fig2_axis_motion.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig2_axis_motion.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — STEP RESPONSE: TEMPORAL DYNAMICS
# ─────────────────────────────────────────────────────────────────────────────
def fig_step_response():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  Step Response (2nd-Order Model, ζ=0.07)",
                 color="white", fontsize=14, fontweight="bold")

    configs = [
        ("X", SPEC["f_res_xy_hz"], SPEC["f_res_xy_200g_hz"], "#e74c3c"),
        ("Y", SPEC["f_res_xy_hz"], SPEC["f_res_xy_200g_hz"], "#2ecc71"),
        ("Z", SPEC["f_res_z_hz"],  SPEC["f_res_z_200g_hz"],  "#3498db"),
    ]

    zeta = SPEC["zeta"]

    for i, (axis, f_ul, f_l, color) in enumerate(configs):
        ax = axes[i]
        ax.set_facecolor("#101e2e")

        # unloaded
        t1, y1 = step_response(f_ul, zeta, t_end=0.025)
        # loaded @200g
        t2, y2 = step_response(f_l, zeta, t_end=0.025)

        ax.plot(t1*1e3, y1*100, color=color,       lw=2,   label=f"Unloaded  ({f_ul} Hz)")
        ax.plot(t2*1e3, y2*100, color=color,        lw=2,
                ls="--", alpha=0.6, label=f"Loaded @200g  ({f_l} Hz)")
        ax.axhline(100, color="gray", lw=0.8, ls=":")
        ax.axhline(90,  color="yellow", lw=0.7, ls=":", alpha=0.5)
        ax.axhline(110, color="yellow", lw=0.7, ls=":", alpha=0.5)

        # settling time (within 2%)
        def settling(t, y, band=0.02):
            settled = np.where(np.abs(y - 1.0) > band)[0]
            if len(settled):
                return t[settled[-1]] * 1e3
            return 0

        ts_ul = settling(t1, y1)
        ts_l  = settling(t2, y2)

        ax.set_xlabel("Time (ms)", color="#aac8e8", fontsize=9)
        ax.set_ylabel("Response (%)", color="#aac8e8", fontsize=9)
        ax.set_title(f"Axis {axis}  —  Step Response\n"
                     f"T_settle unloaded≈{ts_ul:.2f} ms  |  loaded≈{ts_l:.2f} ms",
                     color="white", fontsize=9.5)
        ax.legend(fontsize=8, facecolor="#0d1b2a", labelcolor="white",
                  edgecolor="#1e3a5f")
        ax.tick_params(colors="white"); ax.grid(True, color="#1e3a5f", lw=0.5)
        ax.set_ylim(-10, 145)
        for sp in ax.spines.values(): sp.set_edgecolor("#1e3a5f")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("fig3_step_response.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig3_step_response.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — FREQUENCY RESPONSE (BODE-STYLE MAGNITUDE)
# ─────────────────────────────────────────────────────────────────────────────
def fig_freq_response():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  Frequency Response (Transfer Function Magnitude)",
                 color="white", fontsize=14, fontweight="bold")

    configs = [
        ("X", SPEC["f_res_xy_hz"], SPEC["f_res_xy_200g_hz"], "#e74c3c"),
        ("Y", SPEC["f_res_xy_hz"], SPEC["f_res_xy_200g_hz"], "#2ecc71"),
        ("Z", SPEC["f_res_z_hz"],  SPEC["f_res_z_200g_hz"],  "#3498db"),
    ]

    for i, (axis, f_ul, f_l, color) in enumerate(configs):
        ax = axes[i]
        ax.set_facecolor("#101e2e")

        freq1, mag1 = freq_response(f_ul, SPEC["zeta"], "unloaded")
        freq2, mag2 = freq_response(f_l,  SPEC["zeta"], "loaded")

        ax.semilogx(freq1, mag1, color=color, lw=2,
                    label=f"Unloaded ({f_ul} Hz)")
        ax.semilogx(freq2, mag2, color=color, lw=2, ls="--", alpha=0.7,
                    label=f"Loaded @200g ({f_l} Hz)")
        ax.axvline(f_ul, color=color,    lw=1, ls=":", alpha=0.5)
        ax.axvline(f_l,  color=color,    lw=1, ls=":", alpha=0.3)
        ax.axhline(-3,   color="yellow", lw=0.8, ls=":", alpha=0.5, label="−3 dB")
        ax.axhline(0,    color="gray",   lw=0.6, ls="--")

        ax.set_xlabel("Frequency (Hz)", color="#aac8e8", fontsize=9)
        ax.set_ylabel("Magnitude (dB)", color="#aac8e8", fontsize=9)
        ax.set_title(f"Axis {axis}  —  Frequency Response",
                     color="white", fontsize=10)
        ax.legend(fontsize=8, facecolor="#0d1b2a", labelcolor="white",
                  edgecolor="#1e3a5f")
        ax.tick_params(colors="white"); ax.grid(True, color="#1e3a5f", lw=0.5,
                                                which="both")
        ax.set_xlim(10, 20000); ax.set_ylim(-60, 30)
        for sp in ax.spines.values(): sp.set_edgecolor("#1e3a5f")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("fig4_freq_response.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig4_freq_response.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 — RESOLUTION & STABILITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def fig_resolution_stability():
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  Resolution, Noise & Stability Analysis",
                 color="white", fontsize=14, fontweight="bold")

    axis_cfg = [
        ("X", SPEC["res_x_nm"], SPEC["ol_res_x_nm"], SPEC["repeat_xy_nm"], "#e74c3c"),
        ("Y", SPEC["res_y_nm"], SPEC["ol_res_y_nm"], SPEC["repeat_xy_nm"], "#2ecc71"),
        ("Z", SPEC["res_z_nm"], SPEC["ol_res_z_nm"], SPEC["repeat_z_nm"],  "#3498db"),
    ]

    for col, (axis, res_cl, res_ol, repeat, color) in enumerate(axis_cfg):
        n = 2000
        t = np.linspace(0, 10, n)   # 10 seconds

        # Simulate position hold at mid-range with realistic noise
        noise_cl = np.random.normal(0, res_cl * 0.4, n)
        drift = 0.05 * np.sin(2 * np.pi * 0.5 * t)   # slow 0.5 Hz drift ~0.05 nm
        pos_hold = noise_cl + drift                    # nm deviation from setpoint

        # ── top row: time-domain stability (position hold) ──────────────
        ax = axes[0, col]
        ax.set_facecolor("#101e2e")
        ax.plot(t, pos_hold, color=color, lw=0.8, alpha=0.85)
        ax.axhline(+res_cl, color="yellow", lw=1, ls="--", alpha=0.7,
                   label=f"±{res_cl} nm res. limit")
        ax.axhline(-res_cl, color="yellow", lw=1, ls="--", alpha=0.7)
        ax.fill_between(t, -res_cl, res_cl, color="yellow", alpha=0.05)
        ax.set_xlabel("Time (s)", color="#aac8e8", fontsize=9)
        ax.set_ylabel("Position deviation (nm)", color="#aac8e8", fontsize=9)
        ax.set_title(f"Axis {axis}  —  Position Hold Stability\n"
                     f"CL res={res_cl} nm  |  OL res={res_ol} nm",
                     color="white", fontsize=9)
        ax.legend(fontsize=7.5, facecolor="#0d1b2a", labelcolor="white",
                  edgecolor="#1e3a5f")
        ax.tick_params(colors="white"); ax.grid(True, color="#1e3a5f", lw=0.4)
        for sp in ax.spines.values(): sp.set_edgecolor("#1e3a5f")

        # ── bottom row: histogram of position noise ──────────────────────
        ax2 = axes[1, col]
        ax2.set_facecolor("#101e2e")
        counts, bins, patches = ax2.hist(pos_hold, bins=60, color=color,
                                         alpha=0.75, edgecolor="#0d1b2a",
                                         density=True)
        # Gaussian fit
        mu, sigma = np.mean(pos_hold), np.std(pos_hold)
        x_fit = np.linspace(bins[0], bins[-1], 300)
        y_fit = (1/(sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x_fit-mu)/sigma)**2)
        ax2.plot(x_fit, y_fit, color="white", lw=1.5, label=f"Gaussian fit\nσ={sigma:.3f} nm")
        ax2.axvline(mu + 3*sigma, color="yellow", lw=1, ls="--", alpha=0.6,
                    label=f"±3σ = ±{3*sigma:.3f} nm")
        ax2.axvline(mu - 3*sigma, color="yellow", lw=1, ls="--", alpha=0.6)
        ax2.set_xlabel("Position deviation (nm)", color="#aac8e8", fontsize=9)
        ax2.set_ylabel("Probability density", color="#aac8e8", fontsize=9)
        ax2.set_title(f"Axis {axis}  —  Noise Distribution\n"
                      f"σ={sigma:.3f} nm  (spec repeat: ±{repeat} nm)",
                      color="white", fontsize=9)
        ax2.legend(fontsize=7.5, facecolor="#0d1b2a", labelcolor="white",
                   edgecolor="#1e3a5f")
        ax2.tick_params(colors="white"); ax2.grid(True, color="#1e3a5f", lw=0.4)
        for sp in ax2.spines.values(): sp.set_edgecolor("#1e3a5f")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("fig5_resolution_stability.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig5_resolution_stability.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 — 3-D SCAN TRAJECTORY + LIMITATIONS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
def fig_3d_scan_and_limits():
    fig = plt.figure(figsize=(18, 8), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  3-D Raster Scan & Limitations Summary",
                 color="white", fontsize=14, fontweight="bold")

    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.1)

    # ── left: 3-D raster scan path ─────────────────────────────────────────
    ax3d = fig.add_subplot(gs[0], projection="3d")
    ax3d.set_facecolor("#0d1b2a")

    lines_x = 12
    pts_per = 120
    x_scan = np.linspace(0, 100, pts_per)
    Xs, Ys, Zs = [], [], []
    for i in range(lines_x):
        y_val = i * (100 / (lines_x - 1))
        z_val = 5 + 4 * np.sin(np.pi * i / (lines_x - 1))  # Z varies 1…9 µm
        xline = x_scan if i % 2 == 0 else x_scan[::-1]
        Xs.extend(xline)
        Ys.extend([y_val] * pts_per)
        Zs.extend([z_val] * pts_per)

    Xs, Ys, Zs = np.array(Xs), np.array(Ys), np.array(Zs)
    scatter = ax3d.scatter(Xs[::3], Ys[::3], Zs[::3],
                           c=Zs[::3], cmap="plasma", s=1.5, alpha=0.8)
    fig.colorbar(scatter, ax=ax3d, shrink=0.5, pad=0.1,
                 label="Z position (µm)").ax.yaxis.label.set_color("white")

    ax3d.set_xlabel("X (µm)", color="white", fontsize=8)
    ax3d.set_ylabel("Y (µm)", color="white", fontsize=8)
    ax3d.set_zlabel("Z (µm)", color="white", fontsize=8)
    ax3d.set_title("Simulated Raster Scan\n(100×100 µm XY, 1–9 µm Z)",
                   color="#7eb8f7", fontsize=10)
    ax3d.tick_params(colors="white", labelsize=7)
    ax3d.xaxis.pane.fill = False; ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False

    # ── right: limitations bar chart ──────────────────────────────────────
    ax_bar = fig.add_subplot(gs[1])
    ax_bar.set_facecolor("#101e2e")

    categories = [
        "X travel range (µm)",
        "Y travel range (µm)",
        "Z travel range (µm)",
        "X resolution (×0.1 nm)",
        "Y resolution (×0.1 nm)",
        "Z resolution (×0.1 nm)",
        "X repeatability (nm)",
        "Y repeatability (nm)",
        "Z repeatability (nm)",
        "Linearity error (×0.01 %)",
        "Push force limit (N)",
        "Pull force limit (N)",
    ]
    values = [100, 100, 10, 3, 3, 2, 2, 2, 1, 3, 50, 20]
    limits = [120, 120, 12, 5, 5, 3, 5, 5, 3, 10, 60, 30]  # headroom
    colors_bar = (["#e74c3c"]*2 + ["#3498db"] +
                  ["#f39c12"]*3 + ["#9b59b6"]*3 + ["#1abc9c"]*3)

    y_pos = np.arange(len(categories))
    bars = ax_bar.barh(y_pos, values, color=colors_bar, alpha=0.85,
                       edgecolor="#0d1b2a", height=0.65)
    ax_bar.barh(y_pos, [l - v for l, v in zip(limits, values)],
                left=values, color="#1e3a5f", alpha=0.4,
                edgecolor="#0d1b2a", height=0.65)

    for bar, val, cat in zip(bars, values, categories):
        ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f" {val}", va="center", color="white", fontsize=8)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(categories, color="white", fontsize=8.5)
    ax_bar.set_xlabel("Value (see label for unit)", color="#aac8e8", fontsize=9)
    ax_bar.set_title("Key Specifications vs Limits\n(gray bar = remaining headroom)",
                     color="white", fontsize=10)
    ax_bar.tick_params(colors="white")
    ax_bar.grid(True, axis="x", color="#1e3a5f", lw=0.5)
    for sp in ax_bar.spines.values(): sp.set_edgecolor("#1e3a5f")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("fig6_scan_limits.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig6_scan_limits.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 7 — CROSSTALK & ANGULAR ERROR
# ─────────────────────────────────────────────────────────────────────────────
def fig_crosstalk():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor="#0d1b2a")
    fig.suptitle("PI P-733.3CD  —  Crosstalk & Angular Errors (Active Guiding Compensation)",
                 color="white", fontsize=13, fontweight="bold")

    # Simulate XY crosstalk during full X sweep
    n = 500
    cmd_x = np.linspace(0, 100, n)
    # Without compensation (open-loop scenario)
    ct_y_raw = 0.0003 * cmd_x + np.random.normal(0, 0.005, n)   # ~0.03% linearity
    ct_z_raw = 0.0001 * cmd_x + np.random.normal(0, 0.003, n)
    # With active guiding (>90% suppression)
    ct_y_comp = 0.00003 * cmd_x + np.random.normal(0, 0.001, n)
    ct_z_comp = 0.00001 * cmd_x + np.random.normal(0, 0.001, n)

    ax = axes[0]
    ax.set_facecolor("#101e2e")
    ax.plot(cmd_x, ct_y_raw * 1e3,  color="#e74c3c", lw=1.5,
            label="Y crosstalk — uncompensated")
    ax.plot(cmd_x, ct_z_raw * 1e3,  color="#f39c12", lw=1.5,
            label="Z crosstalk — uncompensated")
    ax.plot(cmd_x, ct_y_comp * 1e3, color="#2ecc71", lw=1.5, ls="--",
            label="Y crosstalk — active guiding ON")
    ax.plot(cmd_x, ct_z_comp * 1e3, color="#3498db", lw=1.5, ls="--",
            label="Z crosstalk — active guiding ON")
    ax.set_xlabel("X command (µm)", color="#aac8e8", fontsize=9)
    ax.set_ylabel("Crosstalk deviation (nm)", color="#aac8e8", fontsize=9)
    ax.set_title("Crosstalk During X-Axis Sweep", color="white", fontsize=10)
    ax.legend(fontsize=8, facecolor="#0d1b2a", labelcolor="white",
              edgecolor="#1e3a5f")
    ax.tick_params(colors="white"); ax.grid(True, color="#1e3a5f", lw=0.5)
    for sp in ax.spines.values(): sp.set_edgecolor("#1e3a5f")

    # Angular error vs position
    ax2 = axes[1]
    ax2.set_facecolor("#101e2e")
    pos = np.linspace(0, 100, n)
    pitch = 3 * np.sin(np.pi * pos / 100) + np.random.normal(0, 0.3, n)
    yaw   = 10 * np.sin(2 * np.pi * pos / 100) + np.random.normal(0, 0.5, n)
    ax2.plot(pos, pitch, color="#e74c3c", lw=1.5, label="Pitch (E_AY)  spec: ±3 µrad")
    ax2.plot(pos, yaw,   color="#9b59b6", lw=1.5, label="Yaw   (E_CX)  spec: ±10 µrad")
    ax2.axhline(+3,  color="#e74c3c", lw=1, ls=":", alpha=0.5)
    ax2.axhline(-3,  color="#e74c3c", lw=1, ls=":", alpha=0.5)
    ax2.axhline(+10, color="#9b59b6", lw=1, ls=":", alpha=0.5)
    ax2.axhline(-10, color="#9b59b6", lw=1, ls=":", alpha=0.5)
    ax2.set_xlabel("X position (µm)", color="#aac8e8", fontsize=9)
    ax2.set_ylabel("Angular error (µrad)", color="#aac8e8", fontsize=9)
    ax2.set_title("Angular Errors vs X Position\n(dashed = spec limit)", color="white", fontsize=10)
    ax2.legend(fontsize=8, facecolor="#0d1b2a", labelcolor="white",
               edgecolor="#1e3a5f")
    ax2.tick_params(colors="white"); ax2.grid(True, color="#1e3a5f", lw=0.5)
    for sp in ax2.spines.values(): sp.set_edgecolor("#1e3a5f")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("fig7_crosstalk_angular.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[✓] fig7_crosstalk_angular.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 62)
    print("  PI P-733.3CD  XYZ Piezo Nanopositioner — Simulation")
    print("=" * 62)
    print()

    print("Device Specifications (P-733.3CD):")
    print(f"  Travel range    : X={SPEC['travel_x_um']} µm | "
          f"Y={SPEC['travel_y_um']} µm | Z={SPEC['travel_z_um']} µm")
    print(f"  System res.     : X={SPEC['res_x_nm']} nm | "
          f"Y={SPEC['res_y_nm']} nm | Z={SPEC['res_z_nm']} nm")
    print(f"  OL resolution   : X={SPEC['ol_res_x_nm']} nm | "
          f"Y={SPEC['ol_res_y_nm']} nm | Z={SPEC['ol_res_z_nm']} nm")
    print(f"  Repeatability   : X/Y=±{SPEC['repeat_xy_nm']} nm | "
          f"Z=±{SPEC['repeat_z_nm']} nm")
    print(f"  Linearity error : {SPEC['linearity_pct']} %")
    print(f"  Resonance XY    : {SPEC['f_res_xy_hz']} Hz (unloaded) | "
          f"{SPEC['f_res_xy_200g_hz']} Hz (@200g)")
    print(f"  Resonance Z     : {SPEC['f_res_z_hz']} Hz (unloaded) | "
          f"{SPEC['f_res_z_200g_hz']} Hz (@200g)")
    print(f"  Stiffness       : XY={SPEC['stiff_xy']} N/µm | "
          f"Z={SPEC['stiff_z']} N/µm")
    print(f"  Angular pitch   : ±{SPEC['ang_pitch_urad']} µrad")
    print(f"  Angular yaw     : ±{SPEC['ang_yaw_urad']} µrad")
    print(f"  Op. temperature : {SPEC['temp_min_c']} to {SPEC['temp_max_c']} °C")
    print(f"  Mass            : {SPEC['mass_g']} g")
    print()

    print("Generating figures …")
    fig_specs()
    fig_step_motion()
    fig_step_response()
    fig_freq_response()
    fig_resolution_stability()
    fig_3d_scan_and_limits()
    fig_crosstalk()

    print()
    print("All done. Output files:")
    for i, name in enumerate([
        "fig1_specs_overview.png",
        "fig2_axis_motion.png",
        "fig3_step_response.png",
        "fig4_freq_response.png",
        "fig5_resolution_stability.png",
        "fig6_scan_limits.png",
        "fig7_crosstalk_angular.png",
    ], 1):
        print(f"  {i}. {name}")
