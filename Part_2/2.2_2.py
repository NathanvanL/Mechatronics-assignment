
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# ============================================================
# STEP 1: LOAD THE DESIGN PLANT
# ============================================================

data = pd.read_csv("MSD2026_Plant_Coefficients.csv")

# Sort coefficients by descending power of s
data = data.sort_values("s_power", ascending=False)

# Extract numerator and denominator
num = data["numerator"].to_numpy(dtype=float)
den = data["denominator"].to_numpy(dtype=float)

# Remove leading zeros from numerator
num = np.trim_zeros(num, trim="f")

# Normalize transfer function
if den[0] == 0:
    raise ValueError("Leading denominator coefficient cannot be zero.")

num = num / den[0]
den = den / den[0]

# Extract delay and sample time
Td = data["input_delay_s"].iloc[0]
Ts = data["sample_time_s"].iloc[0]

# Construct continuous-time transfer function
P = signal.TransferFunction(num, den)


# ============================================================
# STEP 2: INITIAL PID CONTROLLER DESIGN
# ============================================================

# ------------------------------------------------------------
# 2.1 Desired crossover frequency
# ------------------------------------------------------------

# Initial test value
fc = 500.0  # Hz

# Convert crossover frequency to rad/s
wc = 2 * np.pi * fc

# ------------------------------------------------------------
# 2.2 Calculate PID frequencies using lecture rules
# ------------------------------------------------------------

fi = fc / 5 +2
fd = fc / 3
ft = 3 * fc

# Convert frequencies to rad/s
wi = 2 * np.pi * fi
wd = 2 * np.pi * fd
wt = 2 * np.pi * ft


# ------------------------------------------------------------
# 2.3 Calculate plant magnitude at crossover frequency
# ------------------------------------------------------------

_, Hc = signal.freqresp(P, w=[wc])

plant_magnitude = np.abs(Hc[0])

# PID proportional gain from lecture (Session 6, page 38)
kp = 1.4/(3 * plant_magnitude)

# ------------------------------------------------------------
# 2.4 Construct PID transfer function
# ------------------------------------------------------------

# C(s) = kp * (1 + wi/s) * (1 + s/wd)/(1 + s/wt)

# Expanded numerator and denominator:
#
# C(s) = kp * (wt/wd) *
#        (s + wi)(s + wd)
#        ----------------
#             s(s + wt)

controller_num = (
    kp * (wt / wd)
    * np.polymul([1, wi], [1, wd])
)

controller_den = np.polymul(
    [1, 0],
    [1, wt]
)

# Create continuous-time controller
C = signal.TransferFunction(
    controller_num,
    controller_den
)

# ------------------------------------------------------------
# 2.5 Calculate controller frequency response
# ------------------------------------------------------------

# Frequency range in Hz
f = np.logspace(-1, 5, 50000)

# Convert to rad/s
w = 2 * np.pi * f

# Complex frequency variable
s = 1j * w

# Plant frequency response
_, H = signal.freqresp(P, w=w)

# Include exact input delay
H_total = H * np.exp(-1j * w * Td)

# Controller frequency response
_, C_response = signal.freqresp(C, w=w)

# Open-loop response
L = H_total * C_response

# ============================================================
# STEP 3: OPEN-LOOP FREQUENCY RESPONSE
# ============================================================

# Open-loop magnitude in dB
L_magnitude_db = 20 * np.log10(np.abs(L))

# Open-loop phase in degrees
L_phase_deg = np.unwrap(np.angle(L)) * 180 / np.pi

# Plant phase including input delay
P_phase_deg = np.unwrap(np.angle(H_total)) * 180 / np.pi


# ============================================================
# CHECK 3A: OPEN-LOOP BODE PLOT
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(10, 8),
    sharex=True
)

# Magnitude
ax1.semilogx(f, L_magnitude_db)
ax1.axhline(0, color="red", linestyle="--")

ax1.set_ylabel("Magnitude [dB]")
ax1.set_title("Open-loop Bode Plot")
ax1.grid(True, which="both")

# Phase
ax2.semilogx(f, L_phase_deg)
ax2.axhline(-180, color="red", linestyle="--")

ax2.set_xlabel("Frequency [Hz]")
ax2.set_ylabel("Phase [degrees]")
ax2.grid(True, which="both")

plt.tight_layout()
plt.savefig("Bode_Open_Loop.png", dpi=300)
plt.show()


# ============================================================
# CHECK 3B: PLANT PHASE AND BANDWIDTH LIMIT
# ============================================================

plt.figure(figsize=(10, 5))

plt.semilogx(
    f,
    P_phase_deg,
    label="Plant phase including input delay"
)

# Approximate phase limit from lecture
plt.axhline(
    -200,
    color="red",
    linestyle="--",
    label="Approximate PID bandwidth limit (-200 degrees)"
)

plt.axvline(
    fc,
    color="green",
    linestyle=":",
    label=f"Initial target: {fc:.0f} Hz"
)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Phase [degrees]")
plt.title("Plant Phase and Theoretical Bandwidth Limitation")
plt.grid(True, which="both")
plt.legend()

plt.tight_layout()
plt.savefig("Plant_Phase_Limit.png", dpi=300)
plt.show()


# ============================================================
# CHECK 3C: PRINT PHASE AT TARGET FREQUENCY
# ============================================================

plant_phase_at_fc = np.interp(
    np.log10(fc),
    np.log10(f),
    P_phase_deg
)

open_loop_phase_at_fc = np.interp(
    np.log10(fc),
    np.log10(f),
    L_phase_deg
)

print("\nOPEN-LOOP ANALYSIS")
print("-----------------")

print(f"Plant phase at {fc:.1f} Hz: "
      f"{plant_phase_at_fc:.2f} degrees")

print(f"Open-loop phase at {fc:.1f} Hz: "
      f"{open_loop_phase_at_fc:.2f} degrees")


# ============================================================
# STEP 3: IMPROVED OPEN-LOOP BODE PLOT
# ============================================================

L_magnitude_db = 20 * np.log10(np.abs(L))
L_phase_deg = np.unwrap(np.angle(L)) * 180 / np.pi

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(11, 8),
    sharex=True
)

# Magnitude
ax1.semilogx(f, L_magnitude_db)
ax1.axhline(0, color="red", linestyle="--", label="0 dB")
ax1.axvline(fc, color="green", linestyle=":", label="Target: 500 Hz")

ax1.set_ylabel("Magnitude [dB]")
ax1.set_title("Open-loop Bode Plot")
ax1.grid(True, which="both")
ax1.legend()

# Phase
ax2.semilogx(f, L_phase_deg)

ax2.axhline(-180, color="red", linestyle="--", label="-180 degrees")
ax2.axvline(fc, color="green", linestyle=":", label="Target: 500 Hz")

ax2.set_xlabel("Frequency [Hz]")
ax2.set_ylabel("Phase [degrees]")

# IMPORTANT: Zoom into the frequency range of interest
ax2.set_ylim(-360, 30)
ax2.set_xlim(0.1, 3000)

ax2.grid(True, which="both")
ax2.legend()

plt.tight_layout()
plt.savefig("Bode_Open_Loop_Zoomed.png", dpi=300)
plt.show()


# ============================================================
# STEP 4: GAIN CROSSOVER ANALYSIS
# ============================================================

print("\nGAIN CROSSOVER ANALYSIS")
print("-----------------------")

gain_crossings = []

for i in range(len(f) - 1):

    y1 = L_magnitude_db[i]
    y2 = L_magnitude_db[i+1]

    if y1 * y2 < 0:

        fraction = -y1 / (y2 - y1)

        log_fc = (
            np.log10(f[i])
            + fraction * (
                np.log10(f[i+1]) - np.log10(f[i])
            )
        )

        fc_cross = 10**log_fc

        phase_cross = np.interp(
            np.log10(fc_cross),
            np.log10(f),
            L_phase_deg
        )

        PM = 180 + phase_cross

        gain_crossings.append(fc_cross)

        print(f"\nFrequency: {fc_cross:.2f} Hz")
        print(f"Phase: {phase_cross:.2f} degrees")
        print(f"Phase margin: {PM:.2f} degrees")

print(f"\nTotal gain crossovers: {len(gain_crossings)}")


# ============================================================
# STEP 4: STABILITY AND ROBUSTNESS
# ============================================================

# ------------------------------------------------------------
# 4.1 PHASE MARGIN AT ALL GAIN CROSSOVERS
# ------------------------------------------------------------

print("\nPHASE MARGIN")
print("------------")

gain_crossings = []

for i in range(len(f) - 1):

    y1 = L_magnitude_db[i]
    y2 = L_magnitude_db[i + 1]

    if y1 * y2 < 0:

        fraction = -y1 / (y2 - y1)

        log_fc = (
            np.log10(f[i])
            + fraction * (
                np.log10(f[i + 1]) - np.log10(f[i])
            )
        )

        fc_cross = 10**log_fc

        phase_cross = np.interp(
            np.log10(fc_cross),
            np.log10(f),
            L_phase_deg
        )

        PM = 180 + phase_cross

        gain_crossings.append(fc_cross)

        print(
            f"Frequency: {fc_cross:.2f} Hz | "
            f"Phase: {phase_cross:.2f} degrees | "
            f"PM: {PM:.2f} degrees"
        )


# ------------------------------------------------------------
# 4.2 GAIN MARGIN AT ALL PHASE CROSSOVERS
# ------------------------------------------------------------

print("\nGAIN MARGIN")
print("-----------")

phase_crossings = []

# Phase crossover levels: -180, -540, -900 degrees, etc.
phase_targets = np.arange(
    -180,
    L_phase_deg.min() - 1,
    -360
)

for target_phase in phase_targets:

    for i in range(len(f) - 1):

        y1 = L_phase_deg[i] - target_phase
        y2 = L_phase_deg[i + 1] - target_phase

        if y1 * y2 < 0:

            fraction = -y1 / (y2 - y1)

            log_fpc = (
                np.log10(f[i])
                + fraction * (
                    np.log10(f[i + 1]) - np.log10(f[i])
                )
            )

            fpc = 10**log_fpc

            magnitude_at_fpc = np.interp(
                np.log10(fpc),
                np.log10(f),
                L_magnitude_db
            )

            GM_db = -magnitude_at_fpc

            phase_crossings.append((fpc, GM_db))

            print(
                f"Frequency: {fpc:.2f} Hz | "
                f"GM: {GM_db:.2f} dB"
            )


# ------------------------------------------------------------
# 4.3 MODULUS MARGIN
# ------------------------------------------------------------

print("\nMODULUS MARGIN")
print("--------------")

# Distance from Nyquist curve to critical point -1 + j0
distance = np.abs(1 + L)

# Minimum distance
MM = np.min(distance)

# Frequency where minimum distance occurs
idx_MM = np.argmin(distance)

worst_frequency = f[idx_MM]

# Peak sensitivity
Ms = 1 / MM

Ms_db = 20 * np.log10(Ms)

print(f"Modulus margin: {MM:.4f}")
print(f"Peak sensitivity: {Ms:.4f}")
print(f"Peak sensitivity: {Ms_db:.2f} dB")
print(f"Worst frequency: {worst_frequency:.2f} Hz")


# ------------------------------------------------------------
# 4.4 CHECK REQUIREMENTS
# ------------------------------------------------------------

print("\nREQUIREMENT CHECK")
print("-----------------")

GM_min = min(
    [gm for _, gm in phase_crossings],
    default=float("inf")
)

PM_min = min(
    [180 + np.interp(
        np.log10(fc_cross),
        np.log10(f),
        L_phase_deg
    ) for fc_cross in gain_crossings],
    default=float("-inf")
)

GM_pass = GM_min >= 6
PM_pass = PM_min >= 30
MM_pass = MM >= 0.5

print(f"Gain margin >= 6 dB: {'PASS' if GM_pass else 'FAIL'}")
print(f"Phase margin >= 30 deg: {'PASS' if PM_pass else 'FAIL'}")
print(f"Modulus margin >= 0.5: {'PASS' if MM_pass else 'FAIL'}")

print("\nOVERALL:")
print("PASS" if GM_pass and PM_pass and MM_pass else "NOT ALL REQUIREMENTS PASSED")


# ============================================================
# STEP 5: NYQUIST PLOT
# ============================================================

# Positive frequency branch
L_positive = L

# Negative frequency branch (complex conjugate)
L_negative = np.conj(L[::-1])

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(13, 6)
)

# ------------------------------------------------------------
# FULL NYQUIST PLOT
# ------------------------------------------------------------

ax1.plot(
    L_positive.real,
    L_positive.imag,
    label="Positive frequencies"
)

ax1.plot(
    L_negative.real,
    L_negative.imag,
    label="Negative frequencies",
    linestyle="--"
)

ax1.plot(-1, 0, "rx", markersize=12, markeredgewidth=2,
         label="Critical point (-1, 0)")

ax1.axhline(0, color="black", linewidth=0.7)
ax1.axvline(0, color="black", linewidth=0.7)

ax1.set_title("Full Nyquist Plot")
ax1.set_xlabel("Real")
ax1.set_ylabel("Imaginary")
ax1.grid(True)
ax1.axis("equal")
ax1.legend()


# ------------------------------------------------------------
# ZOOM AROUND CRITICAL POINT
# ------------------------------------------------------------

ax2.plot(
    L_positive.real,
    L_positive.imag,
    label="Positive frequencies"
)

ax2.plot(
    L_negative.real,
    L_negative.imag,
    linestyle="--",
    label="Negative frequencies"
)

ax2.plot(-1, 0, "rx", markersize=12,
         markeredgewidth=2, label="Critical point")

# Mark the closest point
closest_point = L[np.argmin(np.abs(1 + L))]

ax2.plot(
    closest_point.real,
    closest_point.imag,
    "go",
    markersize=8,
    label="Closest point"
)

# Draw modulus margin circle
circle = plt.Circle(
    (-1, 0),
    MM,
    fill=False,
    color="red",
    linestyle=":",
    label="Modulus margin"
)

ax2.add_patch(circle)

ax2.set_xlim(-2, 0.5)
ax2.set_ylim(-1.5, 1.5)

ax2.set_title("Nyquist Plot - Critical Point Zoom")
ax2.set_xlabel("Real")
ax2.set_ylabel("Imaginary")
ax2.grid(True)
ax2.axhline(0, color="black", linewidth=0.7)
ax2.axvline(0, color="black", linewidth=0.7)
ax2.set_aspect("equal", adjustable="box")
ax2.legend()

plt.tight_layout()
plt.savefig("Nyquist_Q2_2.png", dpi=300)
plt.show()


# ============================================================
# STEP 6: CLOSED-LOOP FREQUENCY RESPONSE AND BANDWIDTH
# ============================================================

# Closed-loop transfer function in the frequency domain
T = L / (1 + L)

# Calculate closed-loop magnitude
T_magnitude_db = 20 * np.log10(np.abs(T))

# Reference gain at lowest frequency
reference_gain = T_magnitude_db[0]

# -3 dB bandwidth level relative to low-frequency gain
bandwidth_level = reference_gain - 3


# ------------------------------------------------------------
# Find FIRST downward -3 dB crossing
# ------------------------------------------------------------

bandwidth = None

for i in range(len(f) - 1):

    if (T_magnitude_db[i] > bandwidth_level and
            T_magnitude_db[i+1] <= bandwidth_level):

        fraction = (
            (bandwidth_level - T_magnitude_db[i])
            / (T_magnitude_db[i+1] - T_magnitude_db[i])
        )

        log_fb = (
            np.log10(f[i])
            + fraction * (
                np.log10(f[i+1]) - np.log10(f[i])
            )
        )

        bandwidth = 10**log_fb
        break


# ------------------------------------------------------------
# Plot closed-loop response
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.semilogx(
    f,
    T_magnitude_db,
    label="Closed-loop response"
)

plt.axhline(
    bandwidth_level,
    color="red",
    linestyle="--",
    label="-3 dB bandwidth level"
)

if bandwidth is not None:
    plt.axvline(
        bandwidth,
        color="green",
        linestyle=":",
        label=f"Bandwidth = {bandwidth:.2f} Hz"
    )

    plt.plot(
        bandwidth,
        bandwidth_level,
        "go"
    )

plt.xlabel("Frequency [Hz]")
plt.ylabel("Magnitude [dB]")
plt.title("Closed-loop Frequency Response")
plt.grid(True, which="both")
plt.legend()

plt.tight_layout()
plt.savefig("Closed_Loop_Q2_2.png", dpi=300)
plt.show()


# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------

print("\nCLOSED-LOOP BANDWIDTH")
print("---------------------")

print(f"Low-frequency gain: {reference_gain:.2f} dB")
print(f"-3 dB level: {bandwidth_level:.2f} dB")

if bandwidth is not None:
    print(f"Closed-loop bandwidth: {bandwidth:.2f} Hz")
else:
    print("No downward -3 dB crossing found.")


# ============================================================
# EXPERIMENT 3 - DERIVATIVE FREQUENCY
# ============================================================
# ============================================================
# GENERAL FUNCTION: FIND FREQUENCY CROSSINGS
# ============================================================

def find_crossings(f, y, target=0):

    crossings = []

    for i in range(len(f) - 1):

        y1 = y[i] - target
        y2 = y[i + 1] - target

        if y1 * y2 < 0:

            fraction = -y1 / (y2 - y1)

            log_fc = (
                np.log10(f[i])
                + fraction * (
                    np.log10(f[i + 1]) - np.log10(f[i])
                )
            )

            crossings.append(10**log_fc)

    return crossings

# Fixed controller parameters
kp_fixed = 0.1719
fi_fixed = 102.0
ft_fixed = 1500.0

# Derivative frequencies to investigate
fd_values = [50, 75, 100, 130, 166.67,
             200, 250, 300, 400, 500]

s = 1j * w

results_fd = []
responses_fd = []

for fd_test in fd_values:

    # Convert frequencies to rad/s
    wi = 2 * np.pi * fi_fixed
    wd = 2 * np.pi * fd_test
    wt = 2 * np.pi * ft_fixed

    # Controller frequency response
    C_test = kp_fixed * (
        (1 + wi / s)
        * (1 + s / wd)
        / (1 + s / wt)
    )

    # Open-loop response
    L_test = H_total * C_test

    magnitude_db = 20 * np.log10(np.abs(L_test))

    phase_deg = np.unwrap(
        np.angle(L_test)
    ) * 180 / np.pi

    # --------------------------------------------------------
    # PHASE MARGIN
    # --------------------------------------------------------

    gain_crossings = find_crossings(
        f, magnitude_db, 0
    )

    PM_values = []

    for fc_cross in gain_crossings:

        phase_at_fc = np.interp(
            np.log10(fc_cross),
            np.log10(f),
            phase_deg
        )

        PM_values.append(180 + phase_at_fc)

    PM_min = min(PM_values) if PM_values else np.nan

    # --------------------------------------------------------
    # GAIN MARGIN
    # --------------------------------------------------------

    GM_values = []

    phase_targets = np.arange(
        -180,
        phase_deg.min() - 1,
        -360
    )

    for target_phase in phase_targets:

        phase_crossings = find_crossings(
            f, phase_deg, target_phase
        )

        for fpc in phase_crossings:

            mag_at_fpc = np.interp(
                np.log10(fpc),
                np.log10(f),
                magnitude_db
            )

            GM_values.append(-mag_at_fpc)

    GM_min = min(GM_values) if GM_values else np.inf

    # --------------------------------------------------------
    # MODULUS MARGIN
    # --------------------------------------------------------

    MM = np.min(np.abs(1 + L_test))

    Ms_db = 20 * np.log10(1 / MM)

    # --------------------------------------------------------
    # CLOSED-LOOP BANDWIDTH
    # --------------------------------------------------------

    T_test = L_test / (1 + L_test)

    T_db = 20 * np.log10(np.abs(T_test))

    # Integral action gives unity gain at DC
    bandwidth_level = -3.0

    bandwidth = np.nan

    for i in range(len(f) - 1):

        if (T_db[i] > bandwidth_level and
                T_db[i + 1] <= bandwidth_level):

            fraction = (
                (bandwidth_level - T_db[i])
                / (T_db[i + 1] - T_db[i])
            )

            log_fb = (
                np.log10(f[i])
                + fraction * (
                    np.log10(f[i + 1]) - np.log10(f[i])
                )
            )

            bandwidth = 10**log_fb
            break

    # --------------------------------------------------------
    # REQUIREMENT CHECK
    # --------------------------------------------------------

    GM_pass = GM_min >= 6
    PM_pass = PM_min >= 30
    MM_pass = Ms_db <= 6

    overall_pass = GM_pass and PM_pass and MM_pass

    results_fd.append({
        "fd (Hz)": fd_test,
        "Bandwidth (Hz)": bandwidth,
        "GM (dB)": GM_min,
        "PM (deg)": PM_min,
        "MM": MM,
        "Peak Sensitivity (dB)": Ms_db,
        "GM": "PASS" if GM_pass else "FAIL",
        "PM": "PASS" if PM_pass else "FAIL",
        "MM check": "PASS" if MM_pass else "FAIL",
        "Overall": "PASS" if overall_pass else "FAIL"
    })

    responses_fd.append(T_db)


# ============================================================
# PRINT RESULTS
# ============================================================

results_fd_df = pd.DataFrame(results_fd)

print("\nEXPERIMENT 3: DERIVATIVE FREQUENCY")
print("----------------------------------")

print(results_fd_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.3f}"
))


# ============================================================
# SELECT BEST CONTROLLER
# ============================================================

valid_designs = results_fd_df[
    results_fd_df["Overall"] == "PASS"
].dropna(subset=["Bandwidth (Hz)"])

if not valid_designs.empty:

    best_design = valid_designs.loc[
        valid_designs["Bandwidth (Hz)"].idxmax()
    ]

    print("\nBEST DERIVATIVE FREQUENCY")
    print(best_design.to_string())

else:
    print("\nNo design passes all requirements.")


# ============================================================
# PLOT CLOSED-LOOP COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

for i, fd_test in enumerate(fd_values):

    plt.semilogx(
        f,
        responses_fd[i],
        label=f"fd = {fd_test:.2f} Hz"
    )

plt.axhline(
    -3,
    color="red",
    linestyle="--",
    label="-3 dB bandwidth"
)

plt.xlim(0.1, 10000)
plt.ylim(-40, 15)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Magnitude [dB]")
plt.title("Experiment 3 - Derivative Frequency")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig("Experiment_3_Derivative.png", dpi=300)
plt.show()
