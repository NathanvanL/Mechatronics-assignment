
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


# ============================================================
# EXPERIMENT 5A - FIRST NOTCH FILTER
# ============================================================

# Initial notch filter parameters
fn = 485.0
zeta_z = 0.04
zeta_p = 0.20

wn = 2 * np.pi * fn

# Complex frequency
s = 1j * w

# Construct notch filter
N = (
    s**2 + 2 * zeta_z * wn * s + wn**2
) / (
    s**2 + 2 * zeta_p * wn * s + wn**2
)

# Original PID controller
C_PID = kp * (
    (1 + 2 * np.pi * fi / s)
    * (1 + s / (2 * np.pi * fd))
    / (1 + s / (2 * np.pi * ft))
)

# Second notch filter
fn2 = 2144.0

zeta_z2 = 0.02
zeta_p2 = 0.10

wn2 = 2 * np.pi * fn2

N2 = (
    s**2 + 2 * zeta_z2 * wn2 * s + wn2**2
) / (
    s**2 + 2 * zeta_p2 * wn2 * s + wn2**2
)

# Combined controller
C_notch = C_PID * N * N2

# Open-loop response
L_original = H_total * C_PID
L_notch = H_total * C_notch

# Closed-loop response
T_original = L_original / (1 + L_original)
T_notch = L_notch / (1 + L_notch)

# Sensitivity function
S_original = 1 / (1 + L_original)
S_notch = 1 / (1 + L_notch)




# ============================================================
# COMPARE ROBUSTNESS
# ============================================================

print("\nEXPERIMENT 5A: FIRST NOTCH FILTER")
print("--------------------------------")

for name, L_test in [
    ("Original PID", L_original),
    ("PID + Notch", L_notch)
]:

    MM = np.min(np.abs(1 + L_test))
    Ms_db = 20 * np.log10(1 / MM)

    worst_frequency = f[np.argmin(np.abs(1 + L_test))]

    print(f"\n{name}")
    print(f"Modulus margin: {MM:.4f}")
    print(f"Peak sensitivity: {Ms_db:.3f} dB")
    print(f"Worst frequency: {worst_frequency:.2f} Hz")

    print(
        "MM check:",
        "PASS" if Ms_db <= 6 else "FAIL"
    )

# ============================================================
# PLOT COMPARISON
# ============================================================

fig, axs = plt.subplots(
    3, 1, figsize=(11, 12), sharex=True
)

# Open-loop magnitude
axs[0].semilogx(
    f, 20 * np.log10(np.abs(L_original)),
    label="Original PID"
)

axs[0].semilogx(
    f, 20 * np.log10(np.abs(L_notch)),
    label="PID + Notch"
)

axs[0].axhline(0, color="red", linestyle="--")
axs[0].set_ylabel("Magnitude [dB]")
axs[0].set_title("Open-loop frequency response")

# Closed-loop magnitude
axs[1].semilogx(
    f, 20 * np.log10(np.abs(T_original)),
    label="Original PID"
)

axs[1].semilogx(
    f, 20 * np.log10(np.abs(T_notch)),
    label="PID + Notch"
)

axs[1].axhline(-3, color="red", linestyle="--")
axs[1].set_ylabel("Magnitude [dB]")
axs[1].set_title("Closed-loop frequency response")

# Sensitivity
axs[2].semilogx(
    f, 20 * np.log10(np.abs(S_original)),
    label="Original PID"
)

axs[2].semilogx(
    f, 20 * np.log10(np.abs(S_notch)),
    label="PID + Notch"
)

axs[2].axhline(
    6, color="red", linestyle="--",
    label="6 dB requirement"
)

axs[2].set_ylabel("Sensitivity [dB]")
axs[2].set_title("Sensitivity function")
axs[2].set_xlabel("Frequency [Hz]")

for ax in axs:

    ax.axvline(
        fn, color="green",
        linestyle=":", label="Notch frequency"
    )

    ax.grid(True, which="both")
    ax.legend()
    ax.set_xlim(0.1, 10000)

plt.tight_layout()
plt.savefig("Experiment_5A_Notch.png", dpi=300)
plt.show()
