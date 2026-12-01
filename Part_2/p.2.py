
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# ============================================================
# 1. LOAD PLANT
# ============================================================

data = pd.read_csv("MSD2026_Plant_Coefficients.csv")

num = data["numerator"].to_numpy(dtype=float)
den = data["denominator"].to_numpy(dtype=float)

num = num / den[0]
den = den / den[0]

num = np.trim_zeros(num, trim="f")

Td = data["input_delay_s"].iloc[0]
Ts = data["sample_time_s"].iloc[0]

P = signal.TransferFunction(num, den)

print("\nPLANT INFORMATION")
print("-----------------")
print(f"Input delay: {Td} s")
print(f"Sample time: {Ts} s")


# ============================================================
# 2. INITIAL CONTROLLER DESIGN
# ============================================================

# Change this value when testing different designs
fc = 500.0  # Target crossover frequency [Hz]

# Initial PID frequency ratios
fi = 200
fd = fc / 3
ft = fc * 3

# Convert frequencies to rad/s
wi = 2 * np.pi * fi
wd = 2 * np.pi * fd
wt = 2 * np.pi * ft

# Frequency range
f = np.logspace(-1, 5, 50000)
w = 2 * np.pi * f

# Plant response
_, H = signal.freqresp(P, w=w)

# Include exact input delay
H_total = H * np.exp(-1j * w * Td)

# Controller without proportional gain
s = 1j * w

C_shape = (
    (1 + wi / s)
    * (1 + s / wd)
    / (1 + s / wt)
)

# Calculate proportional gain at target frequency
idx_fc = np.argmin(np.abs(f - fc))

kp = 1 / np.abs(H_total[idx_fc] * C_shape[idx_fc])

# Complete controller
C = kp * C_shape

# Open-loop response
L = H_total * C

print("\nINITIAL PID PARAMETERS")
print("----------------------")
print(f"Target crossover: {fc:.2f} Hz")
print(f"kp = {kp:.6f}")
print(f"fi = {fi:.2f} Hz")
print(f"fd = {fd:.2f} Hz")
print(f"ft = {ft:.2f} Hz")


# ============================================================
# 3. OPEN-LOOP FREQUENCY RESPONSE
# ============================================================

L_db = 20 * np.log10(np.abs(L))
L_phase = np.unwrap(np.angle(L)) * 180 / np.pi

# Target crossover check
phase_at_target = np.interp(
    np.log10(fc),
    np.log10(f),
    L_phase
)

PM_target = 180 + phase_at_target

print("\nTARGET CROSSOVER CHECK")
print("----------------------")
print(f"Phase at target: {phase_at_target:.2f} degrees")
print(f"Phase margin at target: {PM_target:.2f} degrees")


# ============================================================
# 4. CROSSING DETECTION FUNCTION
# ============================================================

def find_crossings(x, y, target):

    crossings = []

    for i in range(len(y) - 1):

        y1 = y[i] - target
        y2 = y[i + 1] - target

        if y1 == 0:
            crossings.append(x[i])

        elif y1 * y2 < 0:

            fraction = -y1 / (y2 - y1)

            log_frequency = (
                np.log10(x[i])
                + fraction
                * (np.log10(x[i + 1]) - np.log10(x[i]))
            )

            crossings.append(10 ** log_frequency)

    return crossings


# ============================================================
# 5. GAIN CROSSOVER FREQUENCIES AND PHASE MARGINS
# ============================================================

gain_crossings = find_crossings(f, L_db, 0)

print("\nGAIN CROSSOVER FREQUENCIES AND PHASE MARGINS")
print("--------------------------------------------")

phase_margins = []

for freq in gain_crossings:

    phase = np.interp(
        np.log10(freq),
        np.log10(f),
        L_phase
    )

    PM = 180 + phase

    phase_margins.append(PM)

    print(
        f"Frequency: {freq:.2f} Hz, "
        f"Phase: {phase:.2f} degrees, "
        f"PM: {PM:.2f} degrees"
    )


# ============================================================
# 6. PHASE CROSSOVER FREQUENCIES AND GAIN MARGINS
# ============================================================

phase_crossings = []

# Check every negative odd multiple of 180 degrees
phase_targets = np.arange(
    -180,
    L_phase.min() - 1,
    -360
)

for target_phase in phase_targets:

    phase_crossings += find_crossings(
        f,
        L_phase,
        target_phase
    )

print("\nGAIN MARGINS")
print("------------")

gain_margins = []

for freq in phase_crossings:

    magnitude = np.interp(
        np.log10(freq),
        np.log10(f),
        L_db
    )

    GM = -magnitude

    gain_margins.append(GM)

    print(
        f"Frequency: {freq:.2f} Hz, "
        f"GM: {GM:.2f} dB"
    )


# ============================================================
# 7. MODULUS MARGIN AND PEAK SENSITIVITY
# ============================================================

# Sensitivity function
S = 1 / (1 + L)

# Modulus margin: shortest Nyquist distance to -1
MM = np.min(np.abs(1 + L))

# Peak sensitivity
Ms = 1 / MM

# Peak sensitivity in dB
Ms_db = 20 * np.log10(Ms)

# Frequency of maximum sensitivity
idx_MM = np.argmin(np.abs(1 + L))
f_MM = f[idx_MM]

print("\nMODULUS MARGIN")
print("--------------")
print(f"Modulus margin = {MM:.4f}")
print(f"Peak sensitivity = {Ms:.4f}")
print(f"Peak sensitivity = {Ms_db:.2f} dB")
print(f"Worst frequency = {f_MM:.2f} Hz")



# ============================================================
# IMPROVED CLOSED-LOOP BANDWIDTH ANALYSIS
# ============================================================

T = L / (1 + L)

T_db = 20 * np.log10(np.abs(T))

# Reference low-frequency gain
reference_gain = T_db[0]
target_level = reference_gain - 3

# Find every crossing
bandwidth_crossings = find_crossings(
    f, T_db, target_level
)

print("\nCLOSED-LOOP BANDWIDTH ANALYSIS")
print("--------------------------------")
print(f"Reference gain: {reference_gain:.3f} dB")
print(f"-3 dB level: {target_level:.3f} dB")

for i, freq in enumerate(bandwidth_crossings):
    print(f"Crossing {i+1}: {freq:.2f} Hz")

# First downward crossing
bandwidth = None

for i in range(len(f) - 1):

    if T_db[i] >= target_level and T_db[i+1] < target_level:

        bandwidth = np.interp(
            target_level,
            [T_db[i+1], T_db[i]],
            [f[i+1], f[i]]
        )

        break

if bandwidth is not None:
    print(f"\nFirst downward -3 dB bandwidth: {bandwidth:.2f} Hz")

# Plot
plt.figure(figsize=(10, 5))

plt.semilogx(f, T_db, label="Closed-loop response")
plt.axhline(target_level, color="red", linestyle="--")

for freq in bandwidth_crossings:
    plt.axvline(freq, color="green", linestyle=":")

plt.xlabel("Frequency [Hz]")
plt.ylabel("Magnitude [dB]")
plt.title("Closed-loop Frequency Response")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.show()



# ============================================================
# 9. REQUIREMENT CHECK
# ============================================================

# Smallest reported margins
min_GM = min(gain_margins) if gain_margins else -np.inf
min_PM = min(phase_margins) if phase_margins else -np.inf

# Modulus-margin requirement:
# MM >= 0.5 is equivalent to peak sensitivity <= 6.02 dB

GM_pass = min_GM >= 6
PM_pass = min_PM >= 30
MM_pass = MM >= 0.5

print("\nREQUIREMENT CHECK")
print("-----------------")

print(f"Gain margin: {'PASS' if GM_pass else 'FAIL'}")
print(f"Phase margin: {'PASS' if PM_pass else 'FAIL'}")
print(f"Modulus margin: {'PASS' if MM_pass else 'FAIL'}")

print("\nFINAL RESULTS")
print("-------------")
print(f"Smallest GM: {min_GM:.2f} dB")
print(f"Smallest PM: {min_PM:.2f} degrees")
print(f"Modulus margin: {MM:.4f}")
print(f"Peak sensitivity: {Ms_db:.2f} dB")


# ============================================================
# 10. OPEN-LOOP BODE PLOT
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(10, 8),
    sharex=True
)

ax1.semilogx(f, L_db, linewidth=1.5)
ax1.axhline(0, color="red", linestyle="--")
ax1.set_ylabel("Magnitude [dB]")
ax1.set_title("Open-loop Bode Plot")
ax1.grid(True, which="both")

ax2.semilogx(f, L_phase, linewidth=1.5)
ax2.axhline(-180, color="red", linestyle="--")
ax2.set_ylabel("Phase [degrees]")
ax2.set_xlabel("Frequency [Hz]")
ax2.grid(True, which="both")

plt.tight_layout()
plt.savefig("Bode_Open_Loop_Q2_2.png", dpi=300)
plt.show()



# ============================================================
# 11. NYQUIST PLOT - FULL VIEW AND ZOOM
# ============================================================

L_negative = np.conj(L[::-1])
L_full = np.concatenate((L_negative, L))

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

# Closest point to -1
idx_MM = np.argmin(np.abs(1 + L))

closest = L[idx_MM]

# FULL NYQUIST PLOT
ax1.plot(
    L_full.real,
    L_full.imag,
    linewidth=1.2,
    label="Nyquist curve"
)

ax1.scatter(
    [-1], [0],
    color="red",
    marker="x",
    s=100,
    label="Critical point (-1, 0)"
)

ax1.set_title("Nyquist Plot - Full View")
ax1.set_xlabel("Real")
ax1.set_ylabel("Imaginary")
ax1.grid(True)
ax1.axhline(0, color="black", linewidth=0.7)
ax1.axvline(0, color="black", linewidth=0.7)
ax1.set_aspect("equal", adjustable="datalim")
ax1.legend()


# ZOOMED NYQUIST PLOT
ax2.plot(
    L_full.real,
    L_full.imag,
    linewidth=1.2,
    label="Nyquist curve"
)

ax2.scatter(
    [-1], [0],
    color="red",
    marker="x",
    s=120,
    label="Critical point (-1, 0)"
)

ax2.scatter(
    [closest.real],
    [closest.imag],
    color="orange",
    s=60,
    label="Closest point"
)

# Show distance to critical point
ax2.plot(
    [-1, closest.real],
    [0, closest.imag],
    color="orange",
    linestyle="--",
    label=f"MM = {MM:.3f}"
)

# Zoom around critical point
ax2.set_xlim(-1.8, -0.2)
ax2.set_ylim(-0.8, 0.8)

ax2.set_title("Nyquist Plot - Zoomed View")
ax2.set_xlabel("Real")
ax2.set_ylabel("Imaginary")
ax2.grid(True)
ax2.axhline(0, color="black", linewidth=0.7)
ax2.axvline(0, color="black", linewidth=0.7)
ax2.set_aspect("equal", adjustable="box")
ax2.legend()

plt.tight_layout()

plt.savefig(
    "Nyquist_Q2_2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. SENSITIVITY PLOT
# ============================================================

plt.figure(figsize=(10, 5))

plt.semilogx(
    f,
    20 * np.log10(np.abs(S)),
    label="Sensitivity magnitude"
)

plt.axhline(
    20 * np.log10(2),
    color="red",
    linestyle="--",
    label="Maximum allowed: 6.02 dB"
)

plt.axvline(
    f_MM,
    color="green",
    linestyle=":",
    label=f"Worst frequency: {f_MM:.1f} Hz"
)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Sensitivity [dB]")
plt.title("Sensitivity Function")
plt.grid(True, which="both")
plt.legend()

plt.tight_layout()
plt.savefig("Sensitivity_Q2_2.png", dpi=300)
plt.show()


# ============================================================
# DIAGNOSTIC: PLANT, CONTROLLER AND OPEN-LOOP
# ============================================================

plant_db = 20 * np.log10(np.abs(H_total))
controller_db = 20 * np.log10(np.abs(C))
openloop_db = 20 * np.log10(np.abs(L))

fig, ax = plt.subplots(figsize=(11, 6))

ax.semilogx(
    f, plant_db,
    label="Plant P(s)"
)

ax.semilogx(
    f, controller_db,
    label="Controller C(s)"
)

ax.semilogx(
    f, openloop_db,
    label="Open-loop L(s)",
    linewidth=2
)

ax.axhline(
    0,
    color="red",
    linestyle="--",
    label="0 dB"
)

ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("Magnitude [dB]")
ax.set_title("Frequency Response: Plant vs Controller vs Open-loop")

ax.grid(True, which="both")
ax.legend()

plt.tight_layout()
plt.show()
