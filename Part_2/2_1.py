
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# ============================================================
# 1. LOAD PLANT DATA
# ============================================================

data = pd.read_csv("MSD2026_Plant_Coefficients.csv")

num = data["numerator"].to_numpy(dtype=float)
den = data["denominator"].to_numpy(dtype=float)

# Normalize transfer function
num = num / den[0]
den = den / den[0]

# Remove leading zero coefficients
num = np.trim_zeros(num, trim="f")

# Extract input delay and sample time
Td = data["input_delay_s"].iloc[0]
Ts = data["sample_time_s"].iloc[0]

# Create continuous-time transfer function
P = signal.TransferFunction(num, den)

print("PLANT INFORMATION")
print("-----------------")
print(f"Input delay: {Td} s")
print(f"Sample time: {Ts} s")


# ============================================================
# 2. FREQUENCY RESPONSE
# ============================================================

# Frequency range in Hz
f = np.logspace(0, 4, 5000)

# Convert Hz to rad/s
w = 2 * np.pi * f

# Calculate plant frequency response
_, H = signal.freqresp(P, w=w)

# Include exact input delay
delay = np.exp(-1j * w * Td)
H_total = H * delay

# Magnitude and phase
magnitude_db = 20 * np.log10(np.abs(H_total))
phase_deg = np.unwrap(np.angle(H_total)) * 180 / np.pi


# ============================================================
# 3. PLOT BODE DIAGRAM
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(10, 8),
    sharex=True
)

# Magnitude
ax1.semilogx(f, magnitude_db, linewidth=1.5)
ax1.set_ylabel("Magnitude [dB]")
ax1.set_title("Bode Plot - Design Plant")
ax1.grid(True, which="both", linestyle="--", alpha=0.5)

# Phase
ax2.semilogx(f, phase_deg, linewidth=1.5)
ax2.set_xlabel("Frequency [Hz]")
ax2.set_ylabel("Phase [degrees]")
ax2.grid(True, which="both", linestyle="--", alpha=0.5)

plt.tight_layout()

# Save figure
plt.savefig(
    "Bode_Plant_Q2_1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPlant Bode plot saved as Bode_Plant_Q2_1.png")
