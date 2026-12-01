
import numpy as np
import scipy.signal
import scipy.io
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Load measurement data
# --------------------------------------------------

mat_file = Path(__file__).resolve().parent / "MSD2026_Signals_for_CLSysID.mat"
data = scipy.io.loadmat(mat_file)

r = data["r"].ravel()  # Reference
e = data["e"].ravel()  # Error
u = data["u"].ravel()  # Control input
y = data["y"].ravel()  # Output

# Sampling frequency
fs = 1 / (30e-6)

print("Sampling frequency:", fs, "Hz")


# --------------------------------------------------
# 2. Function to calculate frequency response
# --------------------------------------------------

def calculate_frf(reference, output, nperseg):

    f, P_xy = scipy.signal.csd(
        reference, output,
        fs=fs,
        nperseg=nperseg
    )

    f, P_xx = scipy.signal.welch(
        reference,
        fs=fs,
        nperseg=nperseg
    )

    H = P_xy / P_xx

    # Calculate coherence
    f, coherence = scipy.signal.coherence(
        reference, output,
        fs=fs,
        nperseg=nperseg
    )

    return f, H, coherence


# --------------------------------------------------
# 3. Calculate FRFs and plant/controller
# --------------------------------------------------

for nperseg in [256, 1024]:

    # Frequency responses
    f, H_re, coh_re = calculate_frf(r, e, nperseg)
    f, H_ru, coh_ru = calculate_frf(r, u, nperseg)
    f, H_ry, coh_ry = calculate_frf(r, y, nperseg)

    # Calculate plant and controller
    G = H_ry / H_ru
    C = H_ru / H_re

    print("\nResults for nperseg =", nperseg)
    print("Frequency resolution:", fs / nperseg, "Hz")

    # --------------------------------------------------
    # 4. Plot the three frequency responses
    # --------------------------------------------------

    responses = [
        ("H_re: Reference to error", H_re, coh_re),
        ("H_ru: Reference to control input", H_ru, coh_ru),
        ("H_ry: Reference to output", H_ry, coh_ry)
    ]

    for name, H, coherence in responses:

        plt.figure(figsize=(9, 7))

        plt.subplot(3, 1, 1)
        plt.semilogx(f[1:], 20*np.log10(np.abs(H[1:])))
        plt.ylabel("Magnitude [dB]")
        plt.title(name)
        plt.grid(True)

        plt.subplot(3, 1, 2)
        plt.semilogx(f[1:], np.angle(H[1:], deg=True))
        plt.ylabel("Phase [degrees]")
        plt.grid(True)

        plt.subplot(3, 1, 3)
        plt.semilogx(f[1:], coherence[1:])
        plt.ylabel("Coherence")
        plt.xlabel("Frequency [Hz]")
        plt.ylim(0, 1.05)
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    # --------------------------------------------------
    # 5. Plot the plant G
    # --------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.subplot(2, 1, 1)
    plt.semilogx(f[1:], 20*np.log10(np.abs(G[1:])))
    plt.ylabel("Magnitude [dB]")
    plt.title("Plant G")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.semilogx(f[1:], np.angle(G[1:], deg=True))
    plt.ylabel("Phase [degrees]")
    plt.xlabel("Frequency [Hz]")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # 6. Plot the controller C
    # --------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.subplot(2, 1, 1)
    plt.semilogx(f[1:], 20*np.log10(np.abs(C[1:])))
    plt.ylabel("Magnitude [dB]")
    plt.title("Controller C")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.semilogx(f[1:], np.angle(C[1:], deg=True))
    plt.ylabel("Phase [degrees]")
    plt.xlabel("Frequency [Hz]")
    plt.grid(True)

    plt.tight_layout()
    plt.show()
