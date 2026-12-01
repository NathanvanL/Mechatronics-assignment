import numpy as np
import scipy.signal
import scipy.io
import matplotlib.pyplot as plt
from pathlib import Path
mat_file = Path(__file__).resolve().parent / "MSD2026_Signals_for_CLSysID.mat"
data = scipy.io.loadmat(mat_file)

# MATLAB stores these signals as (number_of_samples, 1) column arrays.
# Convert them to one-dimensional arrays before calculating the CSD.
r = data["r"].ravel()
y = data["y"].ravel()
fs = 1 / (30e-6)

frequencies, P_ry = scipy.signal.csd(r, y, fs=fs, nperseg=256)

plt.figure()
plt.semilogy(frequencies, np.abs(P_ry))
plt.xlabel("Frequency [Hz]")
plt.ylabel("Cross-power spectral density")
plt.grid(True)
plt.tight_layout()
plt.show()

frequencies1, P_ry1 = scipy.signal.csd(r, y, fs=fs, nperseg=1024)

plt.figure()
plt.semilogy(frequencies1, np.abs(P_ry1))
plt.xlabel("Frequency [Hz]")
plt.ylabel("Cross-power spectral density")
plt.grid(True)
plt.tight_layout()
plt.show()
