from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


a = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20])  
zwei_T = np.array([4.37, 4.71, 5.46, 6.33, 6.88, 7.97, 8.47, 9.24, 10.71, 11.45])  


d_zwei_T = 0.25  


D, dD = 0.0268, 0.0005      
I0, dI0 = 2.957e-3, 3.2e-6  


T = zwei_T / 2
dT = d_zwei_T / 2    
x = a**2             
y = T**2             
dy = 2 * T * dT      


# gewichtete Regression
def gerade(x, A, B):
    return A + B * x


(A, B), cov = curve_fit(gerade, x, y, sigma=dy, absolute_sigma=True)
dA, dB = np.sqrt(np.diag(cov))

# Güte der Anpassung
chi2 = np.sum(((y - gerade(x, A, B)) / dy) ** 2)
ndf = len(x) - 2

# Eigenträgheitsmoment I_D
I_D = A * D / (4 * np.pi**2) - I0
dI_D = np.sqrt(
    (D / (4 * np.pi**2) * dA) ** 2
    + (A / (4 * np.pi**2) * dD) ** 2
    + dI0**2
)

print(f"A    = {A:.3f} ± {dA:.3f} s^2")
print(f"B    = {B:.1f} ± {dB:.1f} s^2/m^2")
print(f"chi2/ndf = {chi2:.2f}/{ndf} = {chi2 / ndf:.2f}")
print(f"I_D  = ({I_D:.2e} ± {dI_D:.2e}) kg m^2")

# Plot
label_fit = (
    r"Ausgleichsgerade" "\n"
    rf"$A = \qty{{{A:.2f} \pm {dA:.2f}}}{{\second\squared}}$" "\n"
    rf"$B = \qty{{{B:.0f} \pm {dB:.0f}}}{{\second\squared\per\meter\squared}}$"
)

x_fit = np.linspace(0, 1.05 * x.max(), 200)

fig, ax = plt.subplots(layout="constrained")
ax.errorbar(x, y, yerr=dy, fmt="kx", capsize=2, label="Messwerte")
ax.plot(x_fit, gerade(x_fit, A, B), "r-", label=label_fit)
ax.set_xlabel(r"$a^2 \mathbin{/} \unit{\meter\squared}$")
ax.set_ylabel(r"$T^2 \mathbin{/} \unit{\second\squared}$")
ax.set_xlim(0, x_fit.max())
ax.set_ylim(0, None)
ax.legend(loc="upper left")
ax.grid(True)

Path("build").mkdir(exist_ok=True)
fig.savefig("build/plot_ID.pdf")