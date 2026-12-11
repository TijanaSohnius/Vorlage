import matplotlib.pyplot as plt
import numpy as np

# Messwerte aus Tabelle 2
a = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20])  # in m
zwei_T = np.array([4.37, 4.71, 5.46, 6.33, 6.88, 7.97, 8.47, 9.24, 10.71, 11.45])  # in s

# T = (2T)/2, dann T^2 und a^2
T = zwei_T / 2
x = a**2   # in m^2
y = T**2   # in s^2

# Lineare Regression y = A + B x
(B, A), cov = np.polyfit(x, y, 1, cov=True)
dB, dA = np.sqrt(np.diag(cov))

# Labels mit Parametern für die Legende
label_fit = (
    r"Ausgleichsgerade" "\n"
    r"$A = \qty{" + f"{A:.2f} \\pm {dA:.2f}" + r"}{\second\squared}$" "\n"
    r"$B = \qty{" + f"{B:.0f} \\pm {dB:.0f}" + r"}{\second\squared\per\meter\squared}$"
)

# Plot
x_fit = np.linspace(0, 1.05 * x.max(), 200)

fig, ax = plt.subplots(layout="constrained")
ax.plot(x, y, "kx", label="Messwerte")
ax.plot(x_fit, A + B * x_fit, "r-", label=label_fit)
ax.set_xlabel(r"$a^2 \mathbin{/} \unit{\meter\squared}$")
ax.set_ylabel(r"$T^2 \mathbin{/} \unit{\second\squared}$")
ax.set_xlim(0, x_fit.max())
ax.set_ylim(0, None)
ax.legend(loc="upper left")
ax.grid(True)

fig.savefig("build/plot_ID.pdf")