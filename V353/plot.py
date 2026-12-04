import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


t_us = np.array([0.0, 25.0, 37.5, 50.0, 62.5, 75.0, 100.0, 125.0, 150.0])
Y = np.array([0.0, -0.63, -0.82, -1.14, -1.39, -1.71, -2.21, -2.81, -3.51])


def linear_func(t, a, b):
  return a * t + b

popt, pcov = curve_fit(linear_func, t_us, Y)
a = popt[0]
b = popt[1]


da = np.sqrt(pcov[0, 0])  # Fehler der Steigung Δa
db = np.sqrt(pcov[1, 1])  # Fehler des Achsenabschnitts Δb

tau_us = -1.0 / a
dtau_us = da / (a**2)

print("=== Ergebnisse mit Kovarianzmatrix (pcov) ===")
print(f"Steigung a         = {a:.6f} ± {da:.6f} 1/µs")
print(f"Achsenabschnitt b  = {b:.4f} ± {db:.4f}")
print(f"Zeitkonstante RC   = {tau_us:.2f} ± {dtau_us:.2f} µs")

t_line = np.linspace(min(t_us), max(t_us), 200)
Y_line = linear_func(t_line, a, b)

plt.figure(figsize=(8, 5), dpi=150)

plt.plot(t_us, Y, "o", color="#1f77b4", markersize=6, label="Messwerte")
plt.plot(
    t_line,
    Y_line,
    "-",
    color="#d62796",
    linewidth=2.0,
    label=(
        f"Ausgleichsgerade: $Y(t) = ({a:.5f} \\pm {da:.5f})\\,\\mu\\mathrm{{s}}^{{-1}}"
        f" \\cdot t + ({b:.3f} \\pm {db:.3f})$"
    ),
)

plt.xlabel(r"Zeit $t$ in $\mu\mathrm{s}$", fontsize=11)
plt.ylabel(
    r" $Y = \ln(U_C / U_{\max})$", fontsize=11
)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper right", fontsize=9.5)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_a_pcov.png")
plt.show()

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# 1. Bereits berechnete Werte einsetzen:
# x-Achse: ln(f / Hz)
ln_f = np.array([
    3.689,
    4.605,
    5.298,
    5.991,
    6.397,
    6.685,
    6.908,
    7.601,
    8.294,
    8.700,
    8.987,
    9.210,
    9.903,
])

# y-Achse: Relativamplitude A(f) / U0
A_norm = np.array([
    1.000,
    1.000,
    0.971,
    0.914,
    0.857,
    0.829,
    0.771,
    0.514,
    0.314,
    0.229,
    0.143,
    0.143,
    0.057,
])


# 2. Fit-Funktion in Abhängigkeit von x = ln(f)
# Da x = ln(f) ist, gilt f = exp(x)
def tiefpass_ln(x, tau):
  f = np.exp(x)
  return 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f * tau) ** 2)


# Nicht-lineare Ausgleichsrechnung mit curve_fit
popt, pcov = curve_fit(tiefpass_ln, ln_f, A_norm, p0=[130e-6])
tau_s = popt[0]
dtau_s = np.sqrt(pcov[0, 0])

tau_us = tau_s * 1e6
dtau_us = dtau_s * 1e6

print("=== Ergebnisse Aufgabe b ===")
print(f"Zeitkonstante tau = RC = {tau_us:.2f} ± {dtau_us:.2f} µs")

# 3. Diagramm erstellen
x_line = np.linspace(min(ln_f) - 0.2, max(ln_f) + 0.2, 300)
y_line = tiefpass_ln(x_line, tau_s)

plt.figure(figsize=(8.5, 5.5), dpi=150)
plt.plot(
    ln_f,
    A_norm,
    "o",
    color="#1f77b4",
    markersize=6,
    label=r"Messwerte $A(\nu)/U_0$",
)
plt.plot(
    x_line,
    y_line,
    "-",
    color="#d62728",
    linewidth=2.0,
    label=f"Fit: $\\tau = RC = ({tau_us:.1f} \\pm {dtau_us:.1f})\\,\\mu\\mathrm{{s}}$",
)

plt.title("Frequenzabhängigkeit der Relativamplitude (Aufgabe b)", fontsize=12)
plt.xlabel(r"$\ln(\nu / \mathrm{Hz})$", fontsize=11)
plt.ylabel(r"Relativamplitude $A(\nu) / U_0$", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper right", fontsize=10)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_b_direkt.png")
plt.show()

# 1. Direkt übernommene gelb markierte Werte (ab 200 Hz, da 40 Hz und 100 Hz mit '/' markiert sind):
# x-Achse: ln(v / Hz)
ln_f = np.array([5.30, 6.00, 6.40, 6.69, 6.91, 7.60, 8.29, 8.70, 8.99, 9.21, 9.90])

# y-Achse: Phase phi / rad (Beträge aus der gelben Spalte; theoretisch gilt phi = -arctan(2*pi*v*tau))
phi_rad = np.array([0.050, 0.151, 0.188, 0.201, 0.251, 0.251, 0.452, 0.528, 0.503, 0.440, 0.503])

# Fehler dphi / rad aus der Tabelle
dphi_rad = np.array([0.050, 0.101, 0.075, 0.050, 0.063, 0.063, 0.050, 0.075, 0.050, 0.063, 0.126])


# 2. Fit-Funktion in Abhängigkeit von x = ln(v) (mit v = exp(x) und tau in Sekunden)
def phase_betrag_ln(x, tau):
  v = np.exp(x)
  return np.arctan(2.0 * np.pi * v * tau)


# Gewichteter und ungewichteter Fit
popt_w, pcov_w = curve_fit(
    phase_betrag_ln, ln_f, phi_rad, sigma=dphi_rad, absolute_sigma=True, p0=[10e-6]
)
tau_w_ms = popt_w[0] * 1e3
dtau_w_ms = np.sqrt(pcov_w[0, 0]) * 1e3

popt_u, pcov_u = curve_fit(phase_betrag_ln, ln_f, phi_rad, p0=[10e-6])
tau_u_ms = popt_u[0] * 1e3
dtau_u_ms = np.sqrt(pcov_u[0, 0]) * 1e3

print(f"Gewichtet:   tau = ({tau_w_ms:.4f} ± {dtau_w_ms:.4f}) ms")
print(f"Ungewichtet: tau = ({tau_u_ms:.4f} ± {dtau_u_ms:.4f}) ms")

# 3. Diagramm erstellen
x_line = np.linspace(min(ln_f) - 0.2, max(ln_f) + 0.2, 300)
y_line_w = phase_betrag_ln(x_line, popt_w[0])
y_line_u = phase_betrag_ln(x_line, popt_u[0])

plt.figure(figsize=(8.5, 5.5), dpi=150)
plt.errorbar(
    ln_f,
    phi_rad,
    yerr=dphi_rad,
    fmt="o",
    color="#1f77b4",
    ecolor="#1f77b4",
    elinewidth=1.2,
    capsize=3,
    label=r"Messwerte $|\varphi|$ mit $\Delta\varphi$",
)
plt.plot(
    x_line,
    y_line_w,
    "-",
    color="#d62728",
    linewidth=2.0,
    label=(
        f"Gewichteter Fit: $\\tau = ({tau_w_ms:.4f} \\pm"
        f" {dtau_w_ms:.4f})\\,\\mathrm{{ms}}$"
    ),
)
plt.plot(
    x_line,
    y_line_u,
    "--",
    color="#2ca02c",
    linewidth=1.5,
    label=(
        f"Ungewichteter Fit: $\\tau = ({tau_u_ms:.4f} \\pm"
        f" {dtau_u_ms:.4f})\\,\\mathrm{{ms}}$"
    ),
)

plt.title(r"Phasenverschiebung über $\ln(\nu/\mathrm{Hz})$ (Aufgabe c)", fontsize=12)
plt.xlabel(r"$\ln(\nu / \mathrm{Hz})$", fontsize=11)
plt.ylabel(r"Phasenverschiebung $|\varphi|$ in $\mathrm{rad}$", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper left", fontsize=9.5)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_c_gelb.png")
plt.show()