import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# 1 Diagramm
t_us = np.array([0.0, 25.0, 37.5, 50.0, 62.5, 75.0, 100.0, 125.0, 150.0])
Y = np.array([0.0, -0.63, -0.82, -1.14, -1.39, -1.71, -2.21, -2.81, -3.51])
dY = np.full_like(Y, 0.05)

def linear_func(t, a, b):
  return a * t + b

popt, pcov = curve_fit(linear_func, t_us, Y)
a = popt[0]
b = popt[1]

# Bestimmtheitsmaß 
Y_fit = linear_func(t_us, a, b)

SS_res = np.sum((Y - Y_fit)**2)
SS_tot = np.sum((Y - np.mean(Y))**2)

R_squared = 1 - (SS_res / SS_tot)

print(f"Bestimmtheitsmaß R² = {R_squared:.5f}")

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

plt.errorbar(
    t_us, Y, yerr=dY,
    fmt="o",
    color="#1f77b4",
    markersize=6,
    capsize=3,
    elinewidth=1,
    label="Messwerte mit Fehlerbalken"
)
plt.plot(
    t_line,
    Y_line,
    "-",
    color="#d62796",
    linewidth=2.0,
    label=(
        f"Ausgleichsgerade: $Y(t) = ({a:.5f} \\pm {da:.5f})\\,\\mu\\mathrm{{s}}^{{-1}}"
        f" \\cdot t + ({b:.3f} \\pm {db:.3f})$"
        f"\n$R^2 = {R_squared:.5f}$"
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

# 2 Diagramm
ln_f = np.array([3.689, 4.605, 5.298, 5.991, 6.397, 6.685, 6.908, 7.601, 8.294, 8.700, 8.987, 9.210, 9.903, ])
A_norm = np.array([1.000, 1.000, 0.971, 0.914, 0.857, 0.829, 0.771, 0.514, 0.314, 0.229, 0.143, 0.143, 0.057,])

def tiefpass_ln(x, tau):
  f = np.exp(x)
  return 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f * tau) ** 2)

popt, pcov = curve_fit(tiefpass_ln, ln_f, A_norm, p0=[130e-6])
tau_s = popt[0]
dtau_s = np.sqrt(pcov[0, 0])

tau_us = tau_s * 1e6
dtau_us = dtau_s * 1e6

print("=== Ergebnisse Aufgabe b ===")
print(f"Zeitkonstante tau = RC = {tau_us:.2f} ± {dtau_us:.2f} µs")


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
    color="#d627a1",
    linewidth=2.0,
    label=f"Fit: $\\tau = RC = ({tau_us:.1f} \\pm {dtau_us:.1f})\\,\\mu\\mathrm{{s}}$",
)
plt.xlabel(r"$\ln(\nu / \mathrm{Hz})$", fontsize=11)
plt.ylabel(r"Relativamplitude $A(\nu) / U_0$", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper right", fontsize=10)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_b_direkt.png")
plt.show()
ln_f = np.array([5.30, 6.00, 6.40, 6.69, 6.91, 7.60, 8.29, 8.70, 8.99, 9.21, 9.90])
phi_rad = np.array([0.050, 0.151, 0.188, 0.201, 0.251, 0.251, 0.452, 0.528, 0.503, 0.440, 0.503])
dphi_rad = np.array([0.050, 0.101, 0.075, 0.050, 0.063, 0.063, 0.050, 0.075, 0.050, 0.063, 0.126])

def phase_betrag_ln(x, tau):
  v = np.exp(x)
  return np.arctan(2.0 * np.pi * v * tau)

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
plt.xlabel(r"$\ln(\nu / \mathrm{Hz})$", fontsize=11)
plt.ylabel(r"Phasenverschiebung $|\varphi|$ in $\mathrm{rad}$", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper left", fontsize=9.5)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_c_gelb.png")
plt.show()

# Diagramm 3
ln_f = np.array(
    [5.30, 6.00, 6.40, 6.69, 6.91, 7.60, 8.29, 8.70, 8.99, 9.21, 9.90]
)
phi_rad = np.array([0.050, 0.151, 0.188, 0.201, 0.251, 0.251, 0.452, 0.528, 0.503, 0.440, 0.503,])
dphi_rad = np.array([0.050, 0.101, 0.075, 0.050, 0.063, 0.063, 0.050, 0.075, 0.050, 0.063, 0.126,])

ln_f_fit = ln_f[:-3]
phi_rad_fit = phi_rad[:-3]
dphi_rad_fit = dphi_rad[:-3]

ln_f_aus = ln_f[-3:]
phi_rad_aus = phi_rad[-3:]
dphi_rad_aus = dphi_rad[-3:]


def phase_betrag_ln(x, tau):
  v = np.exp(x)
  return np.arctan(2.0 * np.pi * v * tau)

popt_w, pcov_w = curve_fit(
    phase_betrag_ln,
    ln_f_fit,
    phi_rad_fit,
    sigma=dphi_rad_fit,
    absolute_sigma=True,
    p0=[10e-6],
)
tau_w_ms = popt_w[0] * 1e3
dtau_w_ms = np.sqrt(pcov_w[0, 0]) * 1e3

print(f"Gewichtet: tau = ({tau_w_ms:.4f} ± {dtau_w_ms:.4f}) ms")

x_line = np.linspace(min(ln_f) - 0.2, max(ln_f) + 0.2, 300)
y_line_w = phase_betrag_ln(x_line, popt_w[0])

plt.figure(figsize=(8.5, 5.5), dpi=150)

plt.errorbar(
    ln_f_fit,
    phi_rad_fit,
    yerr=dphi_rad_fit,
    fmt="o",
    color="#1f77b4",
    ecolor="#1f77b4",
    elinewidth=1.2,
    capsize=3,
    label=r"Messwerte $|\varphi|$ mit $\Delta\varphi$",
)

# Ausgeschlossene letzte 3 Messwerte
plt.errorbar(
    ln_f_aus,
    phi_rad_aus,
    yerr=dphi_rad_aus,
    fmt="o",
    color="gray",
    ecolor="gray",
    mfc="none",
    elinewidth=1.0,
    capsize=3,
    label=r"Ausgeschlossene Werte (letzte 3)",
)

plt.plot(
    x_line,
    y_line_w,
    "-",
    color="#d627a1",
    linewidth=2.0,
    label=(
        f"Gewichteter Fit: $\\tau = ({tau_w_ms:.4f} \\pm"
        f" {dtau_w_ms:.4f})\\,\\mathrm{{ms}}$"
    ),
)
plt.xlabel(r"$\ln(\nu / \mathrm{Hz})$", fontsize=11)
plt.ylabel(r"Phasenverschiebung $|\varphi|$ in $\mathrm{rad}$", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper left", fontsize=9.5)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_c2.png")
plt.show()