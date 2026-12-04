import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


t_us = np.array([0.0, 25.0, 37.5, 50.0, 62.5, 75.0, 100.0, 125.0, 150.0])
Y = np.array([0.0, -0.63, -0.82, -1.14, -1.39, -1.71, -2.21, -2.81, -3.51])


# 2. Geradenmodell definieren: Y(t) = a * t + b
def linear_func(t, a, b):
  return a * t + b


# Fit durchführen und Parameter (popt) sowie Kovarianzmatrix (pcov) erhalten
popt, pcov = curve_fit(linear_func, t_us, Y)

a = popt[0]
b = popt[1]

# Standardfehler aus der Diagonale der Kovarianzmatrix entnehmen
da = np.sqrt(pcov[0, 0])  # Fehler der Steigung Δa
db = np.sqrt(pcov[1, 1])  # Fehler des Achsenabschnitts Δb

# Zeitkonstante tau = RC = -1 / a und Fehlerfortpflanzung Δτ = Δa / a^2
tau_us = -1.0 / a
dtau_us = da / (a**2)

print("=== Ergebnisse mit Kovarianzmatrix (pcov) ===")
print(f"Steigung a         = {a:.6f} ± {da:.6f} 1/µs")
print(f"Achsenabschnitt b  = {b:.4f} ± {db:.4f}")
print(f"Zeitkonstante RC   = {tau_us:.2f} ± {dtau_us:.2f} µs")

# 3. Diagramm erstellen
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

info_text = (
    f"Steigung $a = ({a:.5f} \\pm {da:.5f})\\,\\mu\\mathrm{{s}}^{{-1}}$\n"
)
plt.text(
    0.04,
    0.10,
    info_text,
    transform=plt.gca().transAxes,
    fontsize=10,
    bbox=dict(
        boxstyle="round,pad=0.4", facecolor="#fff8e7", edgecolor="#2736d6"
    ),
)

plt.title(
    "Kondensatorentladung: Halblogarithmische Darstellung (Aufgabe a)",
    fontsize=12,
)
plt.xlabel(r"Zeit $t$ in $\mu\mathrm{s}$", fontsize=11)
plt.ylabel(
    r"Normierte logarithmierte Spannung $Y = \ln(U_C / U_{\max})$", fontsize=11
)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper right", fontsize=9.5)
plt.tight_layout()

plt.savefig("diagramm_aufgabe_a_pcov.png")
plt.show()





