import matplotlib.pyplot as plt

import numpy as np
from uncertainties import ufloat, unumpy as unp

# Wärmekapazität Kalorimeter
u = 0.1
T_warm = unp.uarray([89.4, 90.2, 90.0], u)   
m_warm = unp.uarray([257.1, 239.0, 235.0], u)  
T_kalt = unp.uarray([20.2, 22.1, 22.9], u)   
m_kalt = unp.uarray([408.1, 444.9, 462.7], u)  
T_m    = unp.uarray([43.3, 43.3, 42.8], u)   

c_W = 4.18  

cgmg = c_W * (m_warm * (T_warm - T_m) / (T_m - T_kalt) - m_kalt)

for i, x in enumerate(cgmg, start=1):
    print(f"cg*mg,{i} = {x.n:.1f} +- {x.s:.1f} J/K")

#Kupfer Wärmekapazität
c = np.array([1.685, 1.58, 2.27, 1.63])

mittel = c.mean()
sem = c.std(ddof=1) / np.sqrt(len(c))   # standardfehler mittelwert

print(f"c_k = {mittel:.2f} +- {sem:.2f} J/(g K)")

# Zinn wärmekapazität
cgmg = ufloat(395.8, 21)      # J/K
c_W = 4.18                    # J/(g K)

# Spezifische Wärmekapazität Zinn (Tabelle 3)
m_Sn = 138.63                 # g
T_w  = ufloat(21.2, 0.1)      # °C
m_W  = ufloat(682.5, 0.1)     # g
T_Sn = ufloat(75.6, 0.5)      # °C
T_m  = ufloat(22.8, 0.1)      # °C

c_Sn = (c_W * m_W + cgmg) * (T_m - T_w) / (m_Sn * (T_Sn - T_m))
print(f"c_Sn = {c_Sn:.2uS} J/(g K)")     # 0.710(64)

# Kupfer nochmal 
cu_c_neu = np.array([0.80284889, 0.64409908, 0.84960287, 0.83876428])

cu_mittel = cu_c_neu.mean()
cu_sem    = cu_c_neu.std(ddof=1) / np.sqrt(len(cu_c_neu))

print(f"c_k,neu = {cu_mittel:.2f} +- {cu_sem:.2f} J/(g K)")   # 0.78 +- 0.05