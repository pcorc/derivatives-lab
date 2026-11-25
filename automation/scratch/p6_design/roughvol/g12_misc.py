import numpy as np
from scipy import special as sp
H = 0.14
for R in (1e2, 1e4, 1e6):
    print(f"R={R:.0e}: tail Wc={sp.betainc(0.5+H,0.5-H,1/(1+R)):.6e}  asym (cosHpi/pi) R^-(H+.5)/(H+.5)={np.cos(H*np.pi)/np.pi*R**-(H+.5)/(H+.5):.6e}")
for H in (0.06,):
    for D in (1,5,20):
        print(f"H={H} D={D}: retained mass K=1000: {1-sp.betainc(0.5+H,0.5-H,1/(1+1000/D)):.6f}")
# documented truncation penalty K=500/1000 vs K=8000 (from g2 exact MSE/D^2H, H=.14 point-sampled)
mse = {1: (0.7920, 0.7911, 0.7900), 5: (0.7280, 0.7267, 0.7253), 20: (0.7095, 0.7070, 0.7044)}
for D, (a, b, c) in mse.items():
    print(f"D={D}: penalty K=500 {a/c-1:+.4f}, K=1000 {b/c-1:+.4f} vs K=8000")
