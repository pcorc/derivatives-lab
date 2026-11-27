"""Round-3 critic: VC-G8 Carr-Lee ATM IVs (rho 0) with the own Lewis pricer of r3_fj.py."""
from r3_fj import atm_call, iv
for xi in (0.4, 0.8, 1.2):
    print(f"xi {xi}: ATM IV {100*iv(atm_call(1.0, (2.0, 0.04, xi, 0.0, 0.04)), 1.0):.6f} vol pts")
