import numpy as np
LB = np.array([0.01, 1e-4, 0.01, -0.999, 1e-4]); UB = np.array([20.0, 1.0, 3.0, 0.999, 1.0])
g = np.random.default_rng(0)
perms = np.stack([g.permutation(5) for _ in range(5)], axis=1)
U = (perms + g.random((5, 5))) / 5
X = LB + U * (UB - LB)
np.set_printoptions(precision=4, suppress=True)
for i, x in enumerate(X):
    k, th, xi, rho, v0 = x
    print(i, x, "feller", round(2*k*th - xi*xi, 3), "kappa-rho*xi", round(k - rho*xi, 3))
