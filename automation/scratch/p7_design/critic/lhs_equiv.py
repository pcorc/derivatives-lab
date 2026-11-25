"""Critic probe: is the readers' LHS (Generator.permuted on a tiled (d, n) array, axis=1) bit-identical
to the contract CH4 normative algorithm (d successive rng.permutation(n), then rng.random((n, d)))?"""
import numpy as np
print("numpy", np.__version__)
for n, d in [(5, 4), (5, 5), (7, 3)]:
    g1 = np.random.default_rng(0)
    U1 = (g1.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + g1.random((n, d))) / n
    g2 = np.random.default_rng(0)
    perms = np.stack([g2.permutation(n) for _ in range(d)], axis=1)
    U2 = (perms + g2.random((n, d))) / n
    print(n, d, "identical:", np.array_equal(U1, U2), "max diff", np.max(np.abs(U1 - U2)))
    print("  reader strata col0:", np.floor(U1[:, 0] * n).astype(int), " CH4:", np.floor(U2[:, 0] * n).astype(int))
