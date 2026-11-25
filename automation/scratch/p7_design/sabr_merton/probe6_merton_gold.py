import numpy as np
from merton_ref import merton, bs, iv
# MS-04 / CodeArmo
print("MS-04 series", merton(100, 100, 1, .02, 0, .2, 1, 0, .3)[0], "BS", bs(100, 100, 1, .02, 0, .2))
# MS-17: delta->0, mu=-.1: Merton vs BS(sigma) and vs Poisson mixture
print("MS-17 Merton(delta=1e-8)", merton(100, 100, 1, .03, 0, .2, 1, -.1, 1e-8)[0], "BS", bs(100, 100, 1, .03, 0, .2))
# MS-26 put
print("MS-26 put", merton(100, 100, 1, .02, 0, .2, 100, -.743, .2, "put", kmax=600)[0])
# MS-03 call (lam T=100, mu=.5, delta=.5)
print("MS-03 call full", merton(100, 100, 1, .02, 0, .2, 100, .5, .5, kmax=800)[0])
