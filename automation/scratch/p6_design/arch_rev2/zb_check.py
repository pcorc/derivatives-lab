from scipy.stats import norm, binom
zb = lambda m, a: norm.isf(a/(2*m))
print("z_B(3,.01)", zb(3, .01), "z_B(33,.01)", zb(33, .01), "z_B(11,.01)", zb(11,.01))
print("FWER 33 cells at z_B(3)", 1 - (1 - .01/3)**33, "0.99^60", .99**60)
print("P(Binom(60,.99) >= 57)", binom.sf(56, 60, .99))
p = 2*norm.cdf(2) - 1
for m in (1, 3, 4, 11):
    lo = binom.ppf(.01/m/2, 60, p) if True else None
    print("2-SE coverage p", p, "m", m, "binomial lower quantile at .01/m (one-sided)", binom.ppf(.01/m, 60, p)/60)
# HAR
import numpy as np
y = np.arange(30.); t = 29
print("literal", y[t-5:t+1].sum()/5, y[t-20:t+1].sum()/20, "means", y[t-5:t+1].mean(), y[t-20:t+1].mean(), "corsi", y[t-4:t+1].mean(), y[t-21:t+1].mean())
