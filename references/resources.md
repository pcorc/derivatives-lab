# References — resource ledger

Every external resource studied for this repo, with status and licensing notes. From the infographic "7 Option Pricing Models Every Quant Should Know."

| # | Model | Resource | Type | License | Study status |
|---|---|---|---|---|---|
| 1 | Black-Scholes | github.com/TFSM00/Black-Scholes-Calculator | Streamlit app | MIT | ✅ Read in full (README + BSM_streamlit.py). Notes + bugs in master doc §2.6 |
| 2 | Binomial | github.com/ivganev/binomial-option-pricing | Jupyter notebook | none stated | ✅ Read in full (README + notebook). Notes in master doc §3.4 |
| 3 | Monte Carlo | github.com/732jhy/Monte-Carlo-Option-Pricing | Python scripts | none stated | ✅ Read in full (European, Asian, Stochastic-Vol scripts). Notes in §4.4 & §7.4 |
| 4 | Finite Difference | github.com/732jhy/Finite-Difference-Option-Pricing | Python scripts | none stated | ✅ Read in full (methods + greeks scripts). Notes in §5.4 |
| 5 | Analytical Approx. | gist.github.com/rwev/4694f898ab972d402e07816a9f3fbd93 (BAW.py) | Gist | none stated | ✅ Read in full. Barone-Adesi-Whaley + FD greeks. Notes in §6.3 |
| 6 | Stochastic Vol | (infographic: "exploring implementations" — no link) | — | — | ✅ Covered via 732jhy Heston MC script + CodeArmo Heston article. Notes in §7.4 |
| 7 | Jump-Diffusion | codearmo.com/python-tutorial/merton-jump-diffusion-model-python | Tutorial article | site content | ✅ Read in full (simulation, closed form, smile, SPX calibration). Notes in §8.3 |

**Licensing note for Phase 1:** we implement all models from the mathematics (primary sources: Black-Scholes 1973, Merton 1973/1976, Cox-Ross-Rubinstein 1979, Barone-Adesi & Whaley 1987, Bjerksund-Stensland 1993/2002, Heston 1993, Longstaff-Schwartz 2001, Kou 2002; expository: Haug, *The Complete Guide to Option Pricing Formulas*; Clewlow & Strickland, *Implementing Derivative Models*; Roman, *Introduction to the Mathematics of Finance*; Andersen 2008 for the QE scheme). External code was studied for design lessons and bug archaeology, not copied — several of the resources carry no license, and ours will be cleaner anyway.
