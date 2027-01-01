# Figures and numbers of the paper

Run these commands from the repository root, in this order. They need Python 3.10 or newer.

```bash
pip install numpy scipy matplotlib numba sympy
python Paper/simulate.py
python Paper/peak_counts.py | tee Results_Case_Comparison/paper/data/peak_counts.log
python Paper/struck_chain.py | tee Results_Case_Comparison/paper/data/struck_chain.log
python Paper/scattering.py | tee Results_Case_Comparison/paper/data/scattering.log
python Paper/exact_checks.py | tee Results_Case_Comparison/paper/data/exact_checks.log
python Paper/container_springs.py | tee Results_Case_Comparison/paper/data/container_springs.log
python Paper/free_flights.py | tee Results_Case_Comparison/paper/data/free_flights.log
python Paper/short_chains.py | tee Results_Case_Comparison/paper/data/short_chains.log
python Paper/chain_ends.py | tee Results_Case_Comparison/paper/data/chain_ends.log
python Paper/more_peaks.py | tee Results_Case_Comparison/paper/data/more_peaks.log
python Paper/branch_conditions.py | tee Results_Case_Comparison/paper/data/branch_conditions.log
python Paper/energy_sharing.py | tee Results_Case_Comparison/paper/data/energy_sharing.log
python Paper/figures.py
python Paper/drawings.py
```

All random starts have fixed seeds. The figures are drawn in Liberation Serif; without this font a similar one is used.

Output in `Results_Case_Comparison/paper/`:

| Folder | Content |
|---|---|
| `figures/` | `Fig1` to `Fig14`, `FigB1` and `FigD2` as PDF and PNG |
| `raw/` | One log per analysis with the printed numbers, and the figures before restyling |
| `data/` | Averaged spectra, and the logs of the scripts in this folder that are run directly |

## The theory in one paragraph

The main theory uses no spring. The internal masses fly freely between the walls with many different speeds, equation (8)
of the paper. Together with the exact relation (4) this gives the spectrum (10), whose peaks are the branches. The average
spring (11) is a shortcut that gives the explicit branch equation (13).

## Where each result comes from

The analyses are in `Case_Comparison/`, except those marked with *, which are in this folder.

| Result in the paper | Script | Log |
|---|---|---|
| Fig. 1 (model) | `drawings.py`* | |
| Fig. 2 (approach) | `drawings.py`*, `picked_curve.py` | |
| Fig. 3 (picked branches) | `picked_curve.py` | `raw/picked_curve.log` |
| Fig. 4(a)-(c), Sections 3.5 and 4.1 (number of peaks) | `peak_counts.py`* | `data/peak_counts.log` |
| Fig. 4(d)-(f), Table 4, Sections 3.5 and 4.1 (conditions for one, two and more peaks) | `branch_conditions.py`* | `data/branch_conditions.log` |
| Fig. 5, Fig. 7, Table 5 (theory against simulation, index) | `theory.py`; index of the main theory: `free_flights.py`* | `raw/theory.log`, `data/free_flights.log` |
| Fig. 6(a), (b), (d) (parametric study) | `law_study.py`, `more_cases.py`* | `raw/law_study.log`, `raw/more_cases.log` |
| Fig. 6(c), Table 6 (main theory in 36 cases) | `free_flights.py`* | `data/free_flights.log` |
| Section 4.5 (whole spectra with linear and nonlinear springs) | `free_flights.py`* | `data/free_flights.log` |
| Fig. 8, Table 8 (impact, nonlinearity, dispersion curve) | `three_links.py` | `raw/three_links.log` |
| Fig. 9(a), Section 4.4 (impact rate and times) | `energy_sharing.py`* | `data/energy_sharing.log` |
| Fig. 9(b), Table 9 (decay) | `theory_equations.py` | `raw/theory_equations.log` |
| Fig. 9(c), Sections 3.7 and 4.4 (strongest decay) | `scattering.py`* | `data/scattering.log` |
| Sections 2.2 and 4.1 (strong strike, trapped mass) | `struck_chain.py`* | `data/struck_chain.log` |
| Sections 3.4 to 3.6 and 4.1, Appendix A (tests of the exact statements) | `exact_checks.py`* | `data/exact_checks.log` |
| Section 3.5, Appendix A (when a third peak appears) | `more_peaks.py`* | `data/more_peaks.log` |
| Fig. D2, Appendix D (why the energy is shared equally) | `energy_sharing.py`* | `data/energy_sharing.log` |
| Section 4.2, Table 7 (ends of the chain, place of the strike) | `chain_ends.py`* | `data/chain_ends.log` |
| Section 6 (very short chains) | `short_chains.py`* | `data/short_chains.log` |
| Fig. 10, Table 10 (internal springs) | `picked_springs.py` | `raw/picked_springs.log` |
| Fig. 11, Section 4.6 (weak energy loss) | `theory_equations.py` | `raw/theory_equations.log` |
| Fig. 12, Table C2 (impact as a spring, trapped masses) | `bouncing_mass.py`* | `raw/bouncing_mass.log` |
| Fig. 13 (origin of the nonlinearity) | `nonlinearity_law.py` | `raw/nonlinearity_law.log` |
| Fig. 14, Section 5.2 (what the average spring means) | `container_springs.py`* | `data/container_springs.log` |
| Fig. B1, Table B1 (strong energy loss) | `strong_loss.py` | `raw/strong_loss.log` |
| Appendix C (single internal mass) | `impact_laws.py` | `raw/impact_laws.log` |

`simulate.py` runs the analyses and keeps their figures as objects. `style.py` holds the style of the figures, and
`figures.py` draws them again in that style with the equation numbers of the paper.

The derivations are in [`Case_Comparison/THEORY.md`](../Case_Comparison/THEORY.md). The equation numbers there and in
`Case_Comparison/` differ from those in the paper.
