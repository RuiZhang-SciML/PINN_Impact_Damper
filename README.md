# PINN Impact Damper

Waves in a chain of 20 containers joined by springs, with free ends. What differs
between the cases is the mass inside each container. The first container starts
with a velocity of -1, -2 or -10 m/s.

## 1. Responses and dispersion curves (Newmark-beta, about 10 s)

Needs only `numpy scipy matplotlib`. Run from the repository root:

```bash
python Case_Comparison/solve_cases.py      # responses of all cases
python Case_Comparison/compare_cases.py    # dispersion curves and all other figures
```

| Case | Inside each container | Name in the code |
|---|---|---|
| No internal mass | nothing | `linear` |
| Internal mass with spring | mass on a spring, no walls | `resonator` |
| Internal mass with impact | free mass that hits the walls, no spring | `impact` |
| Internal mass with spring and impact | mass on a spring that also hits the walls | `resonator_impact` |
| Reference | mass fixed to the container | `locked` |

To run only some cases:

```bash
python Case_Comparison/solve_cases.py --tag my_run --cases linear impact
python Case_Comparison/compare_cases.py --tag my_run
```

Output in `Results_Case_Comparison/<tag>/` (the default tag is `baseline`):

| File | Content |
|---|---|
| `<case>_v<speed>.npz` | Response: time, displacements `x`, `y`, velocities `vx`, `vy`, energies, impacts |
| `Comparison/1_displacement.png` | Displacement against time |
| `Comparison/2_space_time.png` | Wave travelling along the chain |
| `Comparison/3_dispersion.png` | **Dispersion curves**, measured and theoretical |
| `Comparison/4_internal_energy.png` | Energy held by the internal masses |
| `Comparison/5_output_spectrum.png` | Velocity spectrum at the far end |
| `Comparison/6_summary.png`, `summary.csv` | Main numbers for all cases |
| `Comparison/dispersion_peaks.csv` | Points of the dispersion curves |

Default parameters, and the option that changes each:

| Parameter | Value | Option |
|---|---|---|
| Containers | 20 | `--ndof` |
| Container mass, internal mass | 1 kg, 0.3 kg | `--m`, `--mu` |
| Chain spring, internal spring | 1 N/m, 0.3 N/m | `--k`, `--k-in` |
| Gap on each side | 1 m | `--gap` |
| Restitution (1 = no energy loss) | 1 | `--restitution` |
| Initial velocities | -1 -2 -10 m/s | `--v0` |
| Simulated time | 100 s | `--t-end` |

Use a new `--tag` for each parameter set. Add `--mat` to also save MATLAB files.

## 2. How strong is the impact nonlinearity?

```bash
python Case_Comparison/impact_nonlinearity.py --stability    # under 1 minute
```

Runs the impact case at 12 initial speeds (three nearly equal speeds each, to show
the scatter) and compares it with the theory of periodic impact waves, which is
explained at the top of the script. Output in `Results_Case_Comparison/nonlinearity/`:

| File | Content |
|---|---|
| `1_branches.png`, `branches.csv` | Theoretical branches over the simulated dispersion at 1, 2 and 10 m/s |
| `2_amplitude.png`, `sweep.csv` | Frequency shift, equivalent spring and blur against speed |
| `3_equivalent_spring.png`, `containers.csv` | Equivalent spring of every container against its impulse |
| `4_frequency_shift.png` | Frequency shift for every wavenumber and speed |
| `5_stability.png`, `stability.csv` | Growth of a small disturbance of each wave (`--stability`) |

## 3. Chain length and analytical results

```bash
python Case_Comparison/exact_solution.py  # analytical expression of the motion, tested
python Case_Comparison/analytical.py      # formulas for branches and limits, tested
python Case_Comparison/chain_length.py    # 1, 5, 10, 20, 50 and 100 containers
```

The derivations are in [`Case_Comparison/ANALYSIS.md`](Case_Comparison/ANALYSIS.md).
Results go to `exact_solution/`, `analytical/` and `chain_length/` in `Results_Case_Comparison/`.

Sections 2 to 4 use `exact_solution.py` for the impact chain (free masses, no damping, no
energy loss). Section 1 uses Newmark-beta, which also handles springs, damping and restitution.

## 4. Impact times of every container

```bash
python Case_Comparison/impact_times.py                      # 100 containers, 1, 2 and 10 m/s
python Case_Comparison/impact_times.py --ndof 20 --v0 10    # any number of containers
```

Compares the Newmark impact times with an independent solver without time-step error and
reports until when they agree. After that time single impacts are not predictable, because
tiny errors grow exponentially; use averages there. `--log <file.csv>` also checks a PINN
impact log. Output in `Results_Case_Comparison/impact_times_N<ndof>/`: `impacts_v<speed>.csv`
(every impact), `containers_v<speed>.csv` (first impact and count per container), two figures.

## 5. Step by step: linear chain, one container, impact counts

```bash
python Case_Comparison/linear_check.py          # linear chain against the exact solution
python Case_Comparison/single_container.py      # one container: formulas and 936 simulations
python Case_Comparison/single_container_analytical.py   # figures: formulas against simulation
python Case_Comparison/two_containers.py        # two containers: who hits first, energy, irregularity
python Case_Comparison/long_chains.py           # 3 to 100 containers: regular or irregular, energy
python Case_Comparison/impact_dispersion.py     # dispersion curve with impacts: formula against simulation
python Case_Comparison/nonlinear_law.py         # the nonlinearity as an effective mass (after impact_dispersion.py)
python Case_Comparison/branches.py              # number of branches, equivalent and polynomial spring (needs numba)
python Case_Comparison/branch_width.py          # width of the branches, formulas and simulation (needs numba)
python Case_Comparison/strike_branches.py       # branches and widths after a strike on container 1 (needs numba)
python Case_Comparison/impact_effect.py         # energy transfer and loss, nonlinearity, number of containers (needs numba)
python Case_Comparison/spring_and_energy.py     # equivalent stiffness against time and energy, four contacts (needs numba)
python Case_Comparison/picked_curve.py          # dispersion curve picked from the simulation, then compared (needs numba)
python Case_Comparison/picked_springs.py        # picked curves for linear, cubic, z^19 springs and impact (needs numba)
python Case_Comparison/theory.py                # analytical dispersion relation against simulation, see THEORY.md (needs numba)
python Case_Comparison/theory_equations.py      # further closed equations: impact times, decay, polynomial, loss (needs numba)
python Case_Comparison/impact_laws.py           # laws of the impact: gas law, radiation, trapped masses (needs numba)
python Case_Comparison/strong_loss.py           # strong energy loss, each wave cools at its own rate (needs numba)
python Case_Comparison/law_study.py             # proof of the dispersion law and parametric study (needs numba, sympy)
python Case_Comparison/nonlinearity_law.py      # where the nonlinearity comes from and how to write it (needs numba)
python Case_Comparison/three_links.py           # impact, nonlinearity and dispersion curve in one relation (needs numba, sympy)
python Case_Comparison/quantity_and_spring.py   # displacement, velocity or acceleration; linear or nonlinear spring (needs numba)
python Case_Comparison/power_spring.py          # smooth spring z^19 in place of the impact (needs numba)
python Case_Comparison/realistic.py             # practical case: energy loss, damping, forcing (needs numba)
python Case_Comparison/impact_distribution.py   # impacts per container, 100 containers
```

Results go to `linear_check/`, `single_container/` and `distribution_N100/` in
`Results_Case_Comparison/`. The formulas are in sections 7 and 8 (one container), 9 (two containers), 10 (longer chains), 11 (dispersion with impacts), 12 (the nonlinear law), 13 (literature), 14 (the practical system), 15 (number of branches), 16 (branch width), 17 (spring z^19) 18 (branches after a strike), 19 (choice of quantity, nonlinear springs) 20 (energy and other measures) 21 (stiffness and energy) 22 (picked curve), 23 (picked curves for springs), 24 (laws of the impact), 25 (strong loss), 26 (proof and parametric study), 27 (law of the nonlinearity) and 28 (one relation for all three) of `ANALYSIS.md`. The analytical derivation in one piece is in `THEORY.md`.

## 6. Paper: all figures and numbers

```bash
python Paper/simulate.py       # simulations, about 9 minutes on 4 cores
python Paper/peak_counts.py    # number of branches and visible peaks, 1 minute
python Paper/struck_chain.py   # strong strikes and the trapped mass, 1 minute
python Paper/scattering.py     # impact speed of the strongest decay, 1 minute
python Paper/exact_checks.py   # tests of the exact statements, 1 minute
python Paper/container_springs.py  # the average spring in each container (Fig. 14), 1 minute
python Paper/free_flights.py   # main theory without a spring in 36 cases (Table 6), 1 minute
python Paper/short_chains.py   # chains of 2, 4, 10 and 50 containers (Section 6), 15 seconds
python Paper/chain_ends.py     # other chain ends and strike positions (Table 7), 3 minutes
python Paper/more_peaks.py     # when a third peak appears (Appendix A), 1 minute
python Paper/branch_conditions.py  # conditions for one, two and more branches (Table 4), 4 minutes
python Paper/energy_sharing.py # why the energy is shared equally (Appendix D), 1 minute
python Paper/figures.py        # figures 3 to 14, B1 and D2
python Paper/drawings.py       # figures 1 and 2
```

Which script gives which figure or table: [`Paper/README.md`](Paper/README.md).
Results go to `Results_Case_Comparison/paper/`.

## 7. PINN versions (need TensorFlow)

| Case | Response | Dispersion |
|---|---|---|
| Internal mass with impact | `PINN/pinn_impact_chain_simulation_cli_revised.py` (uses `pinn_impact_chain_solver.py`) | `PINN/dispersion_pinn_impact_fields_transmission.py` |
| No internal mass | `Linear_Chain/pinn.py` (`Linear_Chain/newmark.py` for reference) | `Linear_Chain/dispersion.py` |

There is no PINN for the spring cases yet. A new impact run overwrites
`Results_free_free_100s/`. `Results/` holds earlier impact results and
`References/` the papers.

### Run the impact PINN locally

```bash
cd C:\Users\zharui\Documents\GitHub\PINN_Impact_Damper
```

```bash
conda activate tf2_env
```

```bash
python PINN/pinn_impact_chain_simulation_cli_revised.py --case low
python PINN/dispersion_pinn_impact_fields_transmission.py --case low
```

## 8. Run the impact PINN on ETH Euler

### 1) Upload the project to Euler

Run this from your LOCAL computer.

#### macOS / Linux terminal

Upload folder:

```bash
scp -r ~/Documents/GitHub/PINN_Impact_Damper/PINN \
zharui@euler.ethz.ch:~/PINN_Impact_Damper/
```

Upload one file only:

```bash
scp ~/Documents/GitHub/PINN_Impact_Damper/PINN/*.py \
zharui@euler.ethz.ch:~/PINN_Impact_Damper/PINN/
```

#### Windows PowerShell

Upload folder:

```powershell
scp -r "C:\Users\Rui\Documents\GitHub\PINN_Impact_Damper\PINN" zharui@euler.ethz.ch:~/PINN_Impact_Damper
```

Upload files:

```powershell
scp "C:\Users\zharui\Documents\GitHub\PINN_Impact_Damper\PINN\*.py" zharui@euler.ethz.ch:~/PINN_Impact_Damper/PINN
```

---

### 2) Log in to Euler

Run this on your **local computer terminal**:

```bash
ssh zharui@euler.ethz.ch
```

When prompted for password, enter:

```text
XXXXXX
```

If login is successful, you should see something like:

```bash
zharui@eu-login-xx:~$
```

Then log in again if needed, and check on Euler:

```bash
ls
```

Delete file or floder:

```bash
rm x.py
```

```bash
rm -r x
```

```bash
cd ~/PINN_Impact_Damper
```

---

### 3) Prepare the code

The job files are in the repository root. Upload them once from your LOCAL computer:

```bash
scp *.sbatch zharui@euler.ethz.ch:~/PINN_Impact_Damper/
```

On Euler, create the log folder once, or the jobs fail to start:

```bash
mkdir -p ~/PINN_Impact_Damper/logs
```

#### 3.1) First time only: Python environment

```bash
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6 eth_proxy
python -m venv ~/venvs/pinn_impact_gpu
source ~/venvs/pinn_impact_gpu/bin/activate
pip install numpy==1.26.4 scipy matplotlib h5py tensorflow
pip install numba   # only for realistic.py, branches.py, branch_width.py, power_spring.py, strike_branches.py, quantity_and_spring.py, impact_effect.py, spring_and_energy.py, picked_curve.py, picked_springs.py, theory.py, theory_equations.py, impact_laws.py, strong_loss.py, law_study.py, nonlinearity_law.py, three_links.py
pip install sympy   # only for law_study.py, three_links.py
```

#### 3.2) Edit a job file

```bash
vim pinn_impact.sbatch
```

Edit:
```bash
i
```

Exit: (Esc - :wq - Enter)
```bash
:wq
```

### 4) Run the code
Submit:
```bash
sbatch pinn_impact.sbatch high
```
See jobs:
```bash
squeue
```

See outputs
```bash
tail -f logs/impact_pinn_impact_pinn_912451.out
```
```bash
tail -f logs/impact_pinn_impact_pinn_912451.err
```

Cancel
```bash
scancel 912451
```
Submit the dispersion analysis after the simulation finishes:
```bash
sbatch dispersion_pinn_impact.sbatch all
```
### 5) Check output files on Euler

After the run finishes, check:

```bash
ls Results_free_free_100s
```

---

### 6) Download results back to your local computer

Exit to **local computer terminal**:

```bash
exit
```

Run on your **local computer terminal**:

#### macOS / Linux terminal

```bash
scp -r \
zharui@euler.ethz.ch:~/PINN_Impact_Damper/Results_free_free_100s \
~/Downloads/
```

#### Windows PowerShell

Example download to your Windows Downloads folder:

```powershell
scp -r zharui@euler.ethz.ch:~/PINN_Impact_Damper/Results_free_free_100s C:/Users/zharui/Downloads/
```

## Licence

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The licence does not cover the documents in `References/`, which
belong to their authors.
