# PINN Impact Damper

PINN simulation of a 20-DOF free-free chain with internal impact dampers, plus a
plain linear chain (no internal masses) for comparison. The left mass starts with
a velocity of -1, -2 or -10 m/s (`low`, `medium`, `high`).

## Files

| Path | Purpose |
|---|---|
| `PINN/pinn_impact_chain_simulation_cli_revised.py` | Runs the multi-impact PINN simulation (`--case low/medium/high/all`) |
| `PINN/pinn_impact_chain_solver.py` | PINN class, impact detection, velocity update, Newmark solver |
| `PINN/dispersion_pinn_impact_fields_transmission.py` | Spectra, dispersion maps, energy and transmission from saved results |
| `Case_Comparison/solve_cases.py` | Newmark-beta solution of five chains: no internal mass, locked, spring, impact, spring + impact |
| `Case_Comparison/compare_cases.py` | Figures and tables comparing those cases |
| `Linear_Chain/newmark.py`, `Linear_Chain/pinn.py` | Linear chain solved with Newmark-beta and with one PINN (`--ndof`) |
| `Linear_Chain/dispersion.py` | FFT and dispersion analysis of the linear chain |
| `pinn_impact.sbatch`, `dispersion_pinn_impact.sbatch` | Euler job files |
| `Results/` | Earlier low/medium/high results |
| `References/` | Papers |

Requires `numpy scipy matplotlib tensorflow`. Run all commands from the repository root.
A new run overwrites the results in `Results_free_free_100s/`.

## Compare the internal-mass cases (Newmark only, no TensorFlow)

```bash
python Case_Comparison/solve_cases.py
python Case_Comparison/compare_cases.py
```

Figures and tables go to `Results_Case_Comparison/baseline/Comparison/`. Use a new
`--tag` for each parameter set, for example:

```bash
python Case_Comparison/solve_cases.py --tag soft_spring --k-in 0.1
python Case_Comparison/compare_cases.py --tag soft_spring
```

Main options: `--v0`, `--ndof`, `--mu`, `--k-in`, `--gap`, `--restitution`, `--c`,
`--c-in`, `--t-end`, `--mat` (also save MATLAB files). See `--help` for all.

## Run locally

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

## Run on ETH Euler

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
