# Analytical results for the impact chain

Containers `m` joined by springs `k`; a free mass `μ` in each container with clearance
`D` on both sides; elastic impacts and no damping. `z = x − y` is the relative
displacement, and

$$\omega_0=\sqrt{k/m},\qquad m_r=\frac{m\mu}{m+\mu},\qquad \Omega(\kappa)=2\omega_0\left|\sin\frac{\kappa}{2}\right| .$$

With fixed `μ/m` and `N`, scaling length by `D` and time by `1/ω0` leaves one
parameter: `v0 / (D ω0)`. Numbers below use `m = 1, μ = 0.3, k = 1, D = 1`.
`analytical.py` and `exact_solution.py` test every formula marked **[tested]**.

## 1. One container (N = 1): exact

No spring acts, so the relative speed stays `v0` between impacts and only changes sign.

| Quantity | Result |
|---|---|
| Impulse per impact | $J = 2 m_r v_0$ |
| Bouncing frequency | $\omega_f = \dfrac{\pi v_0}{2D} = \dfrac{\pi J}{4 m_r D}$ |
| Share of the energy in bouncing | $\dfrac{m_r}{m} = \dfrac{\mu}{m+\mu} = 23.1\%$ |
| Equivalent spring | $k_{eq} = \dfrac{\sum J D}{\int z^2dt} = \dfrac{3J^2}{4 m_r D^2} = \dfrac{3 m_r v_0^2}{D^2}$ |

The last line uses the mean of `z²` for a triangle wave of height `D`, which is `D²/3`,
and two impacts in each period `4D/v0`.

## 2. Travelling wave in an infinite chain

Assume period `2π/ω`, one impact on each wall per period, and the same motion in every
container with delay `κ/ω`. The impulses `+J, −J` contain only odd harmonics `n`, each of
amplitude `2J/T`. This is the same relation as (A9) of the Word note in `References/`, which came first.
Harmonic `n` has frequency `nω` **and wavenumber `nκ`**. Solving the linear
equations for each harmonic and requiring `|z| = D` at impact gives **[tested]**

$$\frac{D}{J}=\frac{\pi}{4\mu\omega}+\frac{2\omega}{\pi m}\sum_{n=1,3,5\ldots}\frac{1}{n^2\omega^2-\Omega^2(n\kappa)} .$$

A root is a wave only if `|z| ≤ D` during the whole period. If every `Ω(nκ)` is
replaced by `Ω(κ)`, the sum becomes `(π / 4ωΩ) tan(πΩ / 2ω)`. That shorter formula is
exact only at `κ = π/2` and `κ = π`.

### Number of branches

Each harmonic gives a pole at `ω = Ω(nκ)/n`, so the equation has infinitely many roots.
The condition `|z| ≤ D` leaves a few of them, and fewer as `J` grows.

### Weak impacts (small J)

Near the pole of harmonic `n` only that term matters **[tested for n = 1]**:

$$\omega \simeq \frac{\Omega(n\kappa)}{n}+\frac{J}{\pi m n^2 D} .$$

`n = 1` is the plain chain, slightly stiffened. `n = 3, 5, …` are the subharmonic branches.

### Strong impacts (large J): top branch

Write the sum as `Σ 1/(n²ω²)` plus a remainder of order `ω⁻⁴`. With
`Σ (1 − cos nκ)/n⁴ = π²κ²/16 − πκ³/24` for odd `n` and `0 ≤ κ ≤ π` **[tested]**:

$$\omega = \omega_f+\frac{J k\,\kappa^2(3\pi-2\kappa)}{12\,D m^2\omega^2},\qquad \omega_f=\frac{\pi J}{4 m_r D} .$$

The branch starts at `ω_f` for long waves and becomes flat as `J` grows.

### Crossover

`ω_f` passes the highest frequency of the locked chain, `2√(k/(m+μ))`, at

$$J^*=\frac{8 m_r D}{\pi}\sqrt{\frac{k}{m+\mu}}=0.52\ \mathrm{N\,s} .$$

This is an estimate of where the regime changes, not an exact threshold.

## 3. Why fast impacts look like a locked mass

Let `X = (m x + μ y)/(m+μ)` be the centre of mass of one cell. Impacts are internal, so

$$(m+\mu)\ddot X_i = k(x_{i+1}-2x_i+x_{i-1}),\qquad x_i = X_i+\frac{\mu}{m+\mu}z_i .$$

If `z` bounces much faster than the chain moves, its average is zero and `x` can be
replaced by `X`. The slow waves then follow a chain of mass `m + μ`:

$$\omega_{slow}(\kappa)\simeq 2\sqrt{\frac{k}{m+\mu}}\sin\frac{\kappa}{2},\qquad
\text{shift}=\frac{1}{\sqrt{1+\mu/m}}-1=-12.3\% .$$

The bouncing energy of a cell is then nearly constant. Container 1 receives the share
`μ/(m+μ)` at `t = 0` and keeps it **[tested]**. This is leading order only: the simulated
shift is −13 to −15 %, slightly lower because the bouncing speeds are
spread (section 11).

## 4. When does the first wave cause impacts?

Before any impact the chain is linear and `y = 0`. The front moves each inner container
by `v0/ω0`, with an Airy overshoot of 1.274 (largest value of the integral of `Ai`).
Impacts on the first pass therefore need **[tested]**

$$v_0 > \frac{D\omega_0}{1.274}=0.785\ \mathrm{m/s} .$$

The free end moves about twice as far, so impacts start there at about half this speed.
Below these speeds, impacts still happen later because the whole chain drifts away
from the masses at rest.

## 5. What has no formula here

The blurred regime between the two limits is irregular, and the lower wave branches are
unstable (`impact_nonlinearity.py --stability`). It needs simulation and statistics.
Waves with other impact patterns, damping and energy loss are not covered.

## 6. Full solution of the finite chain

**Equations.** With impulse `J_q` on container `c_q` at time `t_q`:

$$m\ddot x_i=k(x_{i+1}-2x_i+x_{i-1})+\sum_q J_q\,\delta_{i c_q}\,\delta(t-t_q),\qquad
\mu\ddot y_i=-\sum_q J_q\,\delta_{i c_q}\,\delta(t-t_q),$$

with free ends, `x = y = 0` and only container 1 moving, at `v0`, for `t = 0`.

**Response to one unit velocity kick.** The free-free modes give

$$G_{ic}(t)=\frac{t}{N}+\sum_{j=1}^{N-1}\phi_j(i)\,\phi_j(c)\,\frac{\sin\omega_j t}{\omega_j},\quad
\omega_j=2\omega_0\sin\frac{j\pi}{2N},\quad
\phi_j(i)=\sqrt{\tfrac{2}{N}}\cos\frac{j\pi(i-\frac12)}{N}.$$

**Motion.** The equations are linear between impacts, so the kicks add up **[tested]**:

$$x_i(t)=v_0G_{i1}(t)+\sum_{t_q<t}\frac{J_q}{m}G_{ic_q}(t-t_q),\qquad
y_i(t)=-\sum_{\substack{t_q<t\\ c_q=i}}\frac{J_q}{\mu}(t-t_q).$$

**Impacts.** `t_q` is the first time after `t_{q-1}` at which some `|x_i − y_i| = D` with the
mass moving into the wall, and

$$J_q=-2m_r\left[\dot x_{c_q}-\dot y_{c_q}\right]_{t_q^-}.$$

Each impact is thus given by the earlier ones. The motion and the impulses are explicit; the
impact times are roots of an equation that mixes `t` with sines.

**Where the times are explicit.** For `N = 1`, `t_q = (2q − 1)D/|v0|`. Already for `N = 2` the
first impact solves

$$\frac{t}{2}+\frac{\sin(\sqrt2\,\omega_0t)}{2\sqrt2\,\omega_0}=\frac{D}{|v_0|},$$

which has the form of Kepler's equation and no solution in elementary functions.

**First impact in a long chain.** Before anything returns from the far end **[tested]**

$$x_i(t)=v_0\int_0^t\left[J_{2i-2}(2\omega_0s)+J_{2i}(2\omega_0s)\right]ds$$

(Bessel functions), so the first impact of container 1 is the root of `|x_1| = D`. For large `v0`

$$t_1\simeq\frac{D}{|v_0|}\left[1+\frac16\left(\frac{D\omega_0}{v_0}\right)^2\right].$$

**Limits.** The formula needs elastic impacts and no damping as written. Restitution `r` replaces
the factor 2 in `J_q` by `1 + r`. The formula is exact, but late impact times remain
unpredictable, because errors in early times grow from impact to impact.

## 7. One container held by a spring

The simplest model of a container that feels its neighbours: mass `m` on a spring `k` to the
ground, a free mass `μ` inside, start at `x = 0` with speed `v0`. Only two numbers matter:

$$\alpha=\frac{v_0}{D\omega_0}\ \text{(impact strength)},\qquad \varepsilon=\frac{\mu}{m}\ \text{(mass ratio)}.$$

`single_container.py` tests the results below over 936 simulations **[tested]**.

**First impact.** Until then `x = (v0/ω0) sin ω0t` and `y = 0`, so impacts need `α > 1` and

$$t_1=\frac{1}{\omega_0}\arcsin\frac1\alpha,\qquad
J_1=-2m_r v_0\sqrt{1-\frac1{\alpha^2}},\qquad
\frac{E_\mu}{E_0}=\frac{4\varepsilon}{(1+\varepsilon)^2}\left(1-\frac1{\alpha^2}\right).$$

The last one is the share of the energy given to the internal mass. Without the spring
(`N = 1` in the chain) `t_1 = D/v0`, and with restitution `r` the later impacts are at

$$t_q=\frac{D}{v_0}\left[1+2\,\frac{r^{1-q}-1}{1-r}\right]\quad\left(r=1:\ t_q=\frac{(2q-1)D}{v_0}\right).$$

**Later impacts** follow from section 6 with one mode, `G(t) = sin(ω0t)/ω0`. Their times are
roots of `|x − y| = D` and have no elementary formula.

**Frequency for strong impacts.** Write `x = X + βz` with the centre of mass `X`,
`β = μ/(m+μ)`, and let `z` bounce fast between the walls with energy `E_b = m_r v0²/2`. The
spring pulls on the bouncing mass with the slowly changing force `f = kβX`. For a particle in a
box the action `∮ p dz` stays constant under slow changes, which to second order in `f` gives

$$E_b(X)\simeq E_b+\frac{f^2D^2}{12E_b}.$$

This extra energy grows with `X²`, so it acts as a small extra spring:

$$k_{eff}=k\left[1+\frac{k\beta^2D^2}{6E_b}\right]\quad\Rightarrow\quad
\frac{\omega}{\omega_0}=\frac{1}{\sqrt{1+\varepsilon}}\left[1+\frac{\varepsilon}{6(1+\varepsilon)}\,\frac{1}{\alpha^2}\right].$$

The first factor is the locked mass; the nonlinearity fades as `1/α²`. The number of
impacts per natural period tends to `πα`.

**Regular or irregular.** The growth rate of a small disturbance is computed along each run. The
motion is irregular just above first contact (`α` up to about 1.03) and in a narrow band between
`α` = 1.4 and 2 that depends on `ε`. Elsewhere it is regular. This holds for a container that is
**kicked** from its rest position. If it is pulled and released instead, the motion is irregular
(section 9).

## 8. One container: all impact times, and the dispersion curve it predicts

`single_container_analytical.py` compares these with simulations **[tested]**. They are the first
correction to the limit of strong impacts, not exact results.

**Motion.** With `ω` from section 7 and `T(·)` the triangle wave between `−1` and `1`,

$$X=\frac{v_0}{(1+\varepsilon)\,\omega}\sin\omega t,\qquad z=D\,T(\text{bounce phase}),\qquad
x=X+\frac{\varepsilon z}{1+\varepsilon},\qquad y=X-\frac{z}{1+\varepsilon}.$$

**Impact times.** Between impacts `z'' = −ω0²(X + βz)`. Three small effects of order `1/α²` change
the time between impacts:

| Effect | Relative change of the bounce rate |
|---|---|
| The spring force grows while the mass makes its first crossing; mean speed rises | $+\dfrac{1}{2(1+\varepsilon)\alpha^2}$ |
| The part `βz` of the spring force slows the mass near the walls | $-\dfrac{\varepsilon}{6(1+\varepsilon)\alpha^2}$ |
| The slowly changing force `ω0²X` slows the bounce when `X` is large | $-\dfrac{\sin^2\omega_l t}{3(1+\varepsilon)\alpha^2}$ |

with `ω_l = ω0/√(1+ε)`. Integrating the sum in time gives a clock that advances by the same amount
`2D/v0` between impacts:

$$S(t)=t+\frac{1}{6(1+\varepsilon)\alpha^2}\left[(2-\varepsilon)\,t+\frac{\sin2\omega_lt}{2\omega_l}\right],
\qquad S(t_q)=S(t_1)+\frac{2(q-1)D}{v_0},\qquad t_1=\frac{1}{\omega_0}\arcsin\frac1\alpha .$$

Terms of order `1/α⁴` are left out; their effect adds up with time, so the formula is best for the
first periods.

**Dispersion.** One container has a frequency but no wavenumber. In a chain in which every internal
mass bounces with relative speed `u`, each cell feels the slow force `β k (2X_i − X_{i+1} − X_{i−1})`,
so the derivation of section 7 holds with `ω0` replaced by `Ω(κ)`:

$$\omega(\kappa)=\frac{\Omega(\kappa)}{\sqrt{1+\varepsilon}}
\sqrt{1+\frac{\varepsilon}{3(1+\varepsilon)}\left(\frac{\Omega(\kappa)D}{u}\right)^2},\qquad
\Omega(\kappa)=2\omega_0\sin\frac{\kappa}{2}.$$

Short waves are changed most, and the effect fades as `1/u²`. The formula is for small waves in a
chain that already bounces everywhere. In the chain struck at one end, `u` differs from container to
container, so it does not apply directly.

## 9. Two containers

Containers 1 and 2 joined by a spring `k`, free ends, container 1 struck with `v0`.
`two_containers.py` tests the results marked **[tested]**. The chain has a drift and one vibration,
`κ = π/2`, with `ω = √2 ω0` without internal masses.

**First impact: exact [tested].** Before any impact

$$x_{1,2}=\frac{v_0}{2}\left[t\pm\frac{\sin\sqrt2\,\omega_0t}{\sqrt2\,\omega_0}\right],$$

and the first impact is the smaller root of `x_1 = D` and `x_2 = D`. Because of the drift there is
always one, even for small `v0`. The two containers are at the same place whenever
`√2 ω0 t = nπ`, so the container that hits first changes at

$$\alpha_n=\frac{2\sqrt2}{\pi n}=0.900,\ 0.450,\ 0.300,\ldots$$

Container 1 is first for `α > 0.900`, container 2 between 0.450 and 0.900, and so on.

**Container 2 for strong impacts: approximate [tested].** Container 1 moves at the mean speed
`v0/(1+ε)` and pulls container 2 with a force that grows like `t`:

$$t_2\simeq\frac{1}{\omega_0}\left[\frac{6(1+\varepsilon)}{\alpha}\right]^{1/3},\qquad
u_2\simeq\frac{v_0\,(\omega_0t_2)^2}{2(1+\varepsilon)}\propto\alpha^{1/3}.$$

Mass 1 bounces with speed `v0`, but mass 2 is hit with a speed that grows only as `α^{1/3}`.

**Regular or irregular.** The averaging of sections 3 and 7 needs a mass that crosses its container
much faster than the container vibrates. A struck container gives that. A container that is only
pulled does not: its mass is hit softly while the container swings with a speed of order `v0`.
Simulations agree: with only mass 1 between walls the motion is regular for `α > 1.2`, with only
mass 2 it is irregular, and with both it is irregular in every run. One container on a spring that
is pulled and released is irregular too, so neighbours matter because they pull instead of kick.

**Energy.** Two limits describe the time average of the bouncing energy.

- *Equal sharing* (weak and medium impacts). Suppose the irregular motion visits all states with
  the given energy and momentum. The energy without the drift is `E0[1 − 1/(N(1+ε))]`. It is
  quadratic in `2(N−1)` vibration variables and `N` relative velocities, which all get the same mean:

$$\frac{E_{bounce}}{E_0}=\frac{1-\frac{1}{N(1+\varepsilon)}}{3N-2}\quad\text{per container}
\qquad(N=2,\ \varepsilon=0.3:\ 0.154).$$

- *Trapping* (strong impacts). Mass 1 bounces too fast to exchange energy and keeps `ε/(1+ε)`;
  mass 2 gets very little.

The first is a statistical assumption, not a proof. The change from one to the other lies near
`α` = 3 to 4 for the runs here (1000/ω0 long). It depends on the length of the run, because the
trapping is long-lived but not permanent (section 10).

## 10. Longer chains: 3 to 100 containers

`long_chains.py`, container 1 struck, `ε = 0.3`. All statements here come from simulations.

**Regular or irregular.** The picture of section 9 holds for every length tested.

| Masses that hit walls | Growth of a small disturbance per natural period |
|---|---|
| Only mass 1, `α ≥ 2`, `N` = 3 to 100 | 0.12 to 0.16 in runs of 300/ω0, about 0.05 in runs of 900/ω0 |
| Only one pulled mass (any of them, `N` = 20) | 0.8 to 2.8 |
| All | 1.7 to 3.9 |

The first line falls as one over the run length, so the disturbance grows like a power of time and
not exponentially: the motion is regular. One pulled mass anywhere is enough to make it irregular.

**Mass 1 is trapped, but not for ever.** After the first impact it holds `ε/(1+ε)` of the input
energy. When the other masses bounce too, their irregular motion slowly shakes it. The time until it
has lost half of its energy varies a lot between nearly equal runs. It is tens to hundreds of
`1/ω0` for `α` = 1.5 to 2, and beyond the end of most runs for `α ≥ 5`. For the same `α` it tends to
be longer in a longer chain, where the energy per container is smaller.

**Energy of the other masses.** While mass 1 is trapped, equal sharing must be applied to what it
leaves. With `s_1` the measured share of mass 1,

$$\frac{E_{bounce,i}}{E_0}\simeq\frac{1-\frac{1}{N(1+\varepsilon)}-s_1}{3(N-1)},\qquad i=2,\ldots,N.$$

This agrees within 20 % for `α/√N ≤ 1`. At `α/√N = 1.5` the masses bounce fast, exchange
energy slowly and fall below it (0.50 to 0.96 of the formula). With all masses
sharing (section 9) the formula can be up to 90 % off for `N` = 10 and 20, struck with `α = √N`,
when mass 1 is still trapped.

## 11. Dispersion curve of the struck chain with impacts

`impact_dispersion.py`. In the struck chain the masses bounce irregularly (sections 9 and 10), so the
formula of section 8, for masses that all have the same speed, does not apply. Treat them instead as a
gas in a box: relative speeds with a Gaussian spread of rms value `s D ω0`, `s` the only parameter.

**Equations.** With `X = (x+εy)/(1+ε)`, `z = x−y`, `β = ε/(1+ε)` and `Ω(κ) = 2ω0 sin(κ/2)`,

$$(1+\varepsilon)\,\ddot X=-\Omega^2x,\qquad \ddot z=-\Omega^2x+\text{(impacts)},\qquad x=X+\beta z .$$

**Response of the bouncing masses.** Between walls at `±D` a free mass moves as a triangle wave, a sum
of odd harmonics `q` with amplitude `8D/(π²q²)` and frequency `qπu/(2D)`. Averaging over the Gaussian
speeds and using the fluctuation-response theorem, a small acceleration `g e^{−iωt}` moves the mean
position by `⟨z⟩ = G(ω) g`, in units `D = ω0 = 1`:

$$G(\omega)=\frac1{s^2}\sum_{q\ \mathrm{odd}}\frac{32}{\pi^4q^4}\left[1+i\sqrt\pi\,\zeta_q\,w(\zeta_q)\right],
\qquad \zeta_q=\frac{\sqrt2\,\omega}{q\pi s},$$

with `w` the Faddeeva function (`scipy.special.wofz`).

**Dispersion relation.** Inserting `z = −G Ω² x`:

$$(1+\varepsilon)\,\omega^2\left[1+\beta\,\Omega(\kappa)^2G(\omega)\right]=\Omega(\kappa)^2 .$$

`G` is complex, so the curve has a width. The script compares the spectrum that follows from it.

| Limit | `G` | Result |
|---|---|---|
| Slow masses, `s → 0` | `−1/ω²` | `ω = Ω(κ)`: the chain without internal masses |
| Fast masses, `s → ∞` | `1/(3s²)` | `ω ≃ Ω/√(1+ε) · [1 − εΩ²D²/(6(1+ε)σ²)]`, `σ = sDω0`: locked mass, slightly **lower** |

The second row explains why the simulated shift is −13 to −15 % and not the −12.3 % of the locked mass.
In section 8, where all masses have the same speed, the correction has the opposite sign.

**What the curve looks like.** In the container spectrum of the irregular struck chain with `ε ≤ 0.3` there is one
main curve (section 15 counts the branches, also for the internal mass and heavier masses) that changes from the locked line (long waves) to the
line without masses (short waves). A wave sees the mass as locked if the mass crosses its container
quickly compared with the period. The change is near

$$\Omega(\kappa)\simeq c\,s\,\omega_0,\qquad c=2.6,\ 2.5,\ 2.1\ \text{for}\ \varepsilon=0.1,\ 0.3,\ 1,$$

and the peak is broad there. For `s > 2/c` (0.8 for `ε = 0.3`) the change lies above the band and all
waves see locked masses. `c` is read off the computed spectra, not derived in closed form.

**Value of `s`.** Equal sharing (section 10) gives, for a long chain with little energy left in mass 1,
`s ≃ (α/√N) √((1+ε)/(3ε))`, or `1.2 α/√N` for `ε = 0.3`. It fits if mass 1 is not trapped, for `ε = 0.3` up to about `α = 2`
(`Paper/struck_chain.py`). At large `α/√N` the masses
have not reached equal sharing in these runs and `s` is smaller (1.33 instead of 1.58, 1.80 instead of 2.63).

**Accuracy** (`κ > 0.1π`, `s` measured in the simulation, nothing fitted): median error of the peak
frequency 0.3 to 2.2 % for `ε` = 0.1 and 0.3, and 2 to 6 % for `ε = 1`. It is largest near the change,
where the peak is broad. The response is that of independent masses with small waves; the push of the
irregular chain motion on each mass during a crossing is left out.

## 12. The nonlinearity written as a law

**Where it comes from.** Between impacts everything is linear, and an impact with `r = 1` only reverses
the relative speed. The one nonlinear element is *when* the wall is reached, and that depends on the
speed. A mass bouncing alone has

$$\omega_b=\frac{\pi u}{2D}=\frac{\pi}{2D}\sqrt{\frac{2E_b}{m_r}}\ \propto E_b^{1/2}.$$

A spring `F ∝ |z|^n` gives `ω ∝ E^{(n−1)/(2(n+1))}`: exponent 0 for a linear spring, 1/4 for a cubic
one, and 1/2 for `n → ∞`. The impact is the hardest member of this family. It has no linear part,
so expansions for small nonlinearity do not apply.

**Two exact laws for two kinds of motion.**

| Motion | Law | Status |
|---|---|---|
| Periodic wave, one impact per wall and period | `D/J` as a function of `ω, κ` (section 2) | Exact; many branches, not all of them stable |
| Irregular motion of the struck chain | Effective mass below | Approximate (section 11) |

**Effective mass.** With `h = ω²G`, the relation of section 11 reads

$$m\,\Omega(\kappa)^2=\omega^2M(\nu),\qquad \frac{M}{m}=\frac{1+\varepsilon}{1-\varepsilon\,h(\nu)},
\qquad \nu=\frac{\omega D}{\sigma},$$

$$h(\nu)=\nu^2\sum_{q\ \mathrm{odd}}\frac{32}{\pi^4q^4}\left[1+i\sqrt\pi\,\zeta_q\,w(\zeta_q)\right],
\qquad\zeta_q=\frac{\sqrt2\,\nu}{q\pi}.$$

The springs stay linear; the impacts act as a mass that depends on frequency and, through the rms
relative speed `σ`, on energy. Only the ratio `ν` matters.

| `ν` | Mass felt by the wave |
|---|---|
| `≪ 1` | `(1+ε)m [1 + εν²/3]`: all of `μ`, and slightly more |
| about 2 (1.6 to 2.5 for `ε` = 1 to 0.1) | half of `μ`; the masses take most energy from the wave (`Im M`) |
| 3 to 5 | slightly less than `m`: `μ` moves against the container |
| `≫ 1` | `m`: `μ` is not felt |

`Im M > 0` without any loss at impact: the wave energy goes into irregular bouncing (compare Landau
damping in a plasma).

**Checks** (`nonlinear_law.py`). The relative speeds follow the assumed Gaussian: kurtosis 2.99 and 3.00
(Gaussian 3) at `s` = 0.18 and 0.52. At `s` = 0.99 and 1.43 it is 2.84 and 2.52, with too few fast masses,
so the assumption is only rough for the strongest impacts. Peak frequencies for all strengths and
`ε` = 0.1, 0.3, 1 follow the law; the median error of the felt mass is 0.07 to 0.09 `μ`. The relation of
section 2 gives `D/J = 5.0000` for the acoustic and optical frequencies in the Word note, whose value is 5.

## 13. Relation to the literature

Search of open web sources, not a full review. Papers marked * were known only from abstracts or
search summaries.

| Topic | Source | Relation |
|---|---|---|
| Exact periodic wave in this chain | Word note and `metaimpactor_02.pdf` in `References/` | Same as section 2; earlier than this repository's version |
| Exact breathers with rigid impacts | Gendelman and Manevitch 2008*; Grinberg and Gendelman, arXiv 1705.06248 | Same idea: periodic impacts as a series of pulses. On-site walls, not internal masses |
| One container with a bouncing mass | Youssef and Leine, J. Sound Vib. 501, 116043 (2021)*; Theurich, Vakakis and Krack, arXiv 2110.05833 (2021) | Slow invariant manifold, two impacts per period, with loss |
| Impacting mass-in-mass chains | Banerjee, Calius and Das 2018* | Wider attenuation bands, effective mass of impacting units. Internal spring, forced |
| Chain of containers with light particles | Pilipchuk, arXiv 2008.06114 | Closest physics: waves lose energy to irregular particles, with a "temperature". Soft 3D wells, simulation |
| Felt mass above `m+μ` and below `m` | Sánchez and Pugnaloni, arXiv 1105.0304 | Seen for a granular damper; the law above shows the same two effects |
| Frequency-dependent effective mass | Valenza et al., arXiv 0905.1251 | Same quantity `M(ω)`, for a filled cavity |
| Dispersion set by the energy | Gershgorin, Lvov and Cai, arXiv nlin/0703051* | Same approach for a smooth nonlinear chain |

No source was found with the closed form of `M(ν)` for a chain with free internal masses. That is not
proof that it is new: the ingredients (linear response, kinetic theory of a gas in a box) are standard,
and subscription journals were not read in full.

## 14. The practical system: energy loss, damping, continuous forcing

`realistic.py`. Restitution `r = 0.7` (a usual value for steel on steel), 1 % damping in every mode,
`ε = 0.3`, force on container 1, last container held to a wall. All statements are simulation results.

**Does the motion repeat under a harmonic force?** "Repeats" means the same state within 2 % after 1 to
8 forcing periods, once the start has died out. Runs with impacts only.

| Containers | Runs that repeat | with exactly two impacts per period |
|---|---|---|
| 1, no loss (`r = 1`) | 0 of 181 | 0 |
| 1 | 77 of 181 | 12 |
| 2 | 4 of 25 | 0 |
| 5 | 3 of 25 | 0 |
| 20 | 1 of 24 | 0 |
| 20, clearances differ by ±5 % | 0 of 25 | 0 |

In the runs that do not repeat, the time between impacts of container 1 has a standard deviation of about
40 % of its mean, and only 11 to 22 % of the forcing periods contain two impacts. The assumption of two
impacts per period (section 2 and the notes in `References/`) therefore describes special waves, not the usual
motion of a chain. For a single damper it does occur, in part of the range, in agreement with experiments in
the literature. The percentages depend on the grid of forces and frequencies.

**Random force: does the law of section 12 survive?** The mass felt by a container is measured as the ratio
`y/x` at the forced frequencies, which equals `(M/m − 1)/ε`. With the measured `σ` of each container:

| rms force / (kD), N = 10 | Median error of the law (part of `μ`) | Same for a locked mass |
|---|---|---|
| 0.1 to 0.2 | 0.07 to 0.08 | 1.0 |
| 0.4 to 1.2 | 0.22 to 0.28 | 1.1 to 1.2 |
| 2 to 4 | 0.10 to 0.11 | 0.4 to 0.7 |
| 8 to 32 | 0.11 to 0.13 | 0.09 to 0.26 |

The law was derived without loss, and is a fair approximation with loss. For strong forces the masses stay
near the walls for part of the time, the speeds are no longer Gaussian (kurtosis 3.5 to 4.6), and the law
overestimates the loss part; at the strongest force the locked mass is as good.

**Energy lost in impacts.** With Gaussian speeds a mass meets a wall `σ/(√(2π) D)` times per unit time, so

$$P=(1-r^2)\,\frac{m_r\,\sigma^3}{\sqrt{2\pi}\,D}.$$

The simulated loss is 0.9 to 1.4 times this for forces up to `1.2 kD` in the chain, and up to about 2 to 3
times for strong forces, so the formula is only good for weak and moderate forcing.

**Vibration reduction.** Compared with the same chain without internal masses:

| | Best case tested | Strong force (32 kD) |
|---|---|---|
| One container | −63 %, when the rms vibration without damper is 0.8 `D` | −12 % |
| Ten containers (mean) | −54 %, at 0.5 `D` (weakest force tested) | −2 % |

The device works best when the clearance is about 1 to 2 times the rms vibration without it. One container
gets no impacts if the clearance is about 5 times the rms vibration. For strong forces it only adds mass.
Statistical uncertainty of these ratios is roughly 10 % for one container (a locked mass gives 0.91, theory 1).

## 15. How many branches, without assuming periodic impacts

`branches.py`. No loss, no forcing. A *branch* is defined here as a peak, at fixed wavenumber, of the spectrum
averaged over many random starts with the same mean energy. This needs no periodic motion.

**An exact relation.** The contact force acts on container and mass with opposite signs, so it drops out of the
sum of their equations: `x'' + ε y'' = −Ω²x` for each wavenumber. Hence, for **any** contact force and any
irregular motion, at each frequency

$$\frac{y}{x}=\frac{\Omega^2-\omega^2}{\varepsilon\,\omega^2},\qquad
\frac{z}{x}=\frac{(1+\varepsilon)\,\omega^2-\Omega^2}{\varepsilon\,\omega^2}\qquad(z=x-y).$$

The relative motion vanishes on the locked line `ω = Ω/√(1+ε)`. This line always separates the motion into

| Range | Internal mass |
|---|---|
| Lower band, `ω < Ω/√(1+ε)` | in phase with the container and larger (acoustic type) |
| Upper band, `Ω/√(1+ε) < ω < Ω` | in phase, smaller |
| Upper band, `ω > Ω` | in opposite phase (optical type) |

**The impact as a spring that depends on energy.** When the parts share the energy equally, the mean of
`z` times the contact force is `m_r σ²` (virial theorem) and the mean of `z²` between walls is `D²/3`. The
linear spring with the same two values is

$$k_c=\frac{\langle zF\rangle}{\langle z^2\rangle}=\frac{3\,m_r\,\sigma^2}{D^2}.$$

The means are exact; replacing the impact by this spring is an approximation. It gives two branches,

$$\omega^4-\omega^2\left[\Omega^2+\frac{k_c}{m}\,\frac{1+\varepsilon}{\varepsilon}\right]+\frac{\Omega^2k_c}{\varepsilon m}=0,$$

with these limits:

| | Long waves, `κ → 0` | Short waves, if `s` is small |
|---|---|---|
| Lower branch | `Ω/√(1+ε)` (locked) | flat, `√(3/(1+ε)) s ω0` |
| Upper branch | `√3 s ω0 = √3 σ/D` | `Ω` (no internal mass) |

So the chain with impacts is like the chain with an internal spring, but the spring stiffness is
proportional to the energy. The lower branch rises with energy to the locked line, the upper one moves up
without limit.

**How many branches are seen** (`N = 50`, peaks within 15 dB of the highest and separated by a 2 dB dip).

| | `ε = 0.1` | `ε = 0.3` | `ε = 1` | `ε = 3` |
|---|---|---|---|---|
| Container | one, all speeds | one, all speeds (single exceptions) | one for nearly all waves up to `s ≈ 0.4`, two for most waves from `s ≈ 0.9` | two for most waves from `s ≈ 0.5` |
| Internal mass | two for most waves; extra small peaks for `s ≥ 0.7` | two for most waves | two for most waves | two for most waves |

The second branch is also present for a light mass, but weak in the container motion. The counts depend on
the 15 dB and 2 dB limits.

**Difference from a real spring: the branches are wide.** Each impact speed has its own bouncing frequency,
and the speeds are spread. A periodic wave has many sharp lines (section 2); the irregular motion smears
them into two bands. At high speed the upper "branch" is a wide cloud rather than a curve.
For the internal mass the equivalent spring predicts the peaks for `ε ≥ 0.3` to 0 to 19 % (lower) and 0 to 13 %
(upper). For `ε = 0.1` it is off by up to 26 % on the lower and 31 % on the upper branch, and at `s = 0.7` the peaks are too ragged to
compare. The formula of section 11 also gives the width, and is better for the main branch.

**One container and more.** One container (held by a spring `ω0`) has the same two bands. A single start
shows its own lines, and only the average over starts gives the bands, so one container is *less* clear than a
chain. At `s = 0.52`, `ε = 0.3` the main peaks for `N` = 1, 2, 3, 5, 10 and 50 lie on one curve
`ω(Ω)`: `N` only sets which points of the curve exist.

**Can a polynomial spring replace the impact?** Force `∝ z^n` between container and mass, with the same
energy and the same rms `z`; `ε = 0.3`. Difference = share of the spectrum that lies at the wrong frequency.

| Force | Container, `s` = 0.2 / 0.52 / 1.2 | Internal mass | Frequency of the bouncing mass |
|---|---|---|---|
| `z` (linear) | 26 / 53 / 51 % | 50 / 74 / 87 % | `E^0` |
| `z³` | 23 / 38 / 28 % | 35 / 48 / 42 % | `E^0.25` |
| `z⁵` | 19 / 28 / 20 % | 27 / 34 / 28 % | `E^0.33` |
| `z⁹` | 13 / 16 / 11 % | 18 / 20 / 10 % | `E^0.40` |
| `z¹⁹` | 7 / 9 / 7 % | 9 / 11 / 6 % | `E^0.45` |
| Impact against itself (noise) | 3 / 4 / 4 % | 4 / 4 / 5 % | `E^0.50` |

A cubic (Duffing) spring is a poor model: too narrow, and its frequency grows too slowly with energy.
The error falls roughly as `1/n`. A single high odd power, about `z¹⁹`, is close to the impact.
The coefficient was matched at each energy; with one fixed coefficient the exponent in the last column gives the
additional error when the energy changes.

**Limits.** Equal sharing of energy is assumed for the starts. After a strike this holds approximately for
`α/√N ≤ 1` (sections 10 and 11), where `s ≃ 1.2 α/√N` for `ε = 0.3`. Section 18 tests it. Each step with an
impact is split at the impact time; the energy error is of the order of 0.01 %.

## 16. Width of the main branch

`branch_width.py`. The width `Γ` is the full width at half maximum of the averaged container spectrum at one
wavenumber. A wave of width `Γ` loses its amplitude as `e^{−Γt/2}`: with no loss in the system, its energy goes into
irregular bouncing.

**Formula.** From `mΩ² = ω²M(ν)` (section 12) with a small imaginary part,

$$\Gamma\simeq\omega\,\frac{\operatorname{Im}M(\nu)}{\operatorname{Re}M(\nu)},\qquad\nu=\frac{\omega D}{\sigma}.$$

The limits follow from the sums in `G`:

| Limit | Width | Reason |
|---|---|---|
| Slow masses, `Ω ≫ sω0` | `√(8/π) · ε/(1+ε) · s ω0` | random kicks; four times `ε/(1+ε)` times the impact rate `σ/(√(2π)D)`. Same for all wavenumbers |
| Fast masses, `Ω ≪ sω0` | `0.263 · ε/(1+ε)² · (Ω/ω0)⁴/s³ · ω0` | only the few slow masses are in step with the wave |

In this theory `Γ/(sω0)` depends only on `Ω/(sω0)` and `ε`, so all speeds and wavenumbers fall on one curve.
The simulations do so too, apart from very narrow peaks, where the resolution (0.007 `ω0`) is reached.

**Check** (nothing fitted; ratio simulation / formula, median and 10 to 90 % range):

| | `ε = 0.1` | `ε = 0.3` | `ε = 1` |
|---|---|---|---|
| Full theoretical spectrum | 0.99 (0.76 to 1.21) | 0.97 (0.69 to 1.24) | 0.97 (0.65 to 1.60) |
| `ω Im M / Re M` | 1.11 (0.77 to 1.34) | 1.03 (0.68 to 1.37) | 0.98 (0.62 to 1.58) |
| Slow limit, `Ω/s > 6` | 1.04 | 1.00 | 1.06 |
| Fast limit, `Ω/s < 1.3` | 0.91 | 0.66 | 0.82 |

The first row passes through the same window as the simulation; the others use only widths above 0.03 `ω0`.
The dip of the formula near `Ω/s = 6` does not appear in the simulation: it assumes that a mass keeps its speed
from one impact to the next.

**Widest point.** At `Ω ≈ 2 to 2.7 sω0`, where the mass changes from locked to not felt, the width is 0.18, 0.5
and 1.1 of `Ω` for `ε` = 0.1, 0.3 and 1 (formula: 0.11, 0.31, 1.0). For `ε = 0.3` the wave then lives for less than one
period, so there is no propagating wave and "branch" loses its meaning there. For `ε = 1` single widths near this
point are uncertain, because two peaks merge.

**Internal mass.** Its second band has width of about 1 to 2.6 times `sω0`, as large as its frequency.

## 17. The spring `z¹⁹` in place of the impact

`power_spring.py`, `ε = 0.3`. With `z` = container minus internal mass,

$$F=K\,kD\left(\frac zD\right)^{19},\qquad K=0.82 .$$

`K` is chosen once (rms `z` equal to that of a mass between walls at `s = 0.52`) and then **kept for all energies**. For
other masses, the same rule gives `K = 3.5 m_r/m`.

| Fixed spring: container / internal-mass spectrum at the wrong frequency, % | `s` = 0.05 | 0.15 | 0.52 | 0.9 | 1.5 | 2.5 |
|---|---|---|---|---|---|---|
| `z³` | 10 / 41 | 20 / 41 | 37 / 46 | 50 / 65 | 53 / 73 | 52 / 70 |
| `z⁹` | 7 / 13 | 11 / 16 | 16 / 18 | 20 / 27 | 21 / 25 | 18 / 11 |
| `z¹⁹` | 5 / 8 | 6 / 9 | 8 / 8 | 10 / 13 | 12 / 11 | 7 / 7 |
| `z³⁹` | 3 / 5 | 3 / 4 | 4 / 4 | 6 / 8 | 6 / 4 | 5 / 4 |
| Impact against itself (noise) | 1 / 3 | 2 / 3 | 3 / 4 | 5 / 7 | 4 / 6 | 4 / 5 |

With `z¹⁹` the main branch lies within 1.7 % (median) of that of the impact at every speed. `s` from 0.05 to 2.5 is a
factor 2500 in energy.

**What it does not reproduce: single impact times.** After a strike of one container the mass turns later than at
a wall, because it goes beyond `D` (to 1.15 and 1.26 `D` for `α` = 1.5 and 5): the mean time between turns is 21 and
31 % longer. The spring is a model for the dispersion curve, not for impact times.

**Analytical solution.**

| Question | Answer |
|---|---|
| One mass on this spring, nothing else | Exact. Period `T = 4(Z/u)·√π Γ(1.05)/Γ(0.55) = 1.068 · 4Z/u`, with amplitude `Z` and speed `u` at `z = 0`; for walls `4D/u`. Frequency `∝ E^{0.45}` |
| Spring coupled to the container or chain | No closed form known to us; the motion is irregular as with the impact |
| Dispersion curve | Approximate closed form, below |

As in section 15, the linear spring with the same `⟨zF⟩` and `⟨z²⟩` (exact means) gives the two branches:

$$k_c=T\left(\frac{A}{T}\right)^{1/10}\frac{\Gamma(1/20)}{\Gamma(3/20)},\quad T=m_r\sigma^2,\ A=\frac{K\,kD^{2}}{20\,D^{20}};\qquad
\omega^4-\omega^2\left[\Omega^2+\frac{k_c}{m}\frac{1+\varepsilon}{\varepsilon}\right]+\frac{\Omega^2k_c}{\varepsilon m}=0 .$$

`k_c` grows as `E^{0.9}` (impact: `E`). The branches are as wide as with the impact, so the smooth spring does **not**
make them sharper: the width comes from the spread of speeds, not from the sudden contact. The widths of
section 16 were not derived for this spring.

## 18. The branches after a strike

`strike_branches.py`. Sections 15 and 16 start with the energy shared equally. Here all is at rest except container 1
(speed `α`), as in a test. The first `1000/ω0` are left out. The theory gets only the measured `s` of masses 2 to `N`.

| `ε = 0.3` | Strike `α` | `s` of mass 1 | `s` of the others | Equal sharing predicts | Main peak: median error | Width / theory |
|---|---|---|---|---|---|---|
| `N = 5` | 0.34 / 1.0 / 2.7 | 0.18 / 0.53 / 1.68 | 0.18 / 0.54 / 1.39 | 0.18 / 0.53 / 1.43 | 0.2 / 1.1 / 0.1 % | 1.10 / 0.94 / 0.91 |
| `N = 16` | 0.6 / 1.8 / 4.8 | 0.18 / 0.54 / 4.64 | 0.18 / 0.54 / 1.22 | 0.18 / 0.54 / 1.44 | 0.5 / 0.4 / 0.3 % | 1.06 / 0.70 / 0.84 |
| `N = 50` | 1.1 / 3.2 / 8.5 | 0.18 / 2.44 / 8.47 | 0.18 / 0.49 / 1.20 | 0.18 / 0.54 / 1.44 | 0.3 / 1.7 / 0.3 % | 0.99 / 0.74 / 0.78 |

- **The branches are those of section 15.** For `ε = 0.3` one is visible in the container motion; for `ε = 1` a second one
  appears for strong strikes. The peak error is 0.5 to 5 % for `ε = 1` and `N` = 5, 16.
- **`α/√N` selects the branch picture**, through `s ≃ 1.2 α/√N` for `ε = 0.3`. It is the strike speed per container that counts.
- **Strong strikes trap energy in mass 1** (section 10). It then bounces with its own frequency `≈ πs₁ω0/2`, seen as an extra,
  nearly flat line (at 3.8 `ω0` for `N = 50`, `α = 3.2`). It belongs to one container and is not a branch of the chain.
- **Widths are 6 to 30 % below the theory** for medium and strong strikes at `ε = 0.3`; at `ε = 1` up to 43 % below.
- **Two containers** follow the theory at low and high speed, but not at medium speed (peak off by 8 to 10 %, width 0.3 to 0.4
  of the theory).

## 19. Which quantity to plot, and whether a nonlinear spring adds branches

`quantity_and_spring.py`.

**Displacement, velocity or acceleration.** At one frequency they differ by the factors `1 : ω : ω²` (in power
`1 : ω² : ω⁴`). A sharp branch stays where it is; only the brightness of the branches changes. For wide branches
the brightest point moves too: displacement favours low, acceleration high frequencies.
All maps in sections 11 and 15 to 18 use **velocity**, whose spectrum shows how the kinetic energy is distributed.

Main peak of the *container* from displacement or acceleration against velocity (median over wavenumbers):

| | `s` = 0.15 | 0.52 | 1.5 |
|---|---|---|---|
| `ε = 0.3` | 0 / 0 % | 0.8 / 0.9 % | 0 / 0 % |
| `ε = 1` | 0 / 0 % | 96 / 3 % | 8 / 2 % |

The large values are not shifts of a branch: another part of the spectrum becomes the highest one (slow wandering in the
displacement). Single wavenumbers, mostly long waves, show this for all cases, and in the acceleration the high-frequency cloud can win.

**Container or internal mass.** Both obey the same system, so they have the same branches with different strength. The
container shows the wave that travels through the springs. The relative motion shows both branches most clearly. The internal
mass alone is exactly zero at `ω = Ω`, and the relative motion at `ω = Ω/√(1+ε)` (section 15); these gaps
are not band gaps of the chain.

**Nonlinear spring.** Same energy, `ε = 0.3`, relative motion, 50 dB range:

| Contact | What is seen |
|---|---|
| Linear spring | two sharp branches, on the formula |
| Cubic spring | the same two, wider; a weak band above the lower branch at `s = 0.15`, near three times its frequency |
| `z¹⁹` | the same two, wide, with a smooth background |
| Impact | nearly the same as `z¹⁹` |

No further branch that depends on the wavenumber appears down to 40 dB. The flat lines at `s = 1.5` (near 3 to 5 `ω0` cubic, 7 to 9 `ω0`
impact, different in every set of runs) are single fast masses, as in section 18. The reason: a linear system of two masses per cell has two branches, and
nonlinearity adds multiples and combinations of their frequencies. With irregular motion these are spread
over all frequencies and form the background. In a *periodic* wave they stay sharp, which is where the further
branches of section 2 come from.

## 20. Measures of the impact effect other than the dispersion curve

`impact_effect.py`. Strike on container 1, free ends, `ε = 0.3`, no damping in the springs. Energies leave out the
steady drift of the whole chain.

**Transfer without loss (`r = 1`).** The impacts dissipate nothing; they move energy from containers to internal masses.
Equal sharing gives the masses `N/(3N−2) → 1/3` of the energy, whatever `ε` is. Simulated for `N = 50`: 32, 42 and 40 % for
`α/√N` = 0.15, 0.45, 1.2; more than a third where mass 1 keeps an extra part (section 10).

**Loss (`r < 1`).** Energy per container `(3/2) m_r σ²` and loss `(1−r²) m_r σ³/(√(2π) D)` (section 14) give

$$E(t)=\frac{E_0}{(1+t/\tau)^2},\qquad \tau=\frac{3\sqrt{2\pi}\,D}{(1-r^2)\,\sigma_0},\qquad t_{1/2}=0.41\,\tau .$$

This is a power law, as for a cooling granular gas (Haff's law), and not the exponential of a linear damper. Stronger motion loses energy faster.
Simulated half times (`r = 0.7`, `N = 50`), in `1/ω0`:

| `α/√N` | 0.1 | 0.15 | 0.2 | 0.3 | 0.45 | 0.6 | 0.9 | 1.2 | 1.8 |
|---|---|---|---|---|---|---|---|---|---|
| Simulation | 72 | 62 | 25 | 11 | 10 | 11 | 13 | 14 | 18 |
| Formula | 51 | 34 | 26 | 17 | 11 | 8.5 | 5.7 | 4.2 | 2.8 |

The formula needs equal sharing. For weak strikes the masses must first reach a wall; for strong strikes
mass 1 keeps the energy. The loss is therefore fastest for `α/√N ≈ 0.3 to 0.9`: half of the energy in `10/ω0`, like a
linear damping ratio of about 3.5 % at `ω0`.

**Nonlinearity.** In a linear chain the response divided by the strike does not depend on `α`, and every wavelength keeps its energy.

| Measure | Result |
|---|---|
| Difference of the scaled response from the linear chain, first `60/ω0`, `N = 50` | 0 up to `α = 0.4`, 26 % at 0.7, 55 % at 1, 105 to 120 % from 1.5 on (141 % = unrelated signals) |
| Highest speed far from the strike | about 30 % of the strike speed without masses, 13 to 20 % with impacts |
| Energy left in the starting wave, `κ ≈ π/8`, at `t` = 200 to 400 | 100 % without masses; 60, 12 and 53 % at low, medium and high speed |
| Same for a wave three times longer, `κ = π/25` | 26, 66 and 76 % |

A wave loses its energy to other wavelengths fastest at one speed, and that speed is lower for longer waves, as
the widest point `Ω ≈ 2 to 2.7 sω0` of section 16 suggests.

**Number of containers.** With the same energy per container, main peaks for `N` = 5, 16 and 50 differ from `N = 100` by 0.4 to 1 %
(median); single points near the crossover by up to 16 %. `N = 2` has one wavelength only (4 % off). `N` containers have `N − 1` wavelengths, so
the curve is easy to read from about `N = 16`.

## 21. What "the stiffness depends on energy" means

`spring_and_energy.py`, `N = 50`, `ε = 0.3`. The spring `k_c` is not in the simulated system. It is one number that
describes the impacts of a run through their mean energy, `k_c = 3m_rσ²/D²`.

**Within one run.** Mean `k_c/k` after a strike:

| `α/√N` | `r = 1`, `ω0t` = 100 to 200 / 900 to 1000 | `r = 0.7`, same times |
|---|---|---|
| 0.15 | 0.022 / 0.022 | 0.0031 / 0.0002 |
| 0.45 | 0.149 / 0.148 | 0.0068 / 0.0004 |
| 1.2 | 0.89 / 0.93 | 0.024 / 0.002 |

Without loss, `k_c` stays constant once the energy is shared (after about `100/ω0`), and one pair of orange lines describes
the run. With loss it falls with the energy, and the branches move during the run toward the chain without masses.

**Between runs.** Four contacts, each with its own fixed coefficient, matched at `s = 0.52`:

| Contact | `k_c ∝` | `k_c/k` at `s` = 0.15 / 0.52 / 1.5 |
|---|---|---|
| Linear spring | `E⁰` | 0.19 / 0.19 / 0.19 |
| Cubic spring | `E^0.5` | 0.054 / 0.19 / 0.54 |
| `z¹⁹` | `E^0.9` | 0.020 / 0.19 / 1.26 |
| Impact | `E¹` | 0.016 / 0.19 / 1.56 |

In general `F ∝ z^n` gives `k_c ∝ E^{(n−1)/(n+1)}`. All four have two branches. With a linear spring they are sharp and do
not depend on energy. With a nonlinear spring they move with energy and have a width; both effects grow with the power.

## 22. The curve picked from the simulation alone

`picked_curve.py`, `N = 50`. Up to here the orange lines were drawn on the maps. Here the curve is first read from the
simulation without any formula, mass ratio or speed, and compared afterwards. For every wavenumber:

- container motion: the highest peak;
- relative motion of the internal mass: the deepest dip, then the highest point below it (lower branch) and above it
  (upper branch). For the longest waves no clear dip is found and no point is given.

| `ε`, `s` | `k_c/k` formula | `k_c/k` fitted to the picked points | Formula against points, median: lower / upper branch | Container peak to the nearest line |
|---|---|---|---|---|
| 0.3, 0.15 | 0.0156 | 0.0191 | 9.6 / 0.4 % | 0.4 % |
| 0.3, 0.52 | 0.187 | 0.304 | 15.8 / 3.7 % | 1.2 % |
| 0.3, 1.5 | 1.56 | 1.51 | 0.7 / 2.0 % | 2.7 % |
| 1, 0.15 | 0.034 | 0.036 | 3.2 / 0.3 % | 0.8 % |
| 1, 0.52 | 0.41 | 0.47 | 3.5 / 3.3 % | 1.5 % |
| 1, 1.5 | 3.4 | 3.9 | 0.8 / 6.5 % | 3.5 % |

- The relative motion gives two curves at every speed.
- The highest peak of the container is one curve. It follows the lower branch for long waves and the upper one for short
  waves. At medium speed it jumps between them, near `κ = 0.43π` for `ε = 0.3` and `0.33π` for `ε = 1`.
- The formula is weakest at medium speed and `ε = 0.3`: the picked lower branch lies about 16 % above it, and up to 20 % or more
  for the upper branch at long waves. No single linear spring fits all points there.
- A picked point marks the top of a band. At high speed the upper band is so wide that its top is uncertain by about
  `0.2 ω0`.

## 23. Picked curves for linear and nonlinear springs

`picked_springs.py`: the picking of section 22 for four contacts, `N = 50`, `ε = 0.3`. Each has one fixed coefficient,
matched to the impact at `s = 0.52`.

Median difference of the picked curves from those of the **real impact**, container / lower branch / upper branch, %:

| Contact | `s = 0.15` | `s = 0.52` (matched) | `s = 1.5` |
|---|---|---|---|
| Linear spring | 5 / 191 / 5 | 1 / 13 / 5 | 22 / 45 / 38 |
| Cubic spring | 2 / 75 / 1 | 1 / 13 / 4 | 11 / 16 / 27 |
| `z¹⁹` | 1 / 19 / 1 | 2 / 4 / 1 | 1 / 2 / 6 |

(191 % at `s = 0.15` is 0.77 instead of about 0.25 `ω0`: a small frequency, so small absolute differences give large percentages.)

Median difference between each contact and the **formula** with its own `k_c`, lower / upper branch, %, and `k_c/k` from the formula → fitted to the points:

| Contact | `s = 0.15` | `s = 0.52` | `s = 1.5` |
|---|---|---|---|
| Linear spring | 0.7 / 0.2, 0.187 → 0.188 | 0.7 / 0.2, 0.187 → 0.188 | 0.7 / 0.2, 0.187 → 0.188 |
| Cubic spring | 5 / 0.6, 0.054 → 0.061 | 4 / 1.5, 0.187 → 0.211 | 0.9 / 3, 0.54 → 0.57 |
| `z¹⁹` | 10 / 0.8, 0.020 → 0.027 | 11 / 4, 0.187 → 0.28 | 0.7 / 2, 1.26 → 1.33 |
| Impact | 10 / 0.4, 0.016 → 0.019 | 14 / 5, 0.187 → 0.33 | 0.8 / 1.6, 1.56 → 1.54 |

- The linear spring checks the method: the picked points give its true stiffness within 1 %.
- All four contacts have two branches. The nonlinear ones move with energy; the linear ones do not.
- The formula is exact for the linear spring and loses accuracy as the power grows, mostly at medium speed.
- The highest container peak switches from the lower to the upper branch. At `s = 1.5` this happens for the linear
  (`κ ≈ 0.24π`) and cubic (`0.56π`) springs, but not for `z¹⁹` and the impact, which stay near the locked-mass line.

Random starts change the fitted `k_c` of the impact at `s = 0.52` between 0.30 (section 22) and 0.33. For the longest waves at
`s = 1.5` the dip is hardly visible, and one point each for `z¹⁹` and the impact is picked wrongly (a "lower" point near 2.5 `ω0`).

## 24. Laws of the impact

`impact_laws.py` tests the laws derived in part 2 of `THEORY.md` (sections 15 to 20): the bouncing mass as a one-particle gas, the negative stiffness of a
single speed, the waves sent out by impacts, trapped masses with a least energy, and the limits of the exchange law.

## 25. Strong loss at the impacts

`strong_loss.py`, `r = 0.98` to `0.5`; derivation and tables in `THEORY.md`, section 21. Equal sharing breaks down: long waves keep their energy while short
waves and internal masses cool. A balance for each wave follows the simulation without fitted constants. One long wave alone loses amplitude along a straight
line. Both dispersion branches survive.

## 26. Proof of the law and parametric study

`law_study.py`; proof in `THEORY.md`, section 22, tables in section 23. The branch equation is the exact dispersion relation of the average stiffness. Only the
memory of the impacts is left out. The sharp line follows it within about 6 % for `ε` = 0.1 to 3 and `s` = 0.1 to 3; the broad band only within 3 to 39 %.

## 27. The law of the nonlinearity

`nonlinearity_law.py`; derivation in `THEORY.md`, part 4. The impact enters the equation of motion as a force proportional to the square of the relative speed.
On average it is a hardening spring whose coefficients are all proportional to the energy. Small differences between two motions grow exponentially.

## 28. Impact, nonlinearity and dispersion curve in one relation

`three_links.py`; derivation and tests in `THEORY.md`, part 5. The slope of the dispersion curve gives the nonlinearity of each wave: flat parts carry the full nonlinearity of the
impact, parts proportional to `sin(κ/2)` none.
