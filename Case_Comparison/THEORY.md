# Analytical dispersion relation of a chain with irregular impacts

Real impact without loss, no periodic motion assumed. Each step is marked **exact** or **approximate**.
Checks: `theory.py` (`N = 50`). Longer background: `ANALYSIS.md`.

| Symbol | Meaning |
|---|---|
| `m, k, ω0 = √(k/m)` | container, spring between containers |
| `μ, ε = μ/m, β = ε/(1+ε), m_r = βm` | internal mass, mass ratios, reduced mass |
| `x, y, z = x − y` | container, internal mass, relative displacement, walls at `z = ±D` |
| `Ω(κ) = 2ω0 sin(κ/2)` | chain without internal masses |
| `σ, s = σ/(Dω0)` | rms relative speed, and in dimensionless form |

The paper presents the kinetic formula (section 5), which contains no spring, as its main theory. The average spring of
section 2 is a shortcut to the explicit equation (5). Tests of both against 36 cases: `Paper/free_flights.py`.

"Equal sharing" means that every quadratic part of the energy has the mean `T/2`, with `T = m_rσ²`. After a strike
`α = v0/(Dω0)` on container 1, `s ≃ (α/√N)√((1+ε)/(3ε))`, within 3 % for `ε` = 0.3 and 1 and `α ≤ 2`. Stronger strikes can trap internal mass 1 (section 8).

## 1. An exact relation (any contact, any motion)

The contact force acts on `x` and `y` with opposite signs. Adding the equations of one wavenumber removes it:
`ẍ + εÿ = −Ω²x`. At each frequency

$$\frac zx=\frac{(1+\varepsilon)\omega^2-\Omega^2}{\varepsilon\,\omega^2}.\tag{1}$$

The relative motion is zero on the locked-mass line `ω = Ω/√(1+ε)`. This line separates two bands: below it
the lower branch (mass in phase with the container), above it the upper branch. **Exact.**

## 2. What the impact does on average

**Stiffness.** Between walls every `z` is equally likely, so `⟨z²⟩ = D²/3`. With `⟨ż²⟩ = σ²`,

$$\frac{\langle\dot z^2\rangle}{\langle z^2\rangle}=\frac{3\sigma^2}{D^2}\equiv\frac{k_c}{m_r},\qquad k_c=\frac{3m_r\sigma^2}{D^2}.\tag{2}$$

**Damping-like term.** An impact changes `ż` into `−ż`. A mass with speed `|ż|` meets a wall `|ż|/(2D)` times per unit time, so the
correlation of the relative speed starts to fall at the rate

$$\Gamma_c=\frac{\langle|\dot z|^3\rangle}{D\,\sigma^2}=\sqrt{\frac8\pi}\,\frac{\sigma}{D}.\tag{3}$$

No energy is lost: order is lost. The impacts turn a wave into irregular motion.

(2) and (3) are **exact** averages for equal sharing with Gaussian speeds. **Approximate** is the next step: that the contact
acts at all times as a spring `k_c` with a dashpot `m_rΓ_c`.

## 3. Dispersion relation

With `z̈ = −Ω²x − (k_c/m_r) z − Γ_c ż` and (1), in units `D = ω0 = 1`:

$$\boxed{(1+\varepsilon)\,\omega^2\left[1+\beta\,\Omega^2G(\omega)\right]=\Omega^2,\qquad
G(\omega)=\frac1{3s^2-\omega^2-i\sqrt{8/\pi}\;s\,\omega}}\tag{4}$$

**Branches** (dashpot left out). `ω⁴ − ω²(Ω² + 3s²) + 3s²Ω²/(1+ε) = 0`:

$$\omega_\pm^2=\frac{\Omega^2+3s^2}2\pm\sqrt{\frac{(\Omega^2+3s^2)^2}4-\frac{3s^2\Omega^2}{1+\varepsilon}}.\tag{5}$$

There are two, because there are two moving parts. What an energy change does to them:

| | Long waves, `Ω ≪ √3 s` | Exchange point, `Ω = √3 s` | Short waves, `Ω ≫ √3 s` |
|---|---|---|---|
| Lower | `Ω/√(1+ε)`: locked mass | `√3 s √(1 − √β)` | `√(3/(1+ε)) s`: flat |
| Upper | `√3 s`: bouncing mass | `√3 s √(1 + √β)` | `Ω`: mass not felt |

The exchange point is at `κ* = 2 arcsin(√3 s/2)`. For `s > 2/√3 = 1.15` it lies outside the band and all waves see a
nearly locked mass.

**Width.** For a narrow branch near the container motion, the full width at half height is

| | (4) | Kinetic formula (section 5) |
|---|---|---|
| Slow masses, `Ω ≫ s` | `√(8/π) β s` | the same |
| Fast masses, `Ω ≪ s` | `0.177 ε/(1+ε)² Ω⁴/s³` | `0.263 ε/(1+ε)² Ω⁴/s³` |

**No real band gap.** By (5) there is a gap between `√(3/(1+ε)) s` and `√3 s`. For `ε = 0.3` it is `0.21 s` wide, but the bouncing
motion has the width `Γ_c = 1.6 s`. The impacts fill the gap.

## 4. The nonlinearity in one number

Define the index of a branch as `n = d ln ω / d ln E` at fixed wavenumber: 0 for a linear system. From (5)

$$n_\pm=\frac{3s^2\left[\omega_\pm^2-\Omega^2/(1+\varepsilon)\right]}{2\omega_\pm^2\left(2\omega_\pm^2-\Omega^2-3s^2\right)},\qquad n_++n_-=\tfrac12 .\tag{6}$$

The sum follows from `ω₊²ω₋² = 3s²Ω²/(1+ε) ∝ E`: **the impact has a fixed total nonlinearity of 1/2 and the two branches share it.**
At the exchange point each has 1/4. The branch that belongs to the bouncing mass has 1/2, the other 0.

For a contact force `∝ zⁿ` the equivalent stiffness grows as `E^{(n−1)/(n+1)}` and the sum is `(n−1)/(2(n+1))`:

| Contact | linear | `z³` | `z¹⁹` | impact |
|---|---|---|---|---|
| Total nonlinearity | 0 | 0.25 | 0.45 | 0.5 |

An expansion for small nonlinearity (as for a weak cubic spring) cannot give the impact, because no
linear part of the contact remains at small energy. The parameter that decides is `Ω/s`, that is `ΩD/σ`: the time of a crossing
compared with the period of the wave.

## 5. Kinetic formula

A bouncing mass really moves with constant speed between walls, with a different speed each time. Averaging the exact response of such
flights over Gaussian speeds gives (`ANALYSIS.md`, section 11)

$$G(\omega)=\frac1{s^2}\sum_{q\ \mathrm{odd}}\frac{32}{\pi^4q^4}\left[1+i\sqrt\pi\,\zeta_q\,w(\zeta_q)\right],\qquad\zeta_q=\frac{\sqrt2\,\omega}{q\pi s}.\tag{7}$$

It has the same limits as (4): `1/(3s²)` for `ω → 0`, and `−1/ω² + i√(8/π) s/ω³` for `ω → ∞`. It replaces the dashpot by the spread of
speeds. **Approximate:** each mass keeps its speed from one impact to the next.

## 6. Against the simulation (nothing fitted)

Exact averages: simulation / theory 0.996 to 1.010 for the container (`⟨ẋ²⟩ = Ω²⟨x²⟩`) and 0.988 to 1.012 for (2).

Median error of the picked curves, lower / upper branch, and share of the relative-motion spectrum at the wrong frequency:

| `ε`, `s` | Spring (5) | Spring + dashpot (4) | Spectrum | Kinetic (7) | Spectrum |
|---|---|---|---|---|---|
| 0.3, 0.15 | 10 / 0.4 % | 7 / 0 % | 5 % | 6 / 0 % | 4 % |
| 0.3, 0.52 | 16 / 4 % | 16 / 3 % | 12 % | **7 / 3 %** | 6 % |
| 0.3, 1.5 | 1 / 2 % | 0 / 2 % | 11 % | 0 / 29 % | 5 % |
| 1, 0.15 | 3 / 0.3 % | 0 / 0 % | 2 % | 8 / 1 % | 5 % |
| 1, 0.52 | 4 / 3 % | 3 / 3 % | 7 % | 3 / 8 % | 9 % |
| 1, 1.5 | 1 / 7 % | 1 / 6 % | 10 % | 0 / 19 % | 7 % |

- (4) is the best simple formula: all peaks within 7 %, except the lower branch at medium speed and `ε = 0.3`.
- (7) repairs that case. At high speed it puts the *top* of the upper band 19 to 29 % too high, although its whole spectrum is as good or
  better: the band is so flat that its top says little.
- The index (6) agrees with the simulation to 0.02 to 0.06 at low and medium speed and for the lower branch at high
  speed. For the upper branch at high speed the top cannot be located well enough to test it.

## 7. One container

One container held by a spring has a single `Ω`, so (4) to (6) hold with `Ω = ω0` for irregular motion. For the regular motion after a
strike there are exact results (`ANALYSIS.md`, section 7): first impact `t₁ = arcsin(1/α)/ω0`, and frequency

$$\frac\omega{\omega_0}=\frac1{\sqrt{1+\varepsilon}}\left[1+\frac{\varepsilon}{6(1+\varepsilon)\alpha^2}\right]\quad(\alpha\gg1).$$

## 8. Limits of the theory

- Energy shared equally between all parts. A strong strike traps internal mass 1: it keeps about the speed `v0` for a long time and bounces above the
  band. This depends on `α` itself, not on `α/√N`, and starts between `α` = 1 and 2 for `ε = 0.1`, near 2 for `ε = 0.3` and between 2 and 3 for `ε = 1`
  (`Paper/struck_chain.py`). The other masses are then slower than the formula, 14 % for `ε = 0.3`, `α = 3.5`, `N = 50`. The trapped mass adds a third
  peak to the relative motion, which is not a branch.
- Gaussian speeds; too few fast masses are seen in the simulation at `s ≳ 1`.
- No loss at impact. With loss `s` falls slowly, and the formulas can be used only with the current `s(t)`; this was not tested for the curves.
- Two containers at medium speed do not follow it (peak 8 to 10 % off).
- The individual steps (response of a mean value, equivalent spring) are standard methods of statistical physics and random
  vibration. No source with this formula for the impact chain was found, but the search was not exhaustive.

---

# Further closed equations

Tests: `theory_equations.py` (`N = 50`, nothing fitted). Units `m = k = D = 1`, so `ω0 = 1` and `σ = s`.

## 9. Time between impacts

Every wall is hit by a mass of speed `|w|` at a rate proportional to `|w|`. With Gaussian speeds and equally likely positions, the number of impacts
of one internal mass per unit time is

$$\nu=\frac{\sigma}{\sqrt{2\pi}\,D}.\tag{8}$$

**Exact** for equal sharing. If the speed also stays constant from wall to wall, `t = 2D/|w|`, and the times between impacts have the density

$$p(t)=\frac{4D^2}{\sigma^2t^3}\,e^{-2D^2/(\sigma t)^2},\qquad \bar t=\sqrt{2\pi}\,\frac D\sigma,\qquad t_{1/2}=\sqrt{\frac2{\ln2}}\,\frac D\sigma=1.70\,\frac D\sigma.\tag{9}$$

**Approximate.** For long times `p ∝ t⁻³`: the variance is infinite. This is the irregularity in one formula: the impacts have a mean time but
no typical spread around it, so no period exists.

| `s` | Rate / (8) | Median `σt/D` (theory 1.70) | Largest gap between the distributions |
|---|---|---|---|
| 0.15 | 0.99 | 1.77 | 0.09 |
| 0.52 | 1.01 | 1.73 | 0.05 |
| 1.5 | 1.06 | 1.61 | 0.07 |

Not in (9): short times after two quick impacts at the same wall, seen at low speed, where the containers push the mass back.

## 10. Wavenumber as a function of frequency: how fast a wave decays

Solve (4) for `Ω`. For a wave driven at a real frequency `ω`

$$\boxed{4\sin^2\frac\kappa2=\frac{(1+\varepsilon)\,\omega^2}{1-\varepsilon\,\omega^2G(\omega)}}\tag{10}$$

This is one explicit equation. `κ` is complex: `Re κ` is the dispersion curve, and the amplitude falls as `e^{−Im κ}` from one container to the next.
Equivalently the container has the effective mass `m(1+ε)/(1 − εω²G)`. Limits:

$$\mathrm{Im}\,\kappa\simeq\frac{\varepsilon}{1+\varepsilon}\sqrt{\frac2\pi}\,\frac{s}{\cos(\kappa/2)}\ \ (\omega\gg s),\qquad
\mathrm{Im}\,\kappa\simeq0.132\,\varepsilon\sqrt{1+\varepsilon}\;\frac{\omega^4}{s^3\cos(\kappa/2)}\ \ (\omega\ll s).\tag{11}$$

So with fast masses long waves travel almost freely (`ω⁴`), and the decay is strongest between the two limits:
at `s/ω` = 0.365 for light masses, 0.44 for `ε = 0.3` and 0.6 to 0.67 for `ε = 1`, or about one to two impacts per period (`Paper/scattering.py`). No energy is lost here: the
wave turns into irregular motion. (The second factor is for (7); the dashpot gives 0.089.)

Test: the response to a small harmonic force on container 1, obtained from the undisturbed irregular motion (standard for equal sharing).
Median error over the frequencies 0.3 to 1.9 for `ε = 0.3`:

| `s` | `Im κ`: dashpot (4) | rational (13) | kinetic (7) | `Re κ`, kinetic |
|---|---|---|---|---|
| 0.15 | 14 % | 17 % | 17 % | 0.1 % |
| 0.52 | 29 % | 28 % | **13 %** | 1.1 % |
| 1.5 | 17 % | 9 % | **9 %** | 0.2 % |

At `s = 1.5` the formula follows `Im κ` from 0.004 to 1. Smaller values disappear in the noise, so the `ω⁴` law is tested only down to
`ω ≈ 0.65`. At `s = 0.15` kinetic theory is up to about 35 % too low between `ω` = 0.7 and 1.1.

## 11. Group velocity

From (5), without the dashpot, for both branches:

$$v_g=\frac{d\omega}{d\kappa}=\frac{\Omega\cos(\kappa/2)\left[\omega^2-3s^2/(1+\varepsilon)\right]}{\omega\left(2\omega^2-\Omega^2-3s^2\right)}.\tag{12}$$

Lower branch, long waves: `v_g = 1/√(1+ε)` for every speed. Flat parts have `v_g → 0`: energy stays in the bouncing masses.

## 12. Dispersion relation as a polynomial

The kinetic formula (7) needs special functions. Give the dashpot a memory instead,

$$G=\frac1{3s^2-\omega^2-i\omega s\,M(\omega/s)},\qquad M(u)=\Gamma+\frac{m_0}{a-iu}+\frac{m_1}{(a-iu)^2}.\tag{13}$$

Three properties of free flights with Gaussian speeds fix the constants. Their correlation has no `t²` and no `t³` term at `t = 0`, and `Im G → 0.2633 ω/s³` for
`ω → 0`:

$$\Gamma=\sqrt{8/\pi}=1.596,\quad m_0=\Gamma^2-3=-0.454,\quad m_1=\Gamma^3+a\,m_0=3.257,\quad a=1.779,$$

with `a` the positive root of `0.774a² − 2m₀a − Γ³ = 0`. With `ω = i s p` the dispersion relation is a real polynomial of degree six:

$$\boxed{(1+\varepsilon)s^2p^2\left[P(p)+\beta\frac{\Omega^2}{s^2}(a+p)^2\right]+\Omega^2P(p)=0}\tag{14}$$

$$P(p)=(3+\Gamma p+p^2)(a+p)^2+m_0\,p\,(a+p)+m_1\,p .$$

`Im p` gives the frequency and `−Re p` the decay in time. In the three cases checked it has two oscillating solutions (the two branches), all decaying.
Example `ε = 0.3`, `s = 0.52`, `Ω = 1.2`: `ω = 0.83 − 0.17i` and `1.26 − 0.19i`.

Median error of the picked curves, lower / upper, and misplaced share of the relative spectrum:

| `ε`, `s` | Dashpot (4) | Polynomial (13) | Kinetic (7) |
|---|---|---|---|
| 0.3, 0.15 | 7 / 0 %, 5 % | 6 / 0 %, 4 % | 6 / 0 %, 4 % |
| 0.3, 0.52 | 16 / 3 %, 12 % | 7 / 3 %, 11 % | 7 / 3 %, 6 % |
| 0.3, 1.5 | 0 / 2 %, 11 % | 0 / 12 %, 10 % | 0 / 29 %, 5 % |
| 1, 0.15 | 0 / 0 %, 2 % | 8 / 0 %, 2 % | 8 / 1 %, 5 % |
| 1, 0.52 | 3 / 3 %, 7 % | 3 / 2 %, 6 % | 3 / 8 %, 9 % |
| 1, 1.5 | 1 / 6 %, 10 % | 0 / 3 %, 8 % | 0 / 19 %, 7 % |

(13) has the smallest worst error of a curve (12 %; dashpot 16 %, kinetic 29 %). It shares the limits of (7) but is not close to it in between: `G` differs by
up to 37 % of its maximum. It is a separate approximation, not an expansion of (7).

## 13. Energy loss: the curves move in time

With restitution `r` an impact removes `m_r w²(1−r²)/2`. With (8) and equal sharing (`ANALYSIS.md`, section 20)

$$s(t)=\frac{s_0}{1+t/\tau},\qquad \tau=\frac{3\sqrt{2\pi}}{(1-r^2)\,s_0}.\tag{15}$$

Put `s(t)` into (5): the branches slide down with the energy. The wave `κ` is first carried by the container with its locked mass (`Ω/√(1+ε)`) and
finally by the container alone (`Ω`). They exchange at `√3 s = Ω`:

$$t^*(\kappa)=\tau\left[\frac{\sqrt3\,s_0}{\Omega(\kappa)}-1\right].\tag{16}$$

Short waves lose their masses first, long waves last. Test with `r = 0.98`, `ε = 1`, `s₀ = 1.2` (`τ = 158`):

- `s(t)`: within 5 % up to `t ≈ 2τ`, then too low, by 14 % at `t = 5.3τ`. The internal masses lose energy more slowly than (15) says.
- Branches with `s(t)` from (15), median error lower / upper: 3 / 10 % at `t = 40`, 6 / 3 % at 280, 18 / 1 % at 840. With `s` taken from the simulation the
  last one is 6 / 1 %, so most of that error comes from (15) and not from the dispersion relation.
- The highest container peak does switch, short waves first, but later than (16): at `t` = 80, 240, 400 against `t*` = 45, 149, 288. It happens at
  `√3 s/Ω = 0.83` to `0.90` instead of 1. (16) gives the order and the scale, not the exact time.

This is the weak-loss case. For strong loss equal sharing fails and (15) is far too low at late times, see section 21.

## 14. What can and cannot be written in closed form

| Quantity | Status |
|---|---|
| Motion between impacts, sum over kicks (`ANALYSIS.md`, section 6) | exact, once the impact times are known |
| Impact times of a chain | no closed form: each is a root that depends on all earlier ones |
| Relation (1), locked line, `⟨z²⟩`, `⟨ż²⟩`, rate (8), starting rate (3) | exact (averages: for equal sharing) |
| `n₊ + n₋ = 1/2` | exact within the spring model (5) |
| Response `G(ω)` | approximate: (4), (7) or (13) |
| `κ(ω)`, widths, decay, group velocity | follow from the chosen `G` |

# Part 2: laws of the impact itself

Tested by `impact_laws.py`, nothing fitted. `T = m_r σ²` is the energy scale of the relative motion, `β = ε/(1+ε)`, `w` a relative speed.

## 15. Restoring force: a one-particle gas

The walls store no energy. A constant force `f` on `z` only changes how likely each position is, `p(z) ∝ exp(f z/T)` for `|z| < D` (equal sharing):

$$\frac{\langle z\rangle}{D}=\coth u-\frac1u,\qquad u=\frac{fD}{T}.\tag{17}$$

- Small force: `⟨z⟩ = fD²/(3T)`, so `k_c = 3 m_r σ²/D²`, the stiffness of section 5.
- The other way round, `fD/T = 3q + (9/5) q³ + …` with `q = ⟨z⟩/D`: a hardening spring whose every coefficient grows with the energy.
- Large force: `⟨z⟩ → D − T/f`. The mean never reaches the wall.
- With no load the mean force on each wall is `T/(2D)`: pressure times volume equals energy, as in a gas.

The stiffness is entropic: it comes from the motion, like gas pressure, and vanishes with it. (17) is the Langevin function known from magnets and
polymer chains; the mathematics is not new.

Test (`ε = 0.3`, `s = 0.3` and `0.8`, `u` up to 3.9): `⟨z⟩` within 3 %, force on the loaded wall within 0.4 %. The force has to be applied slowly.
After a sudden load the chain had not settled within the averaging time.

## 16. One speed gives a negative stiffness

Let all masses have the same speed `w`. Then the response is elementary, with `a = ωD/w`:

$$G_w(\omega)=-\frac{1}{\omega^2}\left[1+\sec^2a-\frac{2\tan a}{a}\right],\qquad G_w(0)=-\frac{D^2}{3w^2}.\tag{18}$$

The sign is **negative**: pushed slowly to the right, the mass is on average further left, because the push slows it there and it stays longer. Averaging (18)
over Gaussian speeds gives (7) (equal to 4 digits at three frequencies) with `G(0) = +D²/(3σ²)`. The positive stiffness therefore comes from the spread of
speeds: at each frequency some masses are slow enough (`w ≲ ωD`) to follow. An impact spring is a property of the irregular motion, not of a single
bouncing mass. This is also why results for periodic impacts cannot simply be carried over.

## 17. An impact radiates waves

A mass bouncing at speed `w` has the frequency `πw/(2D)` and pushes its container with the odd multiples of it. The chain carries only frequencies below `2ω0`.
For small `ε` the power sent into the infinite chain gives (units `k = m = D = 1`)

$$\frac{dw}{dt}=-\beta\,w^3S(w),\qquad S(w)=\sum_{q\ \mathrm{odd},\ q<4/(\pi w)}\frac{1}{\sqrt{1-(q\pi w/4)^2}}.\tag{19}$$

- Slow mass: `S → 1/w`, so `dw/dt = −βw²` and `w` falls as `1/t`. A perfectly elastic impact then loses energy like one with restitution `1 − 2β`:
  the energy is not destroyed, it leaves as waves.
- `w > (4/π) D ω0 = 1.27 D ω0`: no multiple lies in the band, `S = 0`. The mass cannot radiate.

Test, one mass in a chain at rest: for `ε = 0.01` within 10 % (up to `t = 190`). For `ε = 0.05` within 36 %, for `ε = 0.3` only the scale is right.

## 18. Trapped masses

Above the band there is an exact state of the infinite chain: the mass strikes the walls in turn with frequency `ω > 2ω0` and the containers move only near it.

$$v=\left[\frac{\pi}{2\omega}+\frac{4\varepsilon\omega}{\pi}\sum_{q\ \mathrm{odd}}\frac{1}{\sqrt{q^2\omega^2(q^2\omega^2-4)}}\right]^{-1}.\tag{20}$$

Such localized breathers are known for chains with fixed barriers. Here the struck object is a free internal mass. The energy of (20) has a **minimum**:

| `ε` | Least energy as a start speed | At frequency | Observed: decays / stays trapped |
|---|---|---|---|
| 0.05 | 1.56 `Dω0` | 2.29 `ω0` | 1.75 / 1.8 |
| 0.3 | 1.61 `Dω0` | 2.47 `ω0` | 2.2 / 2.3 |

- Below the least energy no trapped state exists. It is necessary, not sufficient: a mass started in a chain at rest first radiates a part.
- Started on (20), the state kept its speed to 4 digits up to `t = 1000` at `ω = 2.6` and `3.5`. At `ω = 2.2`, on the other side of the minimum, it broke up
  (`ε = 0.05`) or moved to a stable state (`ε = 0.3`). So the minimum separates unstable from stable states in these six runs; this is not a proof.
- Masses that stayed trapped agree with (20) within 1 %.

## 19. Exchange in an irregular chain, and where the law fails

The waves of an irregular chain change the speed at random. The same calculation gives a diffusion constant `D(w) = β s² w² S(w)`, against `β s² w` for
independent kicks.

- Very weak coupling, `ε = 0.0003`: agrees in size below `w ≈ 0.9`, with errors up to about 60 %. No exchange (0.00 ± 0.01) from `w = 1.6` on.
- The predicted peak just below `w = 1.27` is **not** seen (0.8 instead of 5.9). The law assumes that the speed hardly changes while the kicks stay in
  step. That fails there. A better theory of this region is missing.
- Realistic coupling, `ε = 0.05`: (19) type laws do not hold. Fast masses still exchange energy, about 5 times less than independent kicks would give.
  Trapping is then only partial.

## 20. The picture in one table

| Law | Holds for |
|---|---|
| (17) gas law and nonlinear restoring force | any `ε`; irregular motion with equal sharing |
| (18) negative stiffness of one speed | exact for a given small motion of the container |
| (19) radiation | small `ε`, chain at rest |
| (20) trapped state, least energy | any `ε`, exact for the infinite chain at rest |
| `D(w)` | only very small `ε`, not near `w = 1.27` |

## 21. Strong loss: every wave cools at its own rate

Tested by `strong_loss.py` for `r = 0.98` to `0.5`, nothing fitted. Units `k = m = D = 1`.

**Why (15) fails.** It assumes that all parts share the energy equally while the chain cools. A long wave carries its masses along, hardly any impact
opposes it, and it keeps its energy. Short waves and the internal masses cool quickly.

**Rate of one wave.** From the dispersion relation with the kinetic response (7), the energy `e` of the wave `κ` falls at the rate

$$\gamma_\kappa=\beta\,\Omega^2\,\omega\,\mathrm{Im}\,G(\omega),\qquad
\gamma_\kappa\simeq\sqrt{\tfrac{8}{\pi}}\,\beta s\ \ (\Omega\gg s),\qquad
\gamma_\kappa\simeq 0.263\,\varepsilon\,\frac{\omega^4}{s^3}\ \ (\Omega\ll s).\tag{22}$$

Short waves lose energy at a rate proportional to `s`. For long waves the rate is far smaller and grows as the masses slow down.

**Balance.** The waves heat the masses, the masses shake the waves, and only the impacts remove energy:

$$\frac{de_\kappa}{dt}=-\gamma_\kappa\left(e_\kappa-\frac{1+r}{2}\beta s^2\right),\qquad
\frac{dE}{dt}=-(1-r^2)\,\frac{\beta s^3}{\sqrt{2\pi}}.\tag{23}$$

`E` is the total energy per container. It fixes `s` once the wave energies are known. The factor `(1+r)/2` is exact for short waves only. The link between
`E`, `e` and `s` interpolates between carried and free masses and is an approximation.

**One long wave.** Heating by the wave then balances the loss at the impacts, which fixes `s`, and with `ω` constant

$$-\frac{d\sqrt{E}}{dt}=\frac{\omega^2}{2}\left[\frac{0.263\,(1-r^2)\,\beta\,\varepsilon}{\sqrt{2\pi}}\right]^{1/2}.\tag{24}$$

The right side does not depend on the amplitude: the amplitude falls along a **straight line and reaches zero in finite time**, like friction, not
exponentially like a dashpot. A linear decay is known for a single oscillator with an impact damper.

**Test** (`N = 50`, start `s₀ = 1.2` or `0.5`, `ε = 0.3` or `1`, up to `t = 850`):

| `r` | Speed `s`, simulation / (23) | Speed `s`, simulation / (15) |
|---|---|---|
| 0.98 | 0.96 to 1.05 | 0.93 to 1.22 |
| 0.9 | 0.91 to 1.01 | 0.90 to 1.84 |
| 0.7 | 0.69 to 1.00 | 0.87 to 2.48 |
| 0.5 | 0.60 to 1.00 | 0.85 to 2.35 |

- For `r = 0.7`, `ε = 0.3`, `s₀ = 1.2` the five longest waves hold up to 37 times the energy of the short ones. (23) follows both groups over almost three decades.
- (23) keeps the masses too fast at late times, most for `r = 0.5` and `ε = 1`. There the energy of the short waves is more than 3 times too high.
- (24): the simulated amplitude stays within 1 % of a straight line. Its slope is 0.95 to 1.64 times (24) in seven cases. It is also 1.4 times larger for a
  four times larger start speed, which (24) does not contain.
- Both branches survive for all `r`. With the simulated `s`, the spring model gives the upper branch within 4 %. The lower branch is within 0.03 `ω0` from
  `t = 80` on. In the first window, where `s` drops within the window itself, it is up to 0.15 `ω0` too high.
- Half the time step changes the ratios by at most 0.04.

# Part 3: proof of the law

## 22. Statement and proof

Units `k = m = D = 1`, impacts without loss, `s² = ⟨ż²⟩`, `Ω = 2 sin(κ/2)`. The law is

$$\omega^4-\omega^2(\Omega^2+3s^2)+\frac{3s^2\Omega^2}{1+\varepsilon}=0.\tag{25}$$

**Assumption.** The motion is irregular: over a long time every state of the given energy is visited equally often (equal sharing of energy, long chain).
This is checked by simulation, not proved. Everything in steps 1 to 4 follows from it without further approximation.

**Step 1, averages.** Without loss, the motion between impacts and the impacts themselves preserve volume in phase space and energy. The equilibrium
probability is therefore `exp(-E/T)` with the walls `|z| ≤ 1`. The walls store no energy, so `x` and `z` are independent, `z` is uniform, and
all velocities are Gaussian. For the wave `κ` with container part `X` and relative part `Z`:

$$\langle uu^T\rangle=\begin{pmatrix}T/\Omega^2&0\\0&1/3\end{pmatrix},\qquad
\langle vv^T\rangle=\begin{pmatrix}T&T\\T&s^2\end{pmatrix},\qquad T=\frac{\varepsilon s^2}{1+\varepsilon},\qquad u=(X,Z),\ v=\dot u.\tag{26}$$

**Step 2, equation of motion.** For any stationary motion, splitting off the part of the force that follows `u` and `v` (Mori projection) is an identity:

$$\ddot u=-Ku-\int_0^t M(t-t')\,\dot u(t')\,dt'+F(t),\qquad K=\langle vv^T\rangle\langle uu^T\rangle^{-1},\tag{27}$$

with a remaining force `F` that is uncorrelated with the starting `u` and `v`. `K` is the exact average stiffness. `M` is the memory of the impacts.

**Step 3, stiffness.** From (26),

$$K=\begin{pmatrix}\Omega^2&3T\\\Omega^2&3s^2\end{pmatrix},\qquad
\det(K-\omega^2)=\omega^4-\omega^2(\Omega^2+3s^2)+3\Omega^2(s^2-T).$$

With `s² - T = s²/(1+ε)` this is (25). **The law is the exact dispersion relation of the average stiffness.** The only thing left out is `M`.

**Step 4, consequences of (25).**
- Two branches, always: at `ω² = Ω²/(1+ε)` the left side of (25) is `-εΩ⁴/(1+ε)² < 0`, so one root lies below this line and one above.
- One variable: `ω/Ω` depends only on `ε` and `s/Ω`.
- `ω₊ω₋ = √3 sΩ/√(1+ε)`. As `s² ∝ E`, `n₊ + n₋ = 1/2`.
- `s ≪ Ω`: `ω₊ → Ω`, `ω₋ → √3 s/√(1+ε)`. `s ≫ Ω`: `ω₋ → Ω/√(1+ε)`, `ω₊ → √3 s`.

**Step 5, what the memory does (approximate).** `M` starts at the impact rate `√(8/π) s` (3).
- The container line is sharp in both limits. For `s ≪ Ω` the contact force is small against the spring force; for `s ≫ Ω` the relative motion vanishes by (1).
  The second limit is exact for the impacts themselves: `⟨Z²⟩/⟨X²⟩ = Ω²/(3T) → 0`, so by (1) `X` concentrates on the line `Ω/√(1+ε)`. The first is not proved.
- The other branch has a frequency of about `√3 s` and a damping of about `1.6 s`. Both grow with `s`, so it is a **broad band at every energy**.
  (25) gives its scale, not an exact peak.

So the law is proved for the average stiffness, and for the sharp line in the limit `s ≫ Ω`. For the peak of the broad band it is an approximation.

**At least two peaks, for the impacts themselves.** The energy does not change if `z → -z` at fixed `x`, so `⟨XZ⟩ = 0`. With `R(ω)`, the right side of (1), and
the spectrum `S(ω) ≥ 0` of `X`, this means `∫ R S dω = 0`. `R` is negative below the line `Ω/√(1+ε)` and positive above it, and `⟨Z²⟩ = 1/3` is not zero. So `X` and
`Z` move on both sides of the line. The spectrum of `Z` is `R²S`, which vanishes on the line if `S` is finite and continuous. The relative motion has at least one peak on
each side. That there are never more is computed and simulated, not proved.

**Two modes with the dashpot.** For motion as `e^{pt}`, (4) gives `p²(p²+Γp+3s²) + Ω²[p² + (Γp+3s²)/(1+ε)] = 0` with `Γ = √(8/π) s`. Both brackets are positive for
real `p` as `Γ² < 12s²`, so there are two complex pairs. The Routh-Hurwitz condition is `εΓ²Ω⁴/(1+ε)² > 0`, so both decay.

**The impacts are not springs.** `K` is a long-time average. During `10/ω0` the stiffness `m_r⟨ż²⟩/⟨z²⟩` of single containers spreads from 0.29 to 1.94 times (2) at `s = 0.52`,
and during `10⁴/ω0` from 0.95 to 1.05 (middle two thirds). A container with a trapped mass keeps a much stiffer value. Linear springs in place of the impacts give the position of the
branches but only thin lines: they share 8 to 64 % of the spectrum of the relative motion with the simulation. The kinetic form (7), which uses free flights and no spring, shares 90 to 96 %
(`Paper/container_springs.py`).

**What (25) says about the real spectrum.** By (1), `X/ω² = (X+εY)/Ω²`. With (26) this fixes four integrals of the container velocity spectrum `P`:
`∫P = T`, `∫P/ω² = T/Ω²`, `∫P/ω⁴ = (1+ε)T/Ω⁴`, `∫P/ω⁶ = [(1+ε)²T/Ω² + ε²/3]/Ω⁴`. The roots of (25) are the only pair of lines with the same four integrals (a two-point
Gauss quadrature). The energy of `P` below `ω₋` is therefore at most the strength of the lower line, and the energy below `ω₊` is at least this strength.

`Paper/exact_checks.py` tests these statements: they hold for all 270 waves tested and for 20000 random cases of the dashpot.

## 23. Parametric study

`law_study.py`, nothing fitted: `ε` = 0.1, 0.3, 1, 3 and `s` = 0.1 to 3 (24 cases, 49 waves each). The container spectrum gives the sharp line. The other
branch is the hump of the relative motion on the other side of the exact line `Ω/√(1+ε)`.

| Quantity | Median error of (25) |
|---|---|
| Frequencies from the averages, eigenvalues of `K` | 0.1 to 3.0 % |
| Sharp line, `s ≤ 0.4` or `s = 3` | 0.1 to 1.9 % |
| Sharp line, `s = 0.8` and `1.5`, where many waves have `√3 s ≈ Ω` | 1.1 to 6.2 % |
| Broad band, `ε = 0.3` to `3`, `s ≤ 1.5` | 3 to 14 % |
| Broad band, `ε = 0.1` or `s = 3` | 14 to 39 %, always above (25) |

- Starts with the energy only in the containers or only in the masses reach the same speed and the same errors as the equilibrium start.
- Chain length 2 to 100: averages within 0.6 %, sharp line within 4.3 % (2 and 5 containers) and 1.4 % (10 and more). The broad band is 20 to 23 % off here
  (`ε = 0.3`, `s = 0.5`) for every length, so this error is not an effect of size. Time steps 0.005 to 0.02 give the same.
- Sensitivity near `κ = 0.5π`, `ε = 0.5`, `s = 0.5` (percent change of `ω` per percent, two standard errors in the figure):

| | `k` | `m` | `μ` | `D` | Energy |
|---|---|---|---|---|---|
| Lower, law | +0.09 | -0.02 | -0.48 | -0.82 | +0.41 |
| Lower, simulation | -0.02 | +0.14 | -0.64 | -1.04 | +0.52 |
| Upper, law | +0.41 | -0.48 | -0.02 | -0.18 | +0.09 |
| Upper, simulation | +0.32 | -0.37 | -0.13 | -0.35 | +0.18 |

The law gives the right order of importance: gap, mass `μ` and energy control the lower branch, `k` and `m` the upper one. The size is off by up to 0.22, and the
energy exponents add up to 0.70 instead of 0.5: at this medium speed the memory matters.

# Part 4: the law of the nonlinearity

Tested by `nonlinearity_law.py`, nothing fitted. `T = m_r σ²`, `σ² = ⟨ż²⟩`, `m_r = μm/(μ+m)`, `z = x - y`.

## 24. Equation of motion

$$m\ddot x_n=k(x_{n+1}-2x_n+x_{n-1})-F_n,\qquad \mu\ddot y_n=F_n,\qquad
\boxed{F=(1+r)\,m_r\,\dot z\,|\dot z|\;\delta(|z|-D)}\tag{28}$$

`ż` is the relative speed just before the impact, moving towards the wall. **Exact.** An impact with the impulse `(1+r) m_r ż` happens when `|z| = D`, and
`δ(t - t_i) = |ż| δ(|z| - D)` turns the time of the impact into the state of the system. The springs are linear. `F` is the only nonlinear term.

**Source.** The impulse is linear in the speed. The nonlinearity is that the *time* of the impact depends on the motion: a faster mass hits harder **and** more
often. Speed times speed gives the square. Without springs, `F` has no time scale of its own: twice the speed is the same motion in half the time, with four
times the force. A linear force would only double.

**One parameter.** With lengths in `D` and times in `1/ω0`, only `s = σ/(Dω0)`, `ε` and `r` remain. More energy or a smaller gap is the same change.

## 25. Size: mean force and stiffness

For equal sharing of energy and `r = 1` (**exact** averages):

$$\langle F_{\rm wall}\rangle=\frac{m_r\sigma^2}{2D},\qquad k_c=\frac{T}{\langle z^2\rangle}=\frac{3m_r\sigma^2}{D^2}\propto E^1 .\tag{29}$$

For a contact with the energy `A|z|^{n+1}` the same average is

$$k_c=\frac{T}{\langle z^2\rangle}=T\left(\frac AT\right)^{\frac{2}{n+1}}\frac{\Gamma\!\left(\frac1{n+1}\right)}{\Gamma\!\left(\frac3{n+1}\right)}
\propto E^{\,p},\qquad p=\frac{n-1}{n+1}.\tag{30}$$

`p` is 0 for a linear spring, 1/2 for `z³`, and 1 for the impact, the limit `n → ∞`. **The impact is the strongest hardening among these contacts.** The branches
share `n₊ + n₋ = p/2` within the average-stiffness model.

## 26. Expression: the impact as a nonlinear spring

For slow motion with the energy `T`, (17) inverted and expanded with `q = ⟨z⟩/D` gives

$$\boxed{\bar F(q)=\frac{m_r\sigma^2}{D}\left[3q+\frac95q^3+\frac{297}{175}q^5+\dots\right]},\qquad
\bar F\to\frac{m_r\sigma^2}{D}\,\frac{1}{1-q}\ \ (q\to1).\tag{31}$$

It differs from a Duffing spring in two ways:
- Every coefficient, **the linear one included**, is proportional to the energy. Nothing is left at small energy, so an expansion around a linear system fails.
- The force has no upper limit at the wall. The polynomial up to `q⁵` is useful up to about `q = 0.6`.

With the impact rate (3) as damping, a reduced equation for slow motion is (**approximate**: no memory, small `q̇`, random part left out)

$$m\ddot x_n\simeq k(x_{n+1}-2x_n+x_{n-1})-\bar F(q_n)-\sqrt{\tfrac8\pi}\,\frac{m_r\sigma}{D}\,\dot z_n .\tag{32}$$

(31) was tested, (32) as a time simulation was not.

## 27. Why the motion becomes irregular

Take two nearly equal motions with the difference `δz, δż` just before an impact, and let `g` be the relative acceleration from the springs. For `r = 1`

$$\delta z^+=-\delta z,\qquad \delta\dot z^+=-\delta\dot z+\frac{2g}{\dot z}\,\delta z .\tag{33}$$

**Exact** for small differences. The impact and the springs are both needed: without springs `g = 0` and differences grow only in proportion to time. Slow impacts
(`ż → 0`) separate the motions most.

## 28. Tests

| Law | Result |
|---|---|
| Wall force (29), `ε` = 0.1 to 3, `s` = 0.05 to 3 | 0.99 to 1.02 times the law; exponent of the speed 1.995 to 2.001 (law 2) |
| Stiffness (30), energy varied 256 times | exponent 0.503 (`z³`), 0.902 (`z¹⁹`), 1.000 (impact); law 0.5, 0.9, 1 |
| Spring law (31), `q` up to 0.63 | mean position within 2.5 % |
| One impact (33) | equal to 6 decimals |
| Growth rate of small differences, `s` = 0.05 to 3.2 | impact 0.10 to 0.55 `ω0`, `z³` 0.03 to 0.17 `ω0`, linear 0.002 `ω0` (slow drift, not exponential) |

The runs for (30) start with equal sharing and test that it lasts. The growth rate is measured; there is no formula for it here.

# Part 5: one relation between impact, nonlinearity and dispersion curve

Tested by `three_links.py`, nothing fitted. No loss, equal sharing of energy, units `k = m = D = 1`, `Ω = 2 sin(κ/2)`.

## 29. The relation

Three quantities:
- **Impact:** the contact stiffness grows as `k_c ∝ E^p`. From (28) and (30): `p = 1` for the impact, `1/2` for `z³`, `0` for a linear spring.
- **Nonlinearity:** `n(κ) = ∂ln ω/∂ln E` at a fixed wave.
- **Dispersion curve:** its slope, the group velocity `v_g = dω/dκ`.

Without loss the chain has two frequencies only: `Ω` from the linear springs and `√(k_c/m_r)` from the contact (`√3 s` for the impact). If both grow by the same factor,
every frequency of the chain grows by this factor:

$$\omega(\lambda\,\Omega,\ \lambda^2k_c)=\lambda\,\omega(\Omega,\ k_c).\tag{34}$$

The derivative with respect to `λ` gives `∂ln ω/∂ln Ω + 2 ∂ln ω/∂ln k_c = 1`. With `n = p ∂ln ω/∂ln k_c` and `dΩ/dκ = cos(κ/2)`:

$$\boxed{\;n(\kappa)=\frac p2\left[1-2\tan\!\frac\kappa2\;\frac{v_g}{\omega}\right]\;}\tag{35}$$

**What is assumed.** That the contact acts locally, so that `κ` enters only through `Ω`. The average spring is not needed: for the impact, (35) also holds for the kinetic formula
(7), for the complex frequency, so for the width of a branch as well (checked to 6 decimals).

**Meaning.**

| Shape of the curve at `κ` | `n` | Physics |
|---|---|---|
| Flat, `v_g = 0` for `κ < π` | `p/2`, the full nonlinearity | the wave lives in the contact |
| `ω ∝ Ω` | 0 | the wave lives in the linear springs |
| Between | between | both |
| Steeper than `ω ∝ Ω` | negative | frequency falls with energy |

For the average spring of section 3 the bracket is also an energy share. With `z/x` from (1):

$$1-2\tan\frac\kappa2\,\frac{v_g}\omega=\frac{k_c|z|^2}{k_c|z|^2+\Omega^2|x|^2}.\tag{36}$$

So the nonlinearity of a wave is `p/2` times the **share of its elastic energy that sits in the contact**. The shares of the two branches add up to 1, which is the
sum rule (6).

**Chain of causes.** Force ∝ speed² (28) → contact stiffness ∝ energy, `p = 1` (29) → the contact frequency moves, the spring frequency does not → a flat branch moves as `√E`,
a sloping branch stays, and where they meet they exchange roles.

**Consequence.** For weak loss the slope at one time tells how the curve will move: `d ln ω/dt = n d ln E/dt`.

## 30. Tests

(34) without any slope: `s` raised by 1.32, the curve compared at `1.32 Ω`. The control raises `Ω` but not the energy.

| | Median difference | 90 % of the waves within | Control, median |
|---|---|---|---|
| Impact, broad band | 5.3 % | 17.9 % | 22.1 % |
| Impact, sharp line | 0.5 % | 3.7 % | 1.4 % |
| `z³`, broad band | 1.1 % | 4.4 % | 11.8 % |
| `z³`, sharp line | 0.2 % | 1.0 % | 2.2 % |

(35), `n` from three energies against `n` from the slope at one energy:
- Sharp line on one branch: rms difference 0.024 (impact) and 0.008 (`z³`), with `n` up to 0.15 and 0.10. For the impact the correlation is only 0.68: `n` is small there
  and the noise is of similar size.
- Broad band of the impact: median difference 0.06 to 0.34 in ten cases. The slope of a broad hump is too uncertain for a sharp test; (34) is the better one.
- Where the container line jumps from one branch to the other (`√3 s ≈ 0.6` to `0.9 Ω`) there is no slope to take. The line seen there falls with energy although `n > 0` on each branch.

**Reading the impact from the curve.** (5) can be solved for the stiffness,

$$k_c/m_r=3s^2=\frac{\omega^2(\Omega^2-\omega^2)}{\Omega^2/(1+\varepsilon)-\omega^2}.\tag{37}$$

From the simulated sharp line this gives 0.79 to 1.63 times the true `s`, with the kinetic formula 0.73 to 1.23 times. Good for the order of magnitude, not a precise measurement: the sharp
line depends only weakly on `s`.

**Known and new.** Renormalised frequencies from energy averages are known for Fermi-Pasta-Ulam chains (arXiv nlin/0703051, 2512.00929). There one factor multiplies the whole
curve. Here the contact is inside the container and `n` changes along the curve. Four short searches found no source for (35); that is not proof that it is new.
