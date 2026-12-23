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

"Equal sharing" means that every quadratic part of the energy has the mean `T/2`, with `T = m_rσ²`. After a strike
`α = v0/(Dω0)` on container 1, `s ≃ (α/√N)√((1+ε)/(3ε))` for `α/√N ≤ 1`.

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

- Energy shared equally between all parts. A strong strike (`α/√N > 1`) leaves extra energy in internal mass 1.
- Gaussian speeds; too few fast masses are seen in the simulation at `s ≳ 1`.
- No loss at impact. With loss `s` falls slowly, and the formulas can be used only with the current `s(t)`; this was not tested for the curves.
- Two containers at medium speed do not follow it (peak 8 to 10 % off).
- The individual steps (response of a mean value, equivalent spring) are standard methods of statistical physics and random
  vibration. No source with this formula for the impact chain was found, but the search was not exhaustive.
