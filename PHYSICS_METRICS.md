# Physics Metrics & Figure of Merit

This document outlines the physical quantities calculated during the simulation and how they contribute to the optimization objectives.

## 1. Effective Index ($n_{eff}$)

The Finite-Difference Frequency-Domain (FDFD) solver calculates the complex effective index of the propagating mode:

$$ n_{eff} = n_{real} + i \cdot n_{imag} $$

*   **$n_{real}$**: Determines the phase velocity of the light ($\beta = k_0 n_{real}$).
*   **$n_{imag}$**: Determines the attenuation (loss) of the signal as it propagates.

## 2. Confinement Loss ($\alpha$)

Loss is derived directly from the imaginary part of the effective index. It represents how much light leaks out of the waveguide or is absorbed by materials (like metals).

**Formula:**
$$ \alpha [\text{dB/m}] = \frac{40 \pi}{\lambda [\text{m}] \cdot \ln(10)} \cdot n_{imag} $$

*   **Optimization Goal:** Minimize this value (or $n_{imag}$).

## 3. Propagation Length ($L_{prop}$)

The propagation length is defined as the distance over which the optical power decays to $1/e$ of its initial value. It is the inverse of the power attenuation coefficient.

**Formula:**
$$ L_{prop} [\text{m}] = \frac{\lambda [\text{m}]}{4 \pi \cdot n_{imag}} $$

*   **Optimization Goal:** Maximize this value for long-distance transport.

## 4. Nonlinear Coefficient ($\gamma$)

The nonlinear parameter $\gamma$ quantifies the strength of the Kerr nonlinearity (Self-Phase Modulation) in the waveguide. It depends on the material's nonlinear index ($n_2$) and the confinement of the optical field within that material.

**Vectorial Formula:**
$$ \gamma = \frac{k_0 \epsilon_0}{\mu_0} \frac{\iint n^2(x,y) n_2(x,y) \left( \frac{2}{3} |E|^4 + \frac{1}{3} |E^2|^2 \right) dx dy}{ \left| \iint (E \times H^*) \cdot \hat{z} \, dx dy \right|^2 } $$

*   **$n_2$**: Nonlinear refractive index of the material (e.g., Silicon $\approx 4.5 \times 10^{-18} m^2/W$).
*   **Optimization Goal:** Maximize this value for nonlinear applications (frequency combs, supercontinuum generation).

## 5. Figure of Merit (FOM)

In nonlinear optics, there is often a trade-off between high nonlinearity (which requires tight confinement, often near lossy metals or rough boundaries) and low loss. The Figure of Merit combines these into a single metric representing the total nonlinear phase shift achievable over one propagation length.

**Definition:**
$$ \text{FOM} [W^{-1}] = \gamma \times L_{prop} $$

*   **Interpretation:** A higher FOM means the waveguide can generate significant nonlinear effects before the signal is lost.
*   **Optimization Logic:** The `nonlinear` objective mode in this project attempts to maximize $\log(\gamma) + \log(L_{prop})$, which is mathematically equivalent to maximizing the product $\gamma \cdot L_{prop}$ (the FOM).

## 6. Group Velocity Dispersion (GVD)

Dispersion describes how the refractive index changes with wavelength, causing optical pulses to broaden or compress over time.

**Calculation:**
The code calculates GVD by solving the mode at three wavelengths ($\lambda_{center}, \lambda \pm \delta$) and using a finite difference approximation for the second derivative:

$$ D = -\frac{\lambda}{c} \frac{d^2 n_{eff}}{d \lambda^2} $$

*   **Units:** ps / (nm $\cdot$ km)
*   **Significance:**
    *   **Anomalous Dispersion ($D > 0$):** Required for soliton formation and many nonlinear processes.
    *   **Normal Dispersion ($D < 0$):** Pulse broadening.

## 7. Fabrication Yield Estimate

The benchmark includes a Monte Carlo tolerance study.

1.  Take the optimized geometry parameters ($x_{opt}$).
2.  Generate $N$ samples by adding Gaussian noise ($\sigma \approx 2\%$ of parameter range).
3.  Simulate all samples.
4.  **Yield %** = (Number of samples where Cost < Threshold) / Total Samples.

This metric ensures the design is robust enough to be manufactured despite fabrication errors.