English | [日本語](README.md)

<img src="docs/icon.png" width="96" align="right" alt="icon">

# CT Low-Dose Simulator

[![tests](https://github.com/kawawwww/CT_lowdose_simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/kawawwww/CT_lowdose_simulator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A desktop app that **simulates the CT images you would get at a lower dose** from CT images (DICOM) acquired at the routine dose.
Because it adds noise according to the photon count in the projection domain, it produces noise that is closer to reality (strength that depends on object thickness, streak patterns) than adding Gaussian noise on the image.

![screenshot](docs/screenshot.png)

## Features

- **Specify the dose relative to the DICOM acquisition conditions** — The app reads the original mAs from `Exposure` or `XRayTubeCurrent × ExposureTime`, so you can specify the target as "1/2 dose" or "20 mAs". It reads this per slice, so tube current modulation is supported.
- **Differential noise insertion** — It takes into account the noise the original image already has, and adds only the difference to the target dose.
- **Noise calibration** — The photon count of the simulation is determined automatically from the noise SD in uniform regions (ROIs) of the original image.
- **Preserves resolution and CT values** — Only the noise component is reconstructed and added to the original image, so the image does not blur and CT values do not shift.
- **GPU / CPU** — Runs fast with CUDA if you have an NVIDIA GPU, and on the CPU otherwise.
- **DICOM output** — Inherits the original header, regenerates UIDs, and updates the acquisition-condition tags (mA, mAs, CTDIvol). Processing conditions are saved as JSON.

## Installation

Python 3.10 or later is required.

```bash
pip install git+https://github.com/kawawwww/CT_lowdose_simulator.git
```

To install from source for development:

```bash
git clone https://github.com/kawawwww/CT_lowdose_simulator.git
cd CT_lowdose_simulator
pip install -e ".[test]"
```

[ASTRA Toolbox](https://astra-toolbox.com/) (the PyPI build bundles the CUDA runtime) and PySide6 are also installed automatically. An NVIDIA driver is required to use the GPU.

## Usage (GUI)

```bash
ctlowdose-gui
```

On Windows, the following command creates a desktop shortcut with an icon.

```bash
python -m ctlowdose --create-shortcut
```

1. Set the **input folder** to the DICOM folder of a CT series. The acquisition conditions (mAs, kVp, reconstruction kernel, etc.) are displayed.
2. Specify the **target dose** as a "dose ratio" (e.g. 0.5 = half dose) or a "target mAs".
3. **Noise calibration**: **left-click uniform regions** on the image, such as liver parenchyma, muscle, or the aorta, to place ROIs (right-click to delete), then press "Run calibration".
4. Check the result for the displayed slice with **Preview**. The ROI list shows the mean ± SD of the original and simulated images.
5. Specify the **output folder** and press "Process all and save".

## Usage (command line)

```bash
# Half dose. Calibrate with two ROIs on slice 48, then process
ctlowdose INPUT_DIR OUTPUT_DIR --ratio 0.5 --calibrate-roi 48:280:115:18 --calibrate-roi 48:380:222:10

# Target 20 mAs, with the calibrated photon count given directly
ctlowdose INPUT_DIR OUTPUT_DIR --target-mAs 20 --photons-per-mAs 9800
```

An ROI is `slice:row:column:radius` (slice numbers start at 0, in slice-position order). Run `ctlowdose --help` to see all options.

## Theoretical background

The overall flow of processing is as follows.

```
original image (HU) → μ → forward projection (line integral p) → transmittance T → add noise to photon counts → log transform
          → FBP of the noise component only → add to the original image → low-dose image (HU)
```

### 1. CT values and linear attenuation coefficients

CT values are defined relative to the linear attenuation coefficient of water, $`\mu_w`$.

```math
\mathrm{HU} = 1000 \cdot \frac{\mu - \mu_w}{\mu_w}
\quad\Longleftrightarrow\quad
\mu = \mu_w \left( 1 + \frac{\mathrm{HU}}{1000} \right)
```

#### Tube voltage and $`\mu_w`$

Because $`\mu_w`$ depends on the X-ray energy, it is determined automatically from the tube voltage in DICOM (the `KVP` tag).
Real X-rays have a continuous spectrum, but this software approximates them as monochromatic X-rays and uses the attenuation coefficient of water at their **effective energy** $`E_{\mathrm{eff}}`$.

1. Tube voltage → effective energy: linear interpolation of typical values for common CT scanners (including added filtration and bow-tie filter)
2. Effective energy → $`\mu_w`$: log-log interpolation of the NIST XCOM mass attenuation coefficients of water (40, 50, 60, 80, 100 keV) (water has $`\rho = 1`$ g/cm³, so this equals $`\mu/\rho`$)

| Tube voltage | 70 kVp | 80 kVp | 100 kVp | 120 kVp | 140 kVp | 150 kVp |
|---|---|---|---|---|---|---|
| $`E_{\mathrm{eff}}`$ [keV] | 46 | 50 | 56 | 63 | 70 | 74 |
| $`\mu_w`$ [cm⁻¹] | 0.242 | 0.227 | 0.214 | 0.202 | 0.194 | 0.190 |

If there is no `KVP` tag, 120 kVp is assumed. You can also enter it manually in the advanced settings of the GUI or with `--mu-water` on the command line.
The effective energy is an approximation that varies with filtration and object thickness (beam hardening), but the calibration described later keeps the influence of an error in $`\mu_w`$ small (see "8. Sensitivity to μ_w").

By definition, the CT value of air is −1000 HU ($`\mu \approx 0`$), but real images also contain values below −1000 (noise in air, storage down to −1024 on some scanners, padding values outside the field of view such as −2000 / −3024).
Converting these as they are would give a physically impossible negative $`\mu`$, so **only when computing the forward projection**, values below −1000 HU are replaced with −1000 HU ($`\mu = 0`$).
Because the noise-image addition method builds the output from the original image, the original pixel values (including those below −1000) are preserved as they are.

### 2. Projection and the Beer–Lambert law

When X-rays with $`I_0`$ incident photons pass along a path $`L`$, the expected number of detected photons is

```math
\lambda = I_0 \exp\!\left( -\int_L \mu(\mathbf{x})\, d\ell \right) = I_0\, T,
\qquad
p = -\ln T = \int_L \mu\, d\ell
```

Discretizing the image with pixel size $`\Delta x`$ (`PixelSpacing`), the line integral for detector bin $`j`$ is

```math
p_j = \Delta x \sum_i a_{ji}\, \mu_i
```

($`a_{ji}`$ is the system matrix. 2D parallel beam, with `num_angles` equally spaced directions over $`0 \le \theta < \pi`$.)
Multiplying by $`\Delta x`$ gives a transmittance $`T`$ that reflects the actual thickness of the object.

### 3. Photon statistics and noise in the projection values

The detected photon count $`N`$ follows a Poisson distribution, with electronic noise $`e \sim \mathcal{N}(0, \sigma_e^2)`$ added.

```math
N \sim \mathrm{Poisson}(\lambda) + e,
\qquad
\hat{p} = \ln \frac{I_0}{N}
```

By the delta method ($`d\hat{p}/dN = -1/N`$), the variance of the log-transformed projection value is

```math
\mathrm{Var}[\hat{p}] \approx \frac{\mathrm{Var}[N]}{\lambda^2}
= \frac{\lambda + \sigma_e^2}{\lambda^2}
\approx \frac{1}{I_0\, T}
```

(when quantum noise dominates). **Paths with small transmittance $`T`$ (thick parts of the body, paths through bone) have larger noise in the projection values.** This is the cause of the spatial non-uniformity of CT noise and of streak artifacts.

### 4. Dose and incident photon count

At the same tube voltage, the incident photon count is proportional to the tube current–time product (mAs).

```math
I_0 = k \cdot \mathrm{mAs}
```

$`k`$ is `photons_per_mAs` in the code. If $`a`$ is the ratio of the target dose to the mAs of the original image (obtained from DICOM), then

```math
I_{\mathrm{ref}} = k \cdot \mathrm{mAs}_{\mathrm{orig}},
\qquad
I_{\mathrm{low}} = a\, I_{\mathrm{ref}}
\qquad (0 < a \le 1)
```

### 5. Differential noise insertion

The original image already contains noise corresponding to the acquisition dose (variance $`1/(I_{\mathrm{ref}}T)`$).
The variance required at the low dose is $`1/(a I_{\mathrm{ref}}T)`$, so **the variance to add is only the difference**.

```math
\Delta\mathrm{Var}[\hat{p}]
= \frac{1}{a\, I_{\mathrm{ref}} T} - \frac{1}{I_{\mathrm{ref}} T}
= \frac{1-a}{a\, I_{\mathrm{ref}} T}
```

To realize this in the count domain, the detected photon count at the low dose is generated as follows ($`z \sim \mathcal{N}(0,1)`$).

```math
\tilde{N} = a\,\lambda_{\mathrm{ref}} + \sqrt{a(1-a)\,\lambda_{\mathrm{ref}}}\; z + e,
\qquad
\lambda_{\mathrm{ref}} = I_{\mathrm{ref}}\, T
```

The mean is $`a\lambda_{\mathrm{ref}}`$ and the variance is $`a(1-a)\lambda_{\mathrm{ref}}`$, so by the delta method

```math
\mathrm{Var}\!\left[ \ln \frac{a I_{\mathrm{ref}}}{\tilde{N}} \right]
\approx \frac{a(1-a)\,\lambda_{\mathrm{ref}}}{(a\,\lambda_{\mathrm{ref}})^2}
= \frac{1-a}{a\, I_{\mathrm{ref}} T}
```

which is exactly the difference in variance. It is independent of the noise in the original image, so the total becomes $`1/(aI_{\mathrm{ref}}T)`$, which is equivalent to the low dose.
This is a Gaussian approximation, assuming sufficiently large counts, of the idea of "creating low-dose data by binomial thinning of high-dose projection data" (Yu et al., 2012).
In extreme photon starvation where $`\tilde{N}`$ becomes 0 or below, a lower bound of `eps` (default 1 count) is applied.

If you turn off the option "subtract the noise of the original image", the original image is treated as noise-free and full noise is added with $`N \sim \mathrm{Poisson}(a I_{\mathrm{ref}} T) + e`$.

### 6. Propagation to the image domain (adding a noise image)

FBP is a linear operation $`\mathcal{R}^{-1}`$, so if the projection values are split into the true value and noise, the reconstruction can be split as well.

```math
\mathcal{R}^{-1}\!\left( p + \delta p \right) = \mathcal{R}^{-1} p + \mathcal{R}^{-1} \delta p
```

Therefore, **only the noise component $`\delta p`$ is reconstructed and added to the original image**.

```math
\mathrm{HU}_{\mathrm{low}}(\mathbf{x})
= \mathrm{HU}_{\mathrm{orig}}(\mathbf{x})
+ \frac{1000}{\mu_w} \left[ \mathcal{R}^{-1}
\left( \frac{\hat{p}_{\mathrm{low}} - p}{\Delta x} \right) \right]\!(\mathbf{x})
```

If the whole image is re-projected and reconstructed again, interpolation blurs the original image and also reduces its original noise (e.g. SD 22.9 → 15.2 HU).
The addition method avoids this degradation and keeps the resolution and CT values of the original image as they are (the re-projection method can be selected as an option).

The variance of each FBP pixel is a weighted sum of the variances of the projection values passing through that pixel, $`\sigma^2(\mathbf{x}) \approx \sum_j h_j(\mathbf{x})^2\, \mathrm{Var}[\hat{p}_j]`$.
Since all $`\mathrm{Var}[\hat{p}_j]`$ are multiplied by $`(1-a)/a`$, the variance of the added noise is multiplied by the same factor, and together with the original noise

```math
\sigma_{\mathrm{low}}^2(\mathbf{x}) = \sigma_{\mathrm{orig}}^2(\mathbf{x}) + \frac{1-a}{a}\,\sigma_{\mathrm{orig}}^2(\mathbf{x})
= \frac{\sigma_{\mathrm{orig}}^2(\mathbf{x})}{a}
\qquad\Longrightarrow\qquad
\sigma_{\mathrm{low}} = \frac{\sigma_{\mathrm{orig}}}{\sqrt{a}}
```

holds (at half dose the SD is √2 times larger). This holds, however, only when $`k`$ has been determined correctly by the calibration in the next section.

### 7. Noise calibration

The geometry of this software (2D parallel beam, detector pitch, monochromatic X-rays, Ram-Lak filter) differs from real scanners, so $`k`$ is not the photon count of a real scanner but an **effective value** that absorbs those differences. $`k`$ is therefore determined from the image.

The condition is that **when full noise at the same dose as the original image ($`a=1`$) is generated, the SD on that image matches the SD of the original image**.
Averaging the variances over ROIs $`m = 1,\dots,M`$,

```math
\sigma_{\mathrm{orig}}^2 = \frac{1}{M}\sum_{m} \mathrm{Var}_m\!\left[\mathrm{HU}_{\mathrm{orig}}\right],
\qquad
\sigma_{\mathrm{sim}}^2(k) = \frac{1}{M}\sum_{m} \mathrm{Var}_m\!\left[ \frac{1000}{\mu_w}\,\mathcal{R}^{-1} \delta p_{a=1}(k) \right]
```

When quantum noise dominates, $`\sigma_{\mathrm{sim}}^2 \propto 1/k`$, so $`k`$ is updated with

```math
k_{n+1} = k_n \left( \frac{\sigma_{\mathrm{sim}}(k_n)}{\sigma_{\mathrm{orig}}} \right)^{2}
```

With electronic noise this is not strictly proportional, so the iteration continues until $`|\sigma_{\mathrm{sim}}/\sigma_{\mathrm{orig}} - 1| < 2\%`$ (it usually converges in 2–3 iterations). $`\sigma_{\mathrm{sim}}`$ is the average over 4 noise realizations.

**Why ROIs should be placed in uniform regions**: the variance within an ROI is $`\mathrm{Var}_m = \sigma_{\mathrm{noise}}^2 + \sigma_{\mathrm{anatomy}}^2`$, so if vessels or boundaries are included, $`\sigma_{\mathrm{orig}}`$ is overestimated. $`k`$ is then underestimated, and the added noise becomes too large.
Differences in noise by position in the body (larger toward the center) are reproduced by the model itself, but the bow-tie filter of real scanners is not modeled, so averaging ROIs near the center and near the periphery reduces bias.

### 8. Sensitivity to μ_w

When $`\mu_w`$ changes, the transmittance $`T`$ changes, and so does the projection noise $`1/(I_0T)`$.
However, most of this change is absorbed by $`k`$, which is determined by calibration (larger $`\mu_w`$ → smaller $`T`$ → larger $`k`$ is needed for the same image noise).
What remains of the influence of $`\mu_w`$ is only the difference in the **spatial distribution** of noise due to path thickness (how $`\exp(\mu L)`$ acts).

The table compares the SD [HU] of the noise added at 1/4 dose after calibrating with different $`\mu_w`$ on CHAOS case 1.

| $`\mu_w`$ [cm⁻¹] | Equivalent tube voltage | $`k`$ after calibration | Liver (deep) | Liver (anterior) | Muscle (right) | Muscle (left) | Deep/anterior |
|---|---|---|---|---|---|---|---|
| 0.180 | above 150 kVp | 6,663 | 46.0 | 40.8 | 36.8 | 37.9 | 1.13 |
| 0.200 | about 125 kVp | 10,491 | 45.7 | 40.1 | 35.3 | 36.9 | 1.14 |
| 0.227 | 80 kVp | 17,178 | 49.4 | 42.8 | 36.3 | 38.8 | 1.15 |

$`k`$ changes by a factor of 2.6, but the difference in the SD of the added noise is a few percent, and the spatial distribution (the deep/anterior ratio) is almost the same.
The influence of an error in the estimated effective energy (about ±5 keV) on the result is therefore small.

### 9. Validation example

Results after calibrating with 4 ROIs in liver parenchyma and paraspinal muscle on CHAOS dataset case 1 (140 mAs, 120 kVp).

| Dose ratio $`a`$ | Simulated mAs | ROI SD (measured) | Theoretical $`\sigma_{\mathrm{orig}}/\sqrt{a}`$ |
|---|---|---|---|
| 1 | 140 | 22.9 HU | — |
| 0.5 | 70 | 32.8 HU | 32.4 HU |
| 0.25 | 35 | 44.3 HU | 45.9 HU |

The change in mean CT value was 0.03 HU.

## Validation with a real phantom

Using phantom images acquired with only the tube current changed, I compared **low-dose images simulated from the high-dose real images** with **images actually acquired at the low dose**.

### Method

| Item | Conditions |
|---|---|
| Scanner | Canon Aquilion ONE, 120 kVp, helical (pitch 0.813), acquisition time 0.75 s |
| Dose | High dose 400 mA (300 mAs, CTDIvol 34.0 mGy) / low dose 100 mA (75 mAs, CTDIvol 8.5 mGy) → **dose ratio 1/4** |
| Reconstruction | **FBP** (no AIDR or AiCE), kernel FC03, slice thickness 0.5 mm, FOV 500 mm (0.976 mm/pixel) |
| Phantom | 33 cm diameter water phantom (5 inserts: equivalent to −990, −100, +100, +130, +320 HU) |
| Analysis range | 141 slices in which the inserts are constant along z |
| Simulation | Calibrated with 7 ROIs in the water region of the 400 mA image (`photons_per_mAs` = 3442, converged in 2 iterations), simulated at a dose ratio of 0.25 |

Noise was evaluated as "each slice minus the mean image over all slices", removing structures that are constant along z (inserts, cupping, rings).
The NPS was obtained from a 96×96-pixel region near the center that contains only water. Script for reproduction: [`tools/validate_phantom.py`](tools/validate_phantom.py) (`pip install ".[validate]"` installs the required scipy)

```bash
python tools/validate_phantom.py PHANTOM_DIR --first 80 --last 220 --out docs --prefix validation_fbp
```

### Results (FBP)

![FBP phantom images](docs/validation_fbp_images.png)
![FBP phantom noise](docs/validation_fbp_noise.png)

| | Real 300 mAs | **Simulated 75 mAs** | **Real 75 mAs** | Simulated / real |
|---|---|---|---|---|
| CT value of water | −0.3 HU | −0.1 HU | 1.6 HU | — |
| Noise SD (all ROIs) | 26.0 HU | **53.9 HU** | **57.8 HU** | 0.93 |
| Noise SD (inner, r < 0.35R) | 27.6 HU | 58.6 HU | 61.7 HU | 0.95 |
| Noise SD (outer, r ≈ 0.65R) | 23.7 HU | 47.1 HU | 52.3 HU | 0.90 |
| SD ratio (low dose / high dose) | — | 2.07 | 2.22 | theory 2.00 |
| Mean frequency of NPS | 0.268 /mm | 0.283 /mm | 0.274 /mm | — |

| CT value of inserts | Real 300 mAs | Simulated 75 mAs | Real 75 mAs |
|---|---|---|---|
| Air | −989 | −990 | −996 |
| Fat equivalent | −100 | −100 | −100 |
| Soft tissue equivalent 1 | 101 | 102 | 104 |
| Soft tissue equivalent 2 | 132 | 133 | 137 |
| Bone equivalent | 322 | 323 | 330 |

- **Noise level**: the SD of the simulated image was 93% of the real one (95% near the center, 90% at the periphery).
- **Noise texture**: the shape of the normalized NPS (right figure) matched closely, and the difference in mean frequency was 0.01 /mm. The simulated image has slightly more high-frequency content above 0.4 /mm.
- **CT values**: the simulated image keeps the CT values of the original image, including the inserts (difference ≤ 1 HU). In the real low-dose image, CT values of high-attenuation inserts rise slightly (+8 HU for the bone equivalent), probably due to photon starvation at low dose and beam-hardening correction, which this software does not reproduce.
- **Causes of the differences**:
  - The SD ratio of the real images (2.22) is larger than the theoretical value for quantum noise alone (2.00), which suggests that components not proportional to the photon count, such as electronic noise, contribute more at low dose. The default electronic noise (`sigma_readout` = 5 counts) does not reproduce this sufficiently.
  - The simulated image tends to have less noise toward the periphery than the real image. The bow-tie filter of the real scanner lowers the dose at the periphery, which makes the peripheral noise relatively larger, but this software does not model the bow-tie filter.

### Reference: images from deep learning reconstruction (AiCE) cannot be reproduced

I also compared images from the same scanner reconstructed with AiCE (Body Mild, BODY_SHARP, 1 mm) (41 cm diameter water phantom, 200 mAs → 100 mAs).

![AiCE phantom images](docs/validation_aice_images.png)
![AiCE phantom noise](docs/validation_aice_noise.png)

| | Real 200 mAs | Simulated 100 mAs | Real 100 mAs |
|---|---|---|---|
| Noise SD (center) | 17.4 HU | 28.0 HU | **13.9 HU** |
| SD ratio (low dose / high dose) | — | 1.61 | **0.80** |
| Mean frequency of NPS | 0.186 /mm | 0.233 /mm | 0.145 /mm |

In the real AiCE images, **the SD actually decreased when the dose was halved**, and the NPS shifted toward lower frequencies (because the strength of the denoising changes with the input noise).
This software simulates quantum noise in the projection data up to FBP reconstruction, and cannot reproduce such nonlinear reconstruction processing.
**Do not use it with images from deep learning reconstruction or iterative reconstruction; use FBP images as input.**

## Output

- DICOM files with the same names as the originals (int16, RescaleSlope=1, RescaleIntercept=0, Explicit VR Little Endian)
  - `SeriesInstanceUID` / `SOPInstanceUID` are newly issued
  - `XRayTubeCurrent`, `Exposure`, `CTDIvol`, etc. are updated according to the dose ratio
  - `ImageType` is changed to `DERIVED\SECONDARY`, and `SeriesDescription` to something like `Simulated low dose x0.5`
- `ctlowdose_params.json` — software version, calculation method, all parameters, and mAs for each slice

## Limitations

- **What can be simulated is dose reduction by lowering mAs at the same tube voltage.** Lowering the tube voltage (e.g. 120 → 80 kVp) changes not only the noise but also the CT values and contrast of iodine contrast media and bone, so it is out of scope for this software.
- It is a 2D parallel-beam, monochromatic (effective energy) model. Continuous spectrum, beam hardening, bow-tie filter, helical interpolation, and automatic exposure control behavior are not simulated.
- The noise SD is matched by calibration, but the noise texture (NPS) does not match the reconstruction kernel of the original image.
- It cannot be used with images from iterative reconstruction (AIDR, ASiR, iDose, etc.) or deep learning reconstruction (AiCE, TrueFidelity, etc.) (see "Validation with a real phantom"). Use FBP images as input.
- In the real-phantom validation, the noise SD of the simulated image was about 93% of the real one (about 90% at the periphery), probably because the effects of electronic noise and the bow-tie filter are not modeled sufficiently.
- If you change the advanced settings (number of projections, detector pitch, electronic noise, μ of water, calculation method), redo the calibration. Calibration values differ slightly between GPU and CPU because the reconstruction implementations differ.

## Disclaimer

This software is for research and educational purposes. **Do not use it for clinical diagnosis.**
When handling patient data, anonymize and manage it according to the rules of your institution (`*.dcm` is excluded in `.gitignore`).

## Citation

If you use this software in research, please cite it as follows. You can also copy APA / BibTeX formats from **Cite this repository** on the right side of the GitHub repository page ([`CITATION.cff`](CITATION.cff)).

> Kawaguchi, R. (2026). *CT Low-Dose Simulator* (Version 0.1.0) [Computer software]. https://github.com/kawawwww/CT_lowdose_simulator

```bibtex
@software{kawaguchi_ct_lowdose_simulator,
  author  = {Kawaguchi, Ren},
  title   = {{CT Low-Dose Simulator}},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/kawawwww/CT_lowdose_simulator}
}
```

## References

- W. van Aarle et al., "Fast and flexible X-ray tomography using the ASTRA toolbox," *Optics Express* 24(22), 2016.
- L. Yu et al., "Development and validation of a practical lower-dose-simulation tool for optimizing CT scan protocols," *Journal of Computer Assisted Tomography* 36(4), 2012.

The screenshot (`docs/screenshot.png`) uses CT images from the [CHAOS challenge](https://chaos.grand-challenge.org/) dataset (A. E. Kavur et al., [doi:10.5281/zenodo.3362844](https://doi.org/10.5281/zenodo.3362844)).
This image has ROI overlays and simulated noise from this software added, and is provided under the same [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license as the original data.

## License

The source code is under the [MIT License](LICENSE). However, `docs/screenshot.png` is under CC BY-NC-SA 4.0 as described above. The dependency ASTRA Toolbox is under GPLv3.
