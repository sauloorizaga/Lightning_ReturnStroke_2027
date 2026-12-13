# Lightning_ReturnStroke_2027
Semi-analytical solution of the telegrapher's equations for lightning return-stroke currents: verification against TERS, GPU parameter maps of 40,000 cases, and a scaling law. MATLAB codes.
# Lightning_ReturnStroke_2027
Lightning Return-Stroke Currents from the Telegrapher's Equations:
A Semi-Analytical Framework for Verification, Parameter Mapping and Scaling

## Overview
For constant channel resistance, the telegrapher's equations of the lightning
channel reduce exactly to a damped wave equation. We solve it in closed form
(boundary lifting, sine-mode expansion, Laplace transform) and evaluate the
convolution exactly with a one-step recursion. The solution is verified against
the TERS finite-difference model, gives the attenuation length of the current
front, Lambda = 2 Z0 / R, and is used to map the channel-base current over
40,000 combinations of channel resistance and attachment time on a single GPU.

Background. This work began in 2022, when S. Orizaga first worked out the closed-form modal solution in handwritten notes. Those notes sat in a drawer for a few years until we picked them up again, rebuilt the derivation, and turned it into the framework presented here. This repository accompanies its verification against the TERS finite-difference model of da Silva et al. (2026, Reviews of Geophysics) and its use for large GPU parameter studies.

## Requirements
- MATLAB (all scripts)
- Parallel Computing Toolbox and an NVIDIA GPU (only for the parameter maps)

## Contents
* `benchmark_TERS_closed_form.m` — closed form vs TERS finite differences and the Bessel solution (validation figures and table)
* `Ig_maps_GPU.m` — channel-base current vs TERS, and the 40,000-case maps of peak current, rise time and fall time (CPU and GPU)
* `Ig_collapse_regimes.m` — collapse of the maps onto the dimensionless parameter theta, regimes and scaling law (uses `Ig_maps.mat`)
* `front_attenuation.m` — verification of the attenuation length Lambda = 2 Z0 / R

## Output: validation against TERS
Running **benchmark_TERS_closed_form.m** generates:

<img src="fig_valid_R1.png" width=400px> <img src="fig_valid_R10.png" width=400px>

## Output: channel-base current maps
Running **Ig_maps_GPU.m** generates:

<img src="fig_Ig.png" width=400px> <img src="fig_map_peak.png" width=400px>

## Output: collapse and scaling law
Running **Ig_collapse_regimes.m** (after Ig_maps_GPU.m) generates:

<img src="fig_collapse_peak.png" width=400px> <img src="fig_regimes.png" width=400px>

## Output: front attenuation
Running **front_attenuation.m** generates:

<img src="fig_attenuation.png" width=400px>

## Usage
```matlab
% Validation against TERS (N = 1600 modes, R = 0, 1, 3, 10 Ohm/m):
% run benchmark_TERS_closed_form.m

% Channel-base current maps (200 x 200 cases, N = 1600):
% run Ig_maps_GPU.m   (set useGPU / comment out the CPU block as needed)

% Collapse and scaling law: run Ig_maps_GPU.m first (it saves Ig_maps.mat),
% then run Ig_collapse_regimes.m

% Attenuation length: run front_attenuation.m
```

## Citation
If you use this code, please cite:
Orizaga, S., da Silva, C. L., Owusu, S., Kerr, B. (2027).
"Lightning Return-Stroke Currents from the Telegrapher's Equations:
A Semi-Analytical Framework for Verification, Parameter Mapping and Scaling"
Submitted for publication.
Code available at:
https://github.com/sauloorizaga/Lightning_ReturnStroke_2027

## Contact
We welcome questions, feedback, and potential collaboration
opportunities — feel free to reach out! <br>
**Saulo Orizaga** — saulo.orizaga@nmt.edu <br>
Associate Professor of Mathematics <br>
New Mexico Institute of Mining and Technology <br>
Socorro, NM 87801, USA.
