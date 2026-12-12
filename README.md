# Code for "Revisiting 3-3-1 self-interacting scalar dark matter: Higgs-portal exclusion and neutron-star tidal limits"

This repository reproduces every number, table and figure of the paper (N. Q. Lan et al., submitted to Eur. Phys. J. C).

## Requirements

Python 3.9 or later with numpy, scipy, pandas and matplotlib:

```
pip install -r requirements.txt
```

## Contents

| Path | What it is |
|---|---|
| `src/eos_nuclear.py` | Piecewise-polytrope nuclear EOSs SLy, APR4, MPA1, H4 (Read et al. 2009, PRD 79, 124032) |
| `src/twofluid.py` | Two-fluid (gravity-only) TOV equations with the tidal Love number k2 and Λ; condensate EOS of Colpi, Shapiro & Wasserman (1986); conversions A(m, σ/m) and A for the 3-3-1 scalar |
| `src/scan_lib.py` | Root-finding of the central DM pressure for a target DM fraction |
| `src/dark_boltzmann.py` | Dark-sector Boltzmann equations: freeze-in from h → ss, dark kinetic equilibrium, 4 → 2 cannibal freeze-out |
| `scripts/` | One script per result (below) |
| `data/` | The paper's own results, so that the tables and figures can be remade without rerunning the scan |
| `output/` | Where the scripts write their results |

## Scripts and the results they reproduce

Run from the repository's top folder, e.g. `python scripts/02_particle_physics.py`.

| Script | Paper | Runtime (2 cores) |
|---|---|---|
| `01_nuclear_eos_check.py` | Validation of the four nuclear EOSs (Sec. 3.3) | ~1 min |
| `02_particle_physics.py` | σ/m and the mass range (Sec. 2.2); invisible Higgs width, κ < 0.039, gauge-sector check κ_V ⇒ v < 59 GeV (Sec. 2.3); free streaming (Sec. 2.4) | seconds |
| `03_portal_identity_check.py` | Exact portal identity g_hss = m² O_η/(2v): 600-eigenstate check (Eq. 4, Appendix A); 2006 benchmark spectrum | ~1 min |
| `04_relic_portal.py` | Portal needed for Ω h² = 0.12, g₃ ≈ 4×10⁻⁹ GeV, robustness to ⟨σv³⟩ × 16^±1 (Sec. 2.4) | a few min |
| `05_ns_scan.py` | Two-fluid scan over EOS, A, central density and DM fraction (Sec. 3); `--benchmark` gives the 3-3-1 M–R curves | 1–2 h per EOS; `--quick` ~1 min |
| `06_tidal_limits.py` | Binary Λ̃ for GW170817 and the fitted limit f_max(m, σ/m) for SLy, APR4, MPA1 (Eq. fmax); f_max at the 3-3-1 benchmark | seconds |
| `07_figures.py` | Figures 1–3 (`mr_curves.png`, `lambda_m.png`, `allowed_region.png`) | seconds |

Scripts 06 and 07 use the paper's scan in `data/` by default; add `--own` to use your own run of script 05
(`python scripts/05_ns_scan.py --eos SLy APR4 MPA1` and `python scripts/05_ns_scan.py --benchmark`).

## Reproducibility

Rerunning script 05 reproduces the stored scan to within the root-finding tolerance: masses agree to
better than 10⁻⁴ and Λ to about 2% (Λ rises steeply with the DM fraction), which changes f_max by much less
than its EOS spread.

## Conventions

- Real scalar s with V ⊃ λ_s s⁴/4!; for the 3-3-1 model λ_s = 6λ₁.
- Self-scattering σ = λ_s²/(128π m²) (identical particles), i.e. σ = 9λ₁²/(32π m²).
- Condensate EOS P = A(√(1 + ε/3A) − 1)² with A = m⁴/(9λ_C), λ_C = λ_s/4, so A = 4m⁴/(9λ_s) = 2m⁴/(27λ₁).
- TOV equations in geometric units (G = c = 1), lengths in km, densities in km⁻² internally;
  the scan's inputs and outputs use g/cm³, km and M_☉.
- k2 is evaluated in 60-digit decimal arithmetic, because the closed-form expression cancels
  catastrophically at the small compactness of dilute halos.

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## License

To be chosen by the authors before release (for example MIT or BSD-3-Clause).
