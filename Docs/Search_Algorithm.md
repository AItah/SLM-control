# Donut Optimization Search Algorithm

This document explains how the fast search works, the data flow, and the cost metrics used during optimization.

---

## 1) High-Level Flow

1. **User selection**
   - Pick dark spot center (optionally refine).
   - Draw donut circle (or auto-create from radius).
2. **Optional single-frame analysis**
   - Compute masked crop inside the circle.
   - Plot angle lines + cross-section.
3. **Optimization run** (for each selected scan mode, in order: Shift -> Shape -> Astig -> Coma -> Spherical)
   - Optional parameter resets (see Multi-Mode).
   - Run fast search until convergence.
   - Update the Vortex Generator parameters.
4. **Logging + CSV**
   - Each evaluation logs parameters and cost.
   - CSV saved per scan in the project root.

---

## 2) Fast Search Algorithm (Directional Pattern Search)

### Starting point
- The search starts at the current Vortex Generator values.
- For Shift/Astig/Coma, the X/Y range and step are used to build a symmetric grid and the midpoint is chosen as the initial point.
- The fast search is **not** bounded by the X/Y ranges; they only seed the start.
- For Spherical, only one parameter is scanned (the Y parameter is fixed).
- For Shape, the starting alpha/beta/rotation come directly from the Vortex Generator (range fields are ignored).

### Direction set
- A **base angle** is computed from the donut circle center to the current dark spot.
- For Shift/Astig/Coma/Shape, directions are evenly spaced around that base angle:

$$
\theta_i = \theta_0 + \frac{2\pi i}{N}, \quad i = 0,1,\dots,N-1
$$

Where:
- $N$ is the "Angles" setting.
- $\theta_0$ is the dark-spot direction.

- For **Spherical**, the search uses only two directions: $0$ and $\pi$ (positive/negative along the single parameter).
- For **Shape**, two additional directions adjust rotation only: `rot+` and `rot-`.

### Step schedule
- Initial steps come from the UI (`X step`/`Y step` or `Alpha/Beta/Rotation step`).
- If no direction improves the cost, all steps are scaled down:

$$
\text{step} \leftarrow \frac{\text{step}}{\text{shrink\_factor}}
$$

- The minimum scale is set by:

$$
\text{min\_scale} = \min\left(1,\frac{\text{fast\_min\_step}}{\max(\text{steps})}\right)
$$

- A final pass runs at the minimum scale.

### Move rule
For each direction:
1. Evaluate one step.
2. If the cost improves, **keep moving in the same direction** until it stops improving.
3. If no direction improves, reduce step scale and try again.

---

## 3) Cost Functions

### A) Shift / Astig / Coma / Shape (donut symmetry)
The cost uses a masked crop inside the donut circle:

1. Sample radial profiles for multiple angles.
2. Normalize by the maximum intensity.
3. Compute radial variance across angles.
4. Add a center leakage penalty (inner ~10% of radius).

Equivalent to:

$$
\text{cost} = \sum_r \sigma_r + 10 \cdot \bar{I}_{\text{center}}
$$

Where $\sigma_r$ is the standard deviation across angles at radius $r$.

### B) Spherical (contrast ratio)
The spherical scan maximizes the contrast between the ring peak and the dark center:

$$
\text{ratio} = \frac{I_{\max}-I_{\text{noise}}}{I_{\text{dark}}-I_{\text{noise}}}
$$

The optimizer minimizes:

$$
\text{cost} = \frac{1}{\text{ratio}}
$$

Where:
- $I_{\max}$ = max intensity inside the cropped donut region.
- $I_{\text{dark}}$ = minimum intensity in a small patch around the dark spot.
- $I_{\text{noise}}$ = median of corner patches from the full frame.

If $I_{\max} - I_{\text{noise}} <= 0$, the cost is treated as infinity.

### C) Dark spot tracking
During every evaluation, the dark spot is refined using CV within a local ROI.
When a new dark center is found, it updates the running estimate and re-centers the circle used for scoring.

---

## 4) CSV Outputs

Each scan saves `donut_scan_YYYYMMDD_HHMMSS.csv` in the project root.

- **Shift/Astig/Coma/Spherical** columns:
  - param1, param2, cost, step_x, step_y
- **Shape** columns:
  - alpha, beta, rotation_deg, cost, step_alpha, step_beta, step_rot_deg

---

## 5) Multi-Mode Scans

Order:
1. Shift
2. Shape
3. Astigmatism
4. Coma
5. Spherical

Reset rules:
- If **Shift** is included: offsets + all Zernike values are reset to zero.
- If **Shift** is not included: Zernike values reset to zero; offsets are preserved.
- Shape parameters (alpha/beta/rotation) are not auto-reset.

---

## 6) Debug Outputs

The debug window can show:
- Masked circle crop.
- Angle lines (first line is the dark-spot direction).
- Cross-section along the first line.
- Debug text with center/radius, filter threshold, cost, dark-spot metrics, and spherical ratio details.

