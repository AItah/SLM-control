# Vortex Mask Generation (Implementation Flow)

This document describes how the **vortex mask is generated in software**, how each term contributes to the phase, and how the SLM mask is constructed.

---

## 1) Coordinate System

The SLM grid is converted to physical coordinates:

$$
x = (i - x_0)\,\Delta x, \quad y = (j - y_0)\,\Delta y
$$

Where:
- $\Delta x, \Delta y$ are pixel pitches (meters).
- $(x_0, y_0)$ is the chosen center.

---

## 2) Vortex Phase (Offsets + Shape Parameters)

The vortex phase is built from a shifted, rotated, and scaled coordinate system.

### Offsets
Offsets shift the vortex center:

$$
x' = x - x_{\text{offset}}, \quad y' = y - y_{\text{offset}}
$$

### Axis rotation
A rotation aligns the axes used for shape correction:

$$
\begin{aligned}
 x_{\text{rot}} &= x'\cos\phi + y'\sin\phi \\ 
 y_{\text{rot}} &= -x'\sin\phi + y'\cos\phi
\end{aligned}
$$

### Anamorphic scaling (alpha/beta)
The angular coordinate is computed with separate X/Y scaling:

$$
\theta = \tan^{-1}\!\left(\frac{\beta\,y_{\text{rot}}}{\alpha\,x_{\text{rot}}}\right)
$$

Where $\alpha$ and $\beta$ are unitless scale factors.

### Phase offset
A phase offset shifts the branch cut location:

$$
\theta' = \theta - \theta_{\text{offset}}
$$

### Final vortex phase

$$
\phi_{\text{vortex}} = \ell\,\theta'
$$

Notes:
- $\phi$ (axis rotation) and $\theta_{\text{offset}}$ are in degrees in the UI.
- The phase offset does not change the intensity profile; it only shifts the phase seam.

---

## 3) Steering (Fork Grating / Tilt)

Steering adds a linear phase:

$$
\phi_{\text{steer}}(x,y) = k_x x + k_y y
$$

This can be represented as:
- **Angle mode**: derived from target angles.
- **Shift mode**: derived from target shifts.

The steering term is added to the vortex phase:

$$
\phi = \phi_{\text{vortex}} + \phi_{\text{steer}}
$$

---

## 4) Aperture

An optional circular aperture clips the mask:

$$
M(r) =
 \begin{cases}
 1, & r \le R \\
 0, & r > R
 \end{cases}
$$

The final mask becomes:

$$
E(r,\theta) \leftarrow e^{i\phi(r,\theta)} \cdot M(r)
$$

---

## 5) Zernike Corrections

If enabled, Zernike phase corrections are added:

$$
\phi \leftarrow \phi + \sum c_n Z_n(r,\theta)
$$

Where $c_n$ are the astigmatism, coma, and spherical coefficients.

---

## 6) Final SLM Encoding

The phase is mapped to the SLM integer range:

$$
\text{SLM\_value} = \text{round}\!\left(\frac{\phi \bmod 2\pi}{2\pi}\cdot c_{2\pi}\right)
$$

Where $c_{2\pi}$ is the **c2pi2unit** scaling parameter.

---

## 7) Calibration Mask (Optional)

If a calibration mask is provided, it is added to the generated mask modulo $c_{2\pi}$:

$$
\text{mask} \leftarrow (\text{mask} + \text{calib}) \bmod c_{2\pi}
$$

---

## 8) Suggested Images

- Phase accumulation diagram  
  `Docs/images/mask_phase_stack.png`
- Example of base vortex phase  
  `Docs/images/base_vortex_phase.png`
- Example of steering phase  
  `Docs/images/steering_phase.png`
- Aperture masking example  
  `Docs/images/aperture_mask.png`
