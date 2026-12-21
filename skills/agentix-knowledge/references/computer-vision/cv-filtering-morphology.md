---
{
  "id": "cv-filtering-morphology",
  "title": "Image filtering, edge detection and morphological operations",
  "domain": "computer-vision",
  "subdomain": "Image processing foundations",
  "tags": [
    "image-filtering",
    "convolution-kernels",
    "edge-detection",
    "morphology",
    "sobel"
  ],
  "aliases": [
    "Gaussian blur",
    "Canny edge detection",
    "erosion dilation",
    "opening closing"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "cv-image-foundations",
    "dl-convolution"
  ],
  "related_entries": [
    "cv-image-foundations",
    "dl-convolution",
    "cv-augmentation-geometry"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual",
      "url": "https://docs.scipy.org/doc/scipy/reference/ndimage.html",
      "version": "1.18.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Spatial convolution/correlation, Gaussian/median filters, Sobel gradient operators, and binary morphological erosion/dilation/opening/closing."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0; synthetic local image arrays."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative SciPy ndimage filtering, Sobel gradient and morphological opening/closing assertions executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Image filtering, edge detection and morphological operations

## Summary

Use linear spatial kernels for smoothing and gradient edge detection, non-linear rank filters for impulse noise, and mathematical morphology to clean binary masks by structuring-element shape.

## Definition and mathematical foundations

For a 2D image \(I\) and kernel \(K\) of radius \((r_y, r_x)\), discrete 2D cross-correlation is \((I \star K)[y, x] = \sum_{u=-r_y}^{r_y}\sum_{v=-r_x}^{r_x} I[y+u, x+v] K[u, v]\), while convolution flips \(K\) in both axes. Gaussian smoothing uses a separable isotropic kernel \(G_\sigma(u, v) = \frac{1}{2\pi\sigma^2}\exp(-(u^2+v^2)/(2\sigma^2))\).

First-order edge detection estimates spatial gradients \(G_x = \partial I / \partial x\) and \(G_y = \partial I / \partial y\) (e.g., via \(3\times 3\) Sobel kernels), yielding edge magnitude \(M = \sqrt{G_x^2 + G_y^2}\) and orientation \(\theta = \operatorname{atan2}(G_y, G_x)\). Canny edge detection chains Gaussian smoothing, gradient magnitude/orientation, non-maximum suppression along \(\theta\), and dual-threshold hysteresis linking.

For binary foreground set \(A \subseteq \mathbb{Z}^2\) and structuring element \(B\):
- **Erosion:** \(A \ominus B = \{z \mid B_z \subseteq A\}\) (shrinks foreground, removes small speckles).
- **Dilation:** \(A \oplus B = \{z \mid \hat{B}_z \cap A \neq \emptyset\}\) (expands foreground, bridges small gaps).
- **Opening:** \(A \circ B = (A \ominus B) \oplus B\) (removes isolated noise while preserving main object size).
- **Closing:** \(A \bullet B = (A \oplus B) \ominus B\) (fills small interior holes).

## Mechanism and assumptions

- **Gaussian vs median vs bilateral:** Gaussian filters attenuate high-frequency Gaussian noise but blur edges. Median filters remove salt-and-pepper impulse noise while preserving step edges. Bilateral filters weight neighbors by both spatial distance and intensity similarity to smooth flat regions while retaining sharp edges.
- **Boundary handling:** Reflecting or nearest-edge padding avoids artificial dark borders that trigger spurious edge responses.
- **Morphology:** Assumes target noise/holes are smaller than the structuring element \(B\) while true foreground structures are larger.

## When to use and when not to use

- **Use** classical filtering and morphology for deterministic preprocessing, mask post-processing (removing stray mask pixels or filling holes), and classical defect/inspection pipelines.
- **Avoid** hand-crafted edge detectors as primary features for complex natural-scene recognition where learned CNN/ViT representations generalize far better.
- **Computational requirements:** Separable 1D-then-1D Gaussian filtering reduces complexity from \(O(HWk^2)\) to \(O(HWk)\).

## Implementation

Executable CPU example verifying Gaussian noise attenuation, Sobel edge peak localization, and morphological opening/closing on a noisy synthetic binary mask:

```python
import numpy as np
from scipy import ndimage

# Step edge image for Sobel gradient localization
step = np.zeros((16, 16), dtype=np.float64)
step[:, 8:] = 1.0
gx = ndimage.sobel(step, axis=1)
gy = ndimage.sobel(step, axis=0)
mag = np.hypot(gx, gy)
assert np.allclose(gy, 0.0)
assert mag[:, 7].mean() > 0 and mag[:, 8].mean() > 0
assert np.allclose(mag[:, :6], 0.0) and np.allclose(mag[:, 10:], 0.0)

# Salt-and-pepper impulse noise: median beats Gaussian at preserving exact plateau
clean = np.full((15, 15), 100.0)
noisy = clean.copy()
noisy[7, 7] = 255.0
med = ndimage.median_filter(noisy, size=3)
gauss = ndimage.gaussian_filter(noisy, sigma=1.0)
assert np.isclose(med[7, 7], 100.0)
assert abs(med[7, 7] - 100.0) < abs(gauss[7, 7] - 100.0)

# Morphological opening removes isolated speckle; closing fills 1-pixel hole
mask = np.zeros((15, 15), dtype=bool)
mask[4:11, 4:11] = True
mask[7, 7] = False  # interior hole
mask[1, 1] = True   # isolated foreground speckle
struct = np.ones((3, 3), dtype=bool)
opened = ndimage.binary_opening(mask, structure=struct)
cleaned = ndimage.binary_closing(opened, structure=struct)
assert not cleaned[1, 1]
assert cleaned[7, 7]
assert cleaned[4:11, 4:11].all()
```

## Best practices, common errors and troubleshooting

- **Unsigned gradient clipping:** Computing Sobel gradients in `uint8` clips negative derivatives to zero; always compute gradients in `float32`/`float64`.
- **Oversized structuring elements:** An excessively large morphological kernel merges nearby distinct objects during closing or erases thin objects during opening.
- **Unnormalized smoothing kernels:** Custom convolution kernels whose weights do not sum to 1 shift overall image brightness.

## Evaluation and validation

Verify kernel weight sums, check filter responses on synthetic step/impulse test patterns, and inspect precision/recall of binary masks before and after morphological post-processing.

## References

- [Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual](https://docs.scipy.org/doc/scipy/reference/ndimage.html) — 1.18.0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `cv-image-foundations`
- `dl-convolution`
- `cv-augmentation-geometry`
