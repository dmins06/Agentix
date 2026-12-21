---
{
  "id": "cv-image-foundations",
  "title": "Digital image representation, color spaces and thresholding",
  "domain": "computer-vision",
  "subdomain": "Image processing foundations",
  "tags": [
    "image-processing",
    "color-spaces",
    "normalization",
    "resizing",
    "thresholding",
    "histograms"
  ],
  "aliases": [
    "RGB BGR HSV",
    "image preprocessing",
    "image normalization",
    "Otsu thresholding"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "math-linear-maps",
    "stats-descriptive"
  ],
  "related_entries": [
    "math-linear-maps",
    "dl-tensors-autograd",
    "cv-filtering-morphology"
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
        "N-dimensional image array representation, spline interpolation resizing (zoom) and intensity operations."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Transforming images, videos, boxes and more — Torchvision 0.29 documentation",
      "url": "https://docs.pytorch.org/vision/stable/transforms.html",
      "version": "0.29 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Channel-first tensor conventions, dtype scaling and per-channel normalization semantics."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0; synthetic local image arrays; OpenCV/TorchVision not required for core array ops."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative NumPy/SciPy numerical example executed on CPU; OpenCV/TorchVision APIs noted conceptually without requiring installation.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Digital image representation, color spaces and thresholding

## Summary

Represent digital images as discrete multi-channel intensity arrays, convert color spaces deliberately, normalize pixel scales before modeling, and apply interpolation or histogram thresholding according to downstream task invariants.

## Definition and mathematical foundations

A discrete 2D multi-channel image is a tensor \(I \in \mathbb{R}^{H \times W \times C}\) (channel-last, HWC, common in NumPy/OpenCV) or \(I \in \mathbb{R}^{C \times H \times W}\) (channel-first, CHW, standard in PyTorch), where \(H\) is height, \(W\) is width, and \(C\) is channel count (\(C=1\) for grayscale, \(C=3\) for RGB/BGR/HSV). Standard 8-bit unsigned images store integers in \([0, 255]\).

Luminance grayscale conversion from linear/sRGB RGB uses weighted channel summation \(Y = 0.299 R + 0.587 G + 0.114 B\) (ITU-R BT.601 weights). Per-channel standardization maps pixel intensity \(x_c\) to \(\tilde{x}_c = (x_c / 255 - \mu_c) / \sigma_c\), where \(\mu_c\) and \(\sigma_c\) are training-set channel means and standard deviations.

For intensity histogram \(p(k)\) over bins \(k \in \{0, \dots, L-1\}\), Otsu's global threshold \(t^*\) maximizes between-class variance \(\sigma_B^2(t) = \omega_0(t)\omega_1(t)(\mu_0(t)-\mu_1(t))^2\), where \(\omega_0(t) = \sum_{k \le t} p(k)\) and \(\mu_0(t), \mu_1(t)\) are class means.

## Mechanism and assumptions

- **Color spaces:** RGB and BGR differ only by channel order (OpenCV loads BGR by default; PIL/Matplotlib/PyTorch expect RGB). HSV separates chromaticity (Hue, Saturation) from illumination intensity (Value), aiding color-based segmentation under lighting shifts.
- **Resizing and interpolation:** Nearest-neighbor preserves discrete class labels (essential for segmentation masks). Bilinear and bicubic interpolation produce smoother intensity images; anti-aliasing (low-pass filtering) avoids aliasing artifacts when downsampling.
- **Thresholding:** Global thresholding assumes bimodal intensity separation and uniform illumination; uneven lighting requires adaptive local thresholding.

## When to use and when not to use

- **Use** HSV when isolating hue ranges under moderate brightness changes; **avoid** HSV when exact linear photometric fidelity is needed.
- **Use** nearest-neighbor interpolation for discrete label masks and bilinear/bicubic for continuous images.
- **Computational requirements:** Pixel-wise operations and histograms are \(O(HWC)\) and memory-bandwidth bound; keep batch resizing in uint8 before float32 conversion to reduce memory pressure on 4GB VRAM systems.

## Implementation

Executable CPU example verifying RGB-to-grayscale luminance, channel-last to channel-first normalization, spline resizing, and Otsu thresholding on a bimodal synthetic image:

```python
import numpy as np
from scipy import ndimage

# Synthetic 32x32 RGB image: dark background (40) and bright square (210)
img = np.full((32, 32, 3), 40, dtype=np.uint8)
img[8:24, 8:24] = [210, 180, 150]

# BGR <-> RGB swap and BT.601 grayscale
bgr = img[..., ::-1]
assert np.array_equal(bgr[..., ::-1], img)
gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
assert np.isclose(gray[12, 12], 0.299 * 210 + 0.587 * 180 + 0.114 * 150)

# HWC uint8 -> CHW float32 standardized
chw = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
norm = (chw - mean) / std
assert norm.shape == (3, 32, 32) and np.isfinite(norm).all()

# Resizing: nearest (order=0) for binary mask, bilinear (order=1) for image
mask = (gray > 100).astype(np.uint8)
mask_small = ndimage.zoom(mask, 0.5, order=0)
assert set(np.unique(mask_small)).issubset({0, 1})
gray_small = ndimage.zoom(gray, 0.5, order=1)
assert gray_small.shape == (16, 16)

# Otsu global threshold on bimodal grayscale image
hist, _ = np.histogram(gray.astype(np.uint8), bins=256, range=(0, 256))
p = hist / hist.sum()
omega = np.cumsum(p)
mu = np.cumsum(p * np.arange(256))
mu_t = mu[-1]
denom = omega * (1.0 - omega)
sigma_b2 = np.divide((mu_t * omega - mu) ** 2, denom, out=np.zeros_like(denom), where=denom > 0)
t_otsu = int(np.argmax(sigma_b2))
assert 40 <= t_otsu < 185
assert np.array_equal((gray > t_otsu).astype(np.uint8), mask)
```

## Best practices, common errors and troubleshooting

- **BGR/RGB mismatch:** Feeding OpenCV BGR arrays directly into RGB-pretrained models silently degrades accuracy without raising shape errors; convert explicitly at I/O boundaries.
- **Integer overflow/wrap-around:** Performing arithmetic on `uint8` wraps modulo 256 (e.g., `uint8(200) + uint8(100) == 44`); cast to `float32` before arithmetic.
- **Mask corruption:** Resizing segmentation masks with bilinear interpolation creates invalid intermediate class IDs.
- **Normalization drift:** Always use the exact normalization mean/std and `[0, 1]` vs `[0, 255]` scale expected by pretrained weights.

## Evaluation and validation

Verify shape (`HWC` vs `CHW`), dtype, min/max intensity range, and channel ordering on a sample batch before training. Inspect histogram and binary mask overlays when using thresholding.

## References

- [Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual](https://docs.scipy.org/doc/scipy/reference/ndimage.html) — 1.18.0 documentation; accessed 2026-12-21.
- [Transforming images, videos, boxes and more — Torchvision 0.29 documentation](https://docs.pytorch.org/vision/stable/transforms.html) — 0.29 documentation; accessed 2026-12-21.

## Related knowledge entries

- `math-linear-maps`
- `dl-tensors-autograd`
- `cv-filtering-morphology`
