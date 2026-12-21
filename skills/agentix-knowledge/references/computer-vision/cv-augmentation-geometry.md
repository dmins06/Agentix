---
{
  "id": "cv-augmentation-geometry",
  "title": "Image augmentation, geometric transforms and camera geometry",
  "domain": "computer-vision",
  "subdomain": "Image processing foundations",
  "tags": [
    "image-augmentation",
    "geometric-transforms",
    "camera-geometry",
    "homography",
    "affine"
  ],
  "aliases": [
    "pinhole camera model",
    "affine transformation",
    "perspective transform",
    "data augmentation"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-linear-maps",
    "cv-image-foundations"
  ],
  "related_entries": [
    "math-linear-maps",
    "cv-image-foundations",
    "cv-detection-foundations"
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
      "title": "Transforming images, videos, boxes and more — Torchvision 0.29 documentation",
      "url": "https://docs.pytorch.org/vision/stable/transforms.html",
      "version": "0.29 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Joint transformation of images, bounding boxes and segmentation masks; geometric and photometric augmentation semantics."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual",
      "url": "https://docs.scipy.org/doc/scipy/reference/ndimage.html",
      "version": "1.18.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Affine transformations using inverse coordinate mapping and spline interpolation."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0; synthetic local coordinates and images."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative pinhole projection, affine warp and bounding-box horizontal-flip invariants executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Image augmentation, geometric transforms and camera geometry

## Summary

Apply label-preserving geometric and photometric augmentations consistently across images, boxes, and masks, and model 3D-to-2D image formation with the pinhole camera projection matrix.

## Definition and mathematical foundations

In homogeneous coordinates, a 2D affine transformation maps point \((x, y, 1)^T\) via \(A \in \mathbb{R}^{2 \times 3}\) (preserving parallelism: translation, rotation, scaling, shear), while a projective homography \(H \in \mathbb{R}^{3 \times 3}\) maps \(\tilde{p}' \sim H \tilde{p}\) (preserving straight lines under planar perspective change).

The pinhole camera model projects a 3D world point \(X_w \in \mathbb{R}^3\) to 2D pixel coordinates \((u, v)\) via:
\[
s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} R & t \end{bmatrix} \begin{bmatrix} X_w \\ 1 \end{bmatrix}, \quad
K = \begin{bmatrix} f_x & \gamma & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
\]
where \(K\) is the intrinsic matrix (focal lengths \(f_x, f_y\), principal point \((c_x, c_y)\), skew \(\gamma\)), \([R \mid t]\) is the extrinsic rigid transform from world to camera coordinates, and \(s = Z_c > 0\) is camera-frame depth.

## Mechanism and assumptions

- **Inverse mapping:** Image warping iterates over destination pixels and maps backward via \(A^{-1}\) into the source image, preventing holes that forward splatting would create.
- **Label invariance:** Augmentation assumes transformed samples remain valid instances of their labels. Horizontal flips preserve object class for animals/vehicles, but invert directional labels (e.g., left-turn signs, OCR text, left/right anatomy).
- **Joint target updates:** Spatial augmentations (crop, flip, rotation, scale) must transform bounding boxes, keypoints, and segmentation masks identically; photometric augmentations (brightness, contrast, color jitter) leave spatial targets unchanged.

## When to use and when not to use

- **Use** domain-appropriate augmentation during training to improve generalization and reduce overfitting on small/medium CV datasets.
- **Do not** apply random training augmentations to validation/test sets (except deliberate Test-Time Augmentation with documented protocol) and **do not** apply label-breaking flips to text or handedness tasks.
- **Computational requirements:** CPU data-loading pipelines can bottleneck GPU training if heavy geometric transforms run single-threaded; fuse affine operations into a single matrix before resampling to avoid repeated interpolation blur.

## Implementation

Executable CPU example verifying pinhole projection of a 3D point, exact bounding-box update under horizontal flip, and affine rotation round-trip:

```python
import numpy as np
from scipy import ndimage

# Pinhole camera projection: world point X_w = (2, -1, 5), identity extrinsics
K = np.array([[500.0, 0.0, 320.0],
              [0.0, 500.0, 240.0],
              [0.0, 0.0, 1.0]])
X_c = np.array([2.0, -1.0, 5.0])
uvw = K @ X_c
u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
assert np.allclose([u, v], [520.0, 140.0])

# Horizontal flip of image and xyxy bounding box [x1, y1, x2, y2]
W = 64
img = np.zeros((64, W), dtype=np.float32)
box = np.array([10, 12, 26, 40])  # [x1, y1, x2, y2]
img[box[1]:box[3], box[0]:box[2]] = 1.0
img_flip = img[:, ::-1]
box_flip = np.array([W - box[2], box[1], W - box[0], box[3]])
assert img_flip[box_flip[1]:box_flip[3], box_flip[0]:box_flip[2]].all()
assert img_flip.sum() == (box_flip[2] - box_flip[0]) * (box_flip[3] - box_flip[1])

# 90-degree exact rotation preserves total mass and restores after 4 rotations
rot = img.copy()
for _ in range(4):
    rot = ndimage.rotate(rot, 90, reshape=False, order=0)
assert np.array_equal(rot, img)
```

## Best practices, common errors and troubleshooting

- **Stale bounding boxes:** Flipping or cropping an image without transforming its bounding boxes or clipping boxes to image bounds silently corrupts detector supervision.
- **Off-by-one coordinate conventions:** Mixing pixel-center coordinates with pixel-edge `[0, W]` coordinates causes systematic 1-pixel shifts in flipped boxes and masks.
- **Rotation box expansion:** Rotating an axis-aligned bounding box inflates its enclosing axis-aligned area; prefer tight mask-derived boxes when rotating heavily.

## Evaluation and validation

Visualize transformed images overlaid with transformed boxes/masks on a fixed seed batch before training, and verify no boxes have zero/negative width or out-of-bounds coordinates.

## References

- [Transforming images, videos, boxes and more — Torchvision 0.29 documentation](https://docs.pytorch.org/vision/stable/transforms.html) — 0.29 documentation; accessed 2026-12-21.
- [Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual](https://docs.scipy.org/doc/scipy/reference/ndimage.html) — 1.18.0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `math-linear-maps`
- `cv-image-foundations`
- `cv-detection-foundations`
