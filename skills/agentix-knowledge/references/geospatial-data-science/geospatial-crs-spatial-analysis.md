---
{
  "id": "geospatial-crs-spatial-analysis",
  "title": "Geospatial data science: CRS, GeoJSON, Haversine distance, Moran's I, and spatial CV",
  "domain": "geospatial-data-science",
  "subdomain": "Coordinate systems and spatial statistics",
  "tags": [
    "geospatial",
    "geojson",
    "crs",
    "haversine",
    "morans-i",
    "spatial-cv"
  ],
  "aliases": [
    "EPSG WGS84 UTM projection",
    "spatial autocorrelation Moran I",
    "RFC 7946 GeoJSON"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-probability",
    "ml-leakage-pipelines",
    "basic trigonometry and coordinate geometry"
  ],
  "related_entries": [
    "ml-leakage-pipelines",
    "ml-clustering",
    "cv-tracking-video-multimodal",
    "or-linear-integer-routing"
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
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "The GeoJSON Format (RFC 7946)",
      "url": "https://datatracker.ietf.org/doc/html/rfc7946",
      "version": "RFC 7946 (August 2016)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Specifies GeoJSON geometry types, [longitude, latitude] coordinate ordering, and WGS 84 (urn:ogc:def:crs:OGC:1.3:CRS84) as the standard geographic CRS."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PROJ Coordinate Transformation Software Documentation",
      "url": "https://proj.org/en/stable/",
      "version": "stable snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents geodetic versus projected coordinate reference systems, EPSG registry codes, and datum transformations between WGS84 and planar UTM projections."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1 and SciPy 1.18.0 (cKDTree); geopandas referenced conceptually only."
  ],
  "verification_notes": "RFC 7946 and PROJ documentation URLs verified HTTP 200 on 2026-12-22. Haversine distance, GeoJSON RFC 7946 serialization, cKDTree spatial neighbor lookup, global Moran's I, and spatial block split executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Geospatial data science: CRS, GeoJSON, Haversine distance, Moran's I, and spatial CV

## Summary

Geospatial data science handles location-indexed vector and raster data accurately by enforcing coordinate reference systems (WGS84 versus projected UTM), RFC 7946 GeoJSON conventions, spherical Haversine distances, spatial indexing, Moran's I autocorrelation diagnostics, and spatially blocked cross-validation to prevent leakage.

## Definition

A **Coordinate Reference System (CRS)** maps numerical coordinates onto positions on Earth via a datum (ellipsoid approximation such as WGS84, `EPSG:4326`) and optional map projection. **Geographic CRSs** express angular coordinates in degrees `(longitude, latitude)` and do not preserve Euclidean distance or area. **Projected CRSs** (such as Universal Transverse Mercator zones, e.g., `EPSG:32632`) project a regional strip onto a flat plane in meters so planar buffers, areas, and lengths are locally accurate. **GeoJSON (RFC 7946)** mandates WGS84 with `[longitude, latitude]` coordinate ordering and right-hand-rule exterior polygon rings.

## Mathematical foundations

- **Haversine great-circle distance**: Given two points $(\phi_1, \lambda_1)$ and $(\phi_2, \lambda_2)$ in radians (latitude $\phi$, longitude $\lambda$) on a sphere of mean radius $R \approx 6{,}371.0088\text{ km}$, let $\Delta\phi = \phi_2 - \phi_1$ and $\Delta\lambda = \lambda_2 - \lambda_1$:

  $$a = \sin^2\!\left(\frac{\Delta\phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\!\left(\frac{\Delta\lambda}{2}\right), \qquad d = 2R\operatorname{atan2}\!\left(\sqrt{a}, \sqrt{1 - a}\right)$$

  For sub-millimeter ellipsoidal precision over long arcs, Vincenty or Karney geodesic formulas on WGS84 are preferred.

- **Global Moran's I (spatial autocorrelation)**: Given values $y_1, \dots, y_n$ with mean $\bar{y}$, row-standardized or binary spatial weights matrix $W = [w_{ij}]$ ($w_{ii} = 0$), and $S_0 = \sum_{i}\sum_{j} w_{ij}$:

  $$I = \frac{n}{S_0} \frac{\sum_{i=1}^{n}\sum_{j=1}^{n} w_{ij}(y_i - \bar{y})(y_j - \bar{y})}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

  Under spatial randomness, $E[I] = -1/(n-1)$. Values $I \gg E[I]$ indicate positive spatial clustering (nearby locations share similar values); $I \ll E[I]$ indicates checkerboard dispersion.

## Mechanism

Spatial indexing accelerates geometric queries from $O(n^2)$ pairwise scans to $O(\log n)$ lookups: **R-trees** hierarchically bound vector geometries with minimum bounding rectangles (MBRs), while **k-d trees** (`scipy.spatial.cKDTree`) partition point clouds along coordinate axes (valid in local tangent/projected coordinates or 3D unit-sphere Cartesian `(x, y, z)` coordinates).

In production Python, `geopandas`, `shapely`, `pyproj` (wrapping PROJ), and `rasterio` handle polygons, reprojection, and tiled GeoTIFF rasters (not installed in this environment). For **drone and remote-sensing** pipelines, orthomosaics and multispectral bands (e.g., NDVI $= (\mathrm{NIR} - \mathrm{Red})/(\mathrm{NIR} + \mathrm{Red})$) are georeferenced to a common projected CRS before extracting zonal statistics or feeding patch-based vision models.

## When to use

- Point, line, or polygon features span geographic regions where Euclidean degree distance introduces distortion (especially away from the equator).
- Diagnosing spatial autocorrelation in targets or model residuals to detect missing geographic covariates or spatial leakage.
- Building drone, satellite, mobility, delivery, or environmental modeling pipelines requiring reliable train/test geographic separation.

## When not to use

- Computing areas, buffers, or nearest-neighbor Euclidean distances directly in unprojected `EPSG:4326` degrees (reproject to a suitable local projected CRS or use geodesic math).
- Applying random k-fold cross-validation to strongly autocorrelated observations ($I \gg 0$); neighboring points end up in both train and test folds, producing overly optimistic validation scores.

## Implementation

The self-contained script validates RFC 7946 GeoJSON coordinate ordering (`[lon, lat]`), computes Haversine great-circle distances, converts points to 3D unit-sphere vectors for fast `cKDTree` neighbor queries, computes global Moran's I on clustered versus randomized values, and constructs a non-overlapping spatial block cross-validation split.

```python
import json
import numpy as np
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, l1, p2, l2 = np.radians([lat1, lon1, lat2, lon2])
    dphi = p2 - p1
    dlam = l2 - l1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)))


def latlon_to_unit_xyz(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    phi, lam = np.radians(lats), np.radians(lons)
    return np.column_stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])


def morans_i(values: np.ndarray, w: np.ndarray) -> float:
    z = values - values.mean()
    s0 = w.sum()
    denom = np.sum(z ** 2)
    if s0 == 0 or denom == 0:
        return 0.0
    return float((len(values) / s0) * (z @ w @ z) / denom)


# 1. Verify great-circle distance (NYC to London ~ 5570 km)
nyc_lon_lat = (-74.0060, 40.7128)
ldn_lon_lat = (-0.1276, 51.5072)
dist_nyc_ldn = haversine_km(nyc_lon_lat[1], nyc_lon_lat[0], ldn_lon_lat[1], ldn_lon_lat[0])
assert 5550.0 < dist_nyc_ldn < 5590.0

geojson_feat = json.dumps({
    "type": "Feature",
    "geometry": {"type": "Point", "coordinates": [nyc_lon_lat[0], nyc_lon_lat[1]]},
    "properties": {"city": "NYC"},
})
parsed = json.loads(geojson_feat)
assert parsed["geometry"]["coordinates"] == [-74.0060, 40.7128]  # [lon, lat] per RFC 7946

# 2. Synthetic spatial grid with strong east-west gradient (positive Moran's I)
rng = np.random.default_rng(42)
xs = np.linspace(105.7, 105.9, 6)
ys = np.linspace(21.0, 21.2, 6)
gx, gy = np.meshgrid(xs, ys)
lons, lats = gx.ravel(), gy.ravel()
y_clustered = 10.0 * (lons - lons.mean()) + rng.normal(scale=0.05, size=len(lons))
y_random = rng.permutation(y_clustered)

# Build k-NN spatial weight matrix using 3D spherical cKDTree
tree = cKDTree(latlon_to_unit_xyz(lats, lons))
_, nbr_idx = tree.query(latlon_to_unit_xyz(lats, lons), k=5)  # includes self at index 0
n = len(lons)
w = np.zeros((n, n), dtype=float)
for i in range(n):
    for j in nbr_idx[i, 1:]:
        w[i, j] = 1.0
# Row-standardize
w /= w.sum(axis=1, keepdims=True)

mi_cluster = morans_i(y_clustered, w)
mi_random = morans_i(y_random, w)
assert mi_cluster > 0.5 and abs(mi_random) < 0.35

# 3. Spatial block split (hold out easternmost block with longitude >= 105.84)
test_mask = lons >= 105.84
train_mask = ~test_mask
assert test_mask.any() and train_mask.any() and not np.any(test_mask & train_mask)

print(
    f"NYC-LDN={dist_nyc_ldn:.1f}km, morans_I_clustered={mi_cluster:.3f}, "
    f"morans_I_random={mi_random:.3f}, spatial_train={train_mask.sum()}, test={test_mask.sum()}"
)
```

## Best practices

- Explicitly store and assert CRS metadata (`EPSG` code) on every vector/raster ingestion boundary and document axis order (`[lon, lat]` for GeoJSON RFC 7946).
- Reproject datasets to a metric projected CRS (appropriate UTM zone or equal-area projection) before computing areas, buffers, or planar distances.
- Use **spatial block CV** (grid blocks or spatial k-means with optional buffer exclusion zones) to estimate true out-of-region generalization.
- Compute Moran's I on **model residuals** after fitting: remaining positive autocorrelation flags unmodeled spatial structure.

## Common mistakes

- **Swapping latitude and longitude**: Passing `(lat, lon)` where GeoJSON or PROJ expects `(lon, lat)` silently plots points in the wrong hemisphere or ocean.
- **Averaging raw latitudes/longitudes or computing degree buffers**: One degree of longitude shrinks by $\cos(\phi)$ toward the poles, distorting shapes and areas.
- **Random k-fold CV on dense sensor/satellite grids**: Near-duplicate adjacent pixels leak into validation, masking overfitting on unseen geographic regions.
- **Mixing datums**: Joining legacy local-datum maps directly with GPS WGS84 points without datum transformation introduces tens to hundreds of meters of offset.

## Evaluation and validation

- Compare random CV versus spatial block CV scores; a large gap signals strong spatial autocorrelation and overconfident random-split estimates.
- Verify Haversine or PROJ transforms against known city-pair or survey control benchmarks.
- Check permutation p-values for Moran's I by randomly shuffling values across the spatial weight matrix.

## Computational considerations

- Spatial indexing (`cKDTree` or R-tree) reduces k-NN and radius queries from $O(n^2)$ to $O(n \log n)$ average time.
- Large satellite/drone orthomosaics exceed RAM if loaded eagerly; use windowed reads, cloud-optimized GeoTIFF overviews (COGs), and chunked parallel processing.

## References

- [The GeoJSON Format (RFC 7946)](https://datatracker.ietf.org/doc/html/rfc7946) — IETF RFC 7946; accessed 2026-12-22.
- [PROJ Coordinate Transformation Documentation](https://proj.org/en/stable/) — stable snapshot; accessed 2026-12-22.

## Related entries

- `ml-leakage-pipelines`
- `ml-clustering`
- `cv-tracking-video-multimodal`
- `or-linear-integer-routing`
