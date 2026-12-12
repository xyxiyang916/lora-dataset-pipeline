import cv2
import numpy as np


def noise_sigma(gray):
    """Haar diagonal detail MAD in the least textured quarter of sampled native tiles."""
    height, width = gray.shape
    side = min(32, height, width) // 2 * 2
    if side < 2:
        return None
    tiles = []
    for y in np.linspace(0, height - side, min(12, height // side), dtype=int):
        for x in np.linspace(0, width - side, min(12, width // side), dtype=int):
            tile = gray[y:y + side, x:x + side].astype(np.float32)
            # Saturated regions carry little information about noise in exposed pixels.
            if np.mean((tile <= 2) | (tile >= 253)) > 0.5:
                continue
            smooth = cv2.GaussianBlur(tile, (0, 0), 2)
            texture = np.abs(np.diff(smooth, axis=0)).mean() + np.abs(np.diff(smooth, axis=1)).mean()
            detail = (tile[::2, ::2] - tile[1::2, ::2] - tile[::2, 1::2] + tile[1::2, 1::2]) / 2
            tiles.append((texture, detail))
    if not tiles:
        return None
    tiles.sort(key=lambda pair: pair[0])
    coeffs = np.stack([tile for _, tile in tiles[:max(1, len(tiles) // 4)]])
    return float(np.median(np.abs(coeffs - np.median(coeffs))) / 0.67449)


def preview(gray):
    scale = min(1.0, 1280 / max(gray.shape))
    if scale == 1.0:
        return gray
    h, w = gray.shape
    return cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def edge_response(gray, sigma, original_shape):
    smooth = cv2.GaussianBlur(cv2.medianBlur(gray, 3).astype(np.float32), (0, 0), 0.6)
    details = np.abs(smooth - cv2.GaussianBlur(smooth, (0, 0), 1.6))
    # Weight by resolved edges and suppress residual high-frequency noise.
    scale = max(gray.shape) / max(original_shape)
    return np.maximum(details - (sigma or 0) * scale * 0.55, 0)


def edge_score(tile):
    tile = tile.ravel()
    count = max(1, tile.size // 10)
    return float(np.partition(tile, tile.size - count)[-count:].mean())


def focus_map(gray, sigma, original_shape):
    h, w = gray.shape
    rows, cols = min(8, max(1, h // 24)), min(8, max(1, w // 24))
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    details = edge_response(gray, sigma, original_shape)
    grid = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            grid[r, c] = edge_score(details[ys[r]:ys[r+1], xs[c]:xs[c+1]])

    peak = grid.max()
    relative = grid / peak if peak >= 1.5 else np.zeros_like(grid)
    mask = (relative >= 0.78).astype(np.uint8)
    status = "localized"
    regions = []
    if peak < 1.5:
        status = "insufficient_detail"
    elif mask.mean() > 0.4:
        status = "distributed"
    else:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        oh, ow = original_shape
        for label, (c, r, nc, nr, _) in enumerate(stats[1:], 1):
            bounds = [round(xs[c] * ow / w), round(ys[r] * oh / h),
                      round(xs[c+nc] * ow / w), round(ys[r+nr] * oh / h)]
            regions.append({"bbox_px": bounds, "relative_peak": round(float(relative[labels == label].max()), 3)})
        regions.sort(key=lambda region: -region["relative_peak"])
        if len(regions) > 1:
            status = "multiple_candidates"
    return {
        "status": status,
        "regions": regions,
        "relative_grid": relative.round(3).tolist(),
    }, round(float(np.mean(grid)), 3)


def measure(gray, original_shape=None):
    values = gray.ravel()
    hist = np.zeros(256, dtype=np.int64)
    for start in range(0, gray.size, 1_000_000):
        hist += np.bincount(values[start:start + 1_000_000], minlength=256)
    levels = np.arange(256)
    mean = hist @ levels / gray.size
    rms = np.sqrt(hist @ ((levels - mean) ** 2) / gray.size)
    cdf = hist.cumsum() / gray.size
    p05, p50, p95 = (int(np.searchsorted(cdf, p)) for p in (0.05, 0.5, 0.95))
    sigma = noise_sigma(gray)
    small = preview(gray)
    focus, sharpness = focus_map(small, sigma, gray.shape)
    if original_shape and original_shape != gray.shape:
        for region in focus["regions"]:
            region["bbox_px"] = [round(value * original_shape[axis] / gray.shape[axis])
                                 for value, axis in zip(region["bbox_px"], (1, 0, 1, 0))]
    return small, {
        "sharpness": {"edge_detail": sharpness},
        "focus": focus,
        "noise": {"luma_sigma_8bit": None if sigma is None else round(sigma, 3)},
        "brightness": {
            "mean_luma": round(float(mean), 2),
            "median_luma": p50,
            "shadow_clip_fraction": round(float(cdf[2]), 6),
            "highlight_clip_fraction": round(float(1 - cdf[252]), 6),
        },
        "contrast": {"p05": p05, "p95": p95, "p95_minus_p05": p95 - p05,
                     "rms_8bit": round(float(rms), 3)},
    }
