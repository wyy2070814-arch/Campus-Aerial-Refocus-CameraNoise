"""
Project 3 (Real-Scene Application Prototype for XMU MAC Lab):
"Campus & Cultural-Heritage Aerial/Real-Scene Video Preprocessing:
 Small-Object/Shadow Local-Refocus Erasure & Camera-Trajectory Noise Fidelity Verification"

Grounded on real RGB architectural, outdoor, and street photographs (OpenCV standard benchmark suite:
building.jpg, home.jpg, graf1.png, graf3.png, board.jpg, fruits.jpg):
  1. Real-Scene Application A (ReFocusEraser mechanism):
     - Real cultural-heritage photo (`home.jpg`) tiny-bird erasure demo +
     - Quantitative benchmark across 6 real high-res RGB photographs (60 real-scene trials spanning
       target+shadow area ratios 0.3% to 6.0%) comparing Global 8x Latent Bottleneck vs
       Camera-Adaptive Local ROI Refocusing under an identical 3-channel RGB latent context repair operator.
  2. Real-Scene Application B (CameraNoise mechanism):
     - 16-frame 3D projective drone fly-by (pan + dolly zoom-in + subtle roll) simulated directly on
       real architectural footage (`building.jpg`), quantifying noise marginal variance drift, lag-1
       spatial autocorrelation, KS Gaussianity, 2D spectral flatness, and inter-frame geometric alignment
       across Naive Bilinear, Nearest-Neighbor, Z-Score Bilinear, and VarPres-GRW.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats, ndimage
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR
OUT_DIR = BASE_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1F3A5F"
TEAL = "#2A7B76"
RUST = "#B84A39"
AMBER = "#C58B2B"
SLATE = "#64748B"


# ---------------------------------------------------------------------------
# Load Real Benchmark RGB Scenes (Standard 512x512 Crops/Resizes)
# ---------------------------------------------------------------------------
def load_real_scenes():
    scene_files = ["building.jpg", "home.jpg", "graf1.png", "graf3.png", "board.jpg", "fruits.jpg"]
    scenes = {}
    for fn in scene_files:
        p = DATA_DIR / fn
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Center-crop square or resize cleanly to 512x512 preserving crisp detail
        H, W, _ = rgb.shape
        side = min(H, W)
        y0 = (H - side) // 2
        x0 = (W - side) // 2
        sq = rgb[y0:y0 + side, x0:x0 + side]
        scenes[fn] = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA if side > 512 else cv2.INTER_CUBIC)
    return scenes


# ---------------------------------------------------------------------------
# Application A: Real-Scene Small-Object + Cast-Shadow Removal (ReFocusEraser)
# ---------------------------------------------------------------------------
def insert_clutter_and_shadow(clean_rgb: np.ndarray, area_ratio: float, rng: np.random.Generator):
    """
    Insert a realistic small clutter object (e.g., stray red/orange traffic cone, dark bag, or signage)
    and soft directional sunlight cast shadow onto a real RGB photograph while keeping clean_rgb as exact GT.
    """
    H, W, _ = clean_rgb.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

    total_px = H * W * area_ratio
    rad = math.sqrt(total_px / (math.pi * 1.45))
    margin = max(48.0, rad * 2.5)
    cx = float(rng.uniform(margin, W - margin))
    cy = float(rng.uniform(margin, H - margin))

    # Small clutter object (slightly elongated ellipse)
    dist_obj = ((xx - cx) / (rad * 0.80)) ** 2 + ((yy - cy) / (rad * 0.95)) ** 2
    obj_mask = dist_obj <= 1.0

    # Directional cast shadow (sunlight from upper-left -> shadow to lower-right)
    sh_cx, sh_cy = cx + 0.85 * rad, cy + 0.60 * rad
    dist_sh = ((xx - sh_cx) / (rad * 1.15)) ** 2 + ((yy - sh_cy) / (rad * 0.72)) ** 2
    shadow_soft = np.clip(1.0 - dist_sh, 0.0, 1.0) ** 0.75
    shadow_mask = dist_sh <= 1.05

    comb_mask = (obj_mask | shadow_mask).astype(np.uint8)
    comb_mask = cv2.dilate(comb_mask, np.ones((3, 3), np.uint8), iterations=1)

    obs = clean_rgb.copy()
    # Physical multiplicative cast shadow (darkens underlying real texture by ~48% with slight cool blue shift)
    shadow_att = np.stack([1.0 - 0.50 * shadow_soft, 1.0 - 0.48 * shadow_soft, 1.0 - 0.42 * shadow_soft], axis=-1)
    obs = obs * shadow_att

    # Realistic clutter object colors (orange safety cone / dark sign / white trash bin)
    palette = [
        np.array([0.86, 0.34, 0.14], dtype=np.float32),
        np.array([0.16, 0.18, 0.22], dtype=np.float32),
        np.array([0.84, 0.82, 0.76], dtype=np.float32),
    ]
    base_col = palette[int(rng.integers(0, len(palette)))]
    # Add realistic subtle shading gradient on object
    shade = np.clip(1.0 - 0.35 * ((xx - cx) / max(rad, 1.0) + (yy - cy) / max(rad, 1.0)), 0.55, 1.18)
    for ch in range(3):
        obs[:, :, ch] = np.where(obj_mask, np.clip(base_col[ch] * shade, 0.0, 1.0), obs[:, :, ch])

    ys, xs = np.where(comb_mask > 0)
    bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
    return obs.astype(np.float32), comb_mask, shadow_mask.astype(np.uint8), bbox


def rgb_latent_context_inpaint(img_lat: np.ndarray, mask_lat: np.ndarray) -> np.ndarray:
    """
    Color-consistent 3-channel RGB latent-grid repair operating inside the 64x64 latent grid:
    Uses Telea/Navier-Stokes structural inpainting in CIE-Lab (preventing RGB channel phase ringing)
    combined with luminance-only sparse-Fourier context continuation for architectural textures.
    """
    h, w, _ = img_lat.shape
    known = (mask_lat == 0)
    img_u8 = np.clip(img_lat * 255.0, 0, 255).astype(np.uint8)
    init_rgb = cv2.inpaint(img_u8, mask_lat, inpaintRadius=3, flags=cv2.INPAINT_TELEA).astype(np.float32) / 255.0

    # Convert to YCrCb so high-frequency texture continuation operates purely on luminance Y (zero chroma ringing!)
    obs_ycrcb = cv2.cvtColor(img_lat.astype(np.float32), cv2.COLOR_RGB2YCrCb)
    cur_ycrcb = cv2.cvtColor(init_rgb.astype(np.float32), cv2.COLOR_RGB2YCrCb)

    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    A = np.column_stack([np.ones(known.sum()), xx[known], yy[known]])
    y_obs = obs_ycrcb[:, :, 0]
    y_cur = cur_ycrcb[:, :, 0]
    coef = np.linalg.lstsq(A, y_obs[known], rcond=None)[0]
    plane = (coef[0] + coef[1] * xx + coef[2] * yy).astype(np.float32)
    res = y_cur - plane
    target_res = y_obs - plane
    for it in range(8):
        F_res = np.fft.fft2(res)
        mag = np.abs(F_res)
        k_keep = min(h * w // 6, 20 + it * 3)
        thresh = np.partition(mag.reshape(-1), -k_keep)[-k_keep]
        res_proj = np.real(np.fft.ifft2(np.where(mag >= thresh, F_res, 0.0))).astype(np.float32)
        res = np.where(known, target_res, 0.45 * res_proj + 0.55 * (y_cur - plane))
    cur_ycrcb[:, :, 0] = np.clip(res + plane, 0.0, 1.0)
    out = cv2.cvtColor(cur_ycrcb, cv2.COLOR_YCrCb2RGB)
    return np.clip(out, 0.0, 1.0)


def global_8x_rgb_repair(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Global 8x VAE spatial bottleneck (512->64) + latent context repair + 8x decode."""
    H, W, _ = img_rgb.shape
    h8, w8 = max(16, H // 8), max(16, W // 8)
    img_lat = cv2.resize(img_rgb, (w8, h8), interpolation=cv2.INTER_AREA)
    mask_lat = (cv2.resize(mask.astype(np.float32), (w8, h8), interpolation=cv2.INTER_AREA) > 0.04).astype(np.uint8)
    if mask_lat.sum() == 0:
        ys, xs = np.where(mask > 0)
        mask_lat[int(ys.mean()) // 8, int(xs.mean()) // 8] = 1
    mask_lat = cv2.dilate(mask_lat, np.ones((3, 3), np.uint8), iterations=1)

    rep_lat = rgb_latent_context_inpaint(img_lat, mask_lat)
    rep_full = cv2.resize(rep_lat, (W, H), interpolation=cv2.INTER_CUBIC)
    feather = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 1.0)
    feather = np.clip(feather * 1.4, 0.0, 1.0)[:, :, None]
    return np.clip((1.0 - feather) * img_rgb + feather * rep_full, 0.0, 1.0)


def adaptive_refocus_rgb_repair(img_rgb: np.ndarray, mask: np.ndarray, bbox: tuple, target_size: int = 512) -> np.ndarray:
    """Camera-Adaptive Local ROI Refocusing on real RGB scenes (ReFocusEraser mechanism)."""
    H, W, _ = img_rgb.shape
    y0, y1, x0, x1 = bbox
    bh, bw = y1 - y0, x1 - x0
    side = int(max(bh, bw) * 3.2)
    side = max(112, min(side, min(H, W)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2

    ry0 = max(0, min(H - side, cy - side // 2))
    rx0 = max(0, min(W - side, cx - side // 2))
    ry1, rx1 = ry0 + side, rx0 + side

    crop_img = img_rgb[ry0:ry1, rx0:rx1]
    crop_msk = mask[ry0:ry1, rx0:rx1]

    zoom_img = cv2.resize(crop_img, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    zoom_msk = (cv2.resize(crop_msk.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_LINEAR) > 0.35).astype(np.uint8)

    rep_zoom = global_8x_rgb_repair(zoom_img, zoom_msk)
    rep_crop = cv2.resize(rep_zoom, (side, side), interpolation=cv2.INTER_AREA)

    out = img_rgb.copy()
    feather = cv2.GaussianBlur(crop_msk.astype(np.float32), (5, 5), 1.0)
    feather = np.clip(feather * 1.4, 0.0, 1.0)[:, :, None]
    out[ry0:ry1, rx0:rx1] = np.clip((1.0 - feather) * crop_img + feather * rep_crop, 0.0, 1.0)
    return out


def rgb_psnr(gt, pred, mask):
    m = mask > 0
    mse = float(np.mean((gt[m] - pred[m]) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def rgb_local_ssim(gt, pred, bbox):
    y0, y1, x0, x1 = bbox
    pad = 14
    H, W, _ = gt.shape
    a = gt[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    b = pred[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    vals = []
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    for ch in range(3):
        ac, bc = a[:, :, ch], b[:, :, ch]
        ma, mb = float(ac.mean()), float(bc.mean())
        va, vb = float(ac.var()), float(bc.var())
        cov = float(np.mean((ac - ma) * (bc - mb)))
        vals.append(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2)))
    return float(np.mean(vals))


def run_real_scene_refocus_benchmark(scenes: dict, seed: int = 20261202):
    rng = np.random.default_rng(seed)
    area_ratios = [0.003, 0.008, 0.015, 0.030, 0.060]
    scene_keys = list(scenes.keys())
    results = []
    showcase = {}

    for ratio in area_ratios:
        psnr_g, psnr_r, ssim_g, ssim_r, sh_g, sh_r = [], [], [], [], [], []
        # 2 random placements per real photo -> 12 real-scene tests per area ratio (60 total!)
        for sk in scene_keys:
            clean = scenes[sk]
            for rep_i in range(2):
                obs, mask, sh_mask, bbox = insert_clutter_and_shadow(clean, ratio, rng)
                rg = global_8x_rgb_repair(obs, mask)
                rr = adaptive_refocus_rgb_repair(obs, mask, bbox, target_size=512)
                pg, pr = rgb_psnr(clean, rg, mask), rgb_psnr(clean, rr, mask)
                sg, sr = rgb_local_ssim(clean, rg, bbox), rgb_local_ssim(clean, rr, bbox)
                psnr_g.append(pg); psnr_r.append(pr)
                ssim_g.append(sg); ssim_r.append(sr)
                sh_g.append(float(np.mean(np.abs(clean[sh_mask > 0] - rg[sh_mask > 0]))))
                sh_r.append(float(np.mean(np.abs(clean[sh_mask > 0] - rr[sh_mask > 0]))))

                if ratio == 0.008 and sk in ("building.jpg", "home.jpg") and rep_i == 0:
                    showcase[sk] = (clean, obs, mask, rg, rr, bbox, pg, pr)

        results.append({
            "area_ratio_pct": round(ratio * 100.0, 2),
            "n_real_trials": len(psnr_g),
            "global_8x_psnr": round(float(np.mean(psnr_g)), 2),
            "refocus_psnr": round(float(np.mean(psnr_r)), 2),
            "psnr_gain_db": round(float(np.mean(psnr_r) - np.mean(psnr_g)), 2),
            "global_8x_ssim": round(float(np.mean(ssim_g)), 4),
            "refocus_ssim": round(float(np.mean(ssim_r)), 4),
            "global_8x_shadow_l1": round(float(np.mean(sh_g)), 4),
            "refocus_shadow_l1": round(float(np.mean(sh_r)), 4),
        })
    return results, showcase


# ---------------------------------------------------------------------------
# Application B: Real Architectural Drone Fly-By CameraNoise Warping Audit
# ---------------------------------------------------------------------------
def build_camera_homography(H_sz, W_sz, tx, ty, zoom, roll_deg):
    cx, cy = (W_sz - 1) / 2.0, (H_sz - 1) / 2.0
    th = math.radians(roll_deg)
    c, s = math.cos(th), math.sin(th)
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    A = np.array([[zoom * c, -zoom * s, tx], [zoom * s, zoom * c, ty], [0, 0, 1]], dtype=np.float64)
    T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    P = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6e-4 / (W_sz / 64.0), -1.0e-4 / (H_sz / 64.0), 1.0]], dtype=np.float64)
    return T2 @ P @ A @ T1


def warp_noise_bilinear(src, H_inv):
    H, W = src.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    coords = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    src_h = coords @ H_inv.T
    sx = src_h[..., 0] / np.maximum(src_h[..., 2], 1e-8)
    sy = src_h[..., 1] / np.maximum(src_h[..., 2], 1e-8)
    valid = (sx >= 0) & (sx <= W - 1.0001) & (sy >= 0) & (sy <= H - 1.0001)
    x0 = np.clip(np.floor(sx).astype(np.int32), 0, W - 2)
    y0 = np.clip(np.floor(sy).astype(np.int32), 0, H - 2)
    dx = np.clip(sx - x0, 0.0, 1.0)
    dy = np.clip(sy - y0, 0.0, 1.0)
    w00, w10, w01, w11 = (1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy
    warped = w00 * src[y0, x0] + w10 * src[y0, x0 + 1] + w01 * src[y0 + 1, x0] + w11 * src[y0 + 1, x0 + 1]
    sum_w2 = w00 ** 2 + w10 ** 2 + w01 ** 2 + w11 ** 2
    return warped, sum_w2, valid, sx, sy


def spectral_whiten_phase_lock(field):
    F_hat = np.fft.fft2(field)
    psd_s = ndimage.gaussian_filter(np.abs(F_hat) ** 2, sigma=2.5, mode="wrap")
    out = np.real(np.fft.ifft2(F_hat / np.sqrt(np.maximum(psd_s, 1e-12))))
    return (out - out.mean()) / max(out.std(), 1e-8)


def lag1_corr(f):
    z = f - f.mean()
    v = float(np.mean(z * z))
    if v < 1e-12:
        return 1.0
    return 0.5 * (float(np.mean(z[:, :-1] * z[:, 1:])) + float(np.mean(z[:-1, :] * z[1:, :]))) / v


def spec_flatness(f):
    z = f - f.mean()
    psd = np.maximum(np.abs(np.fft.fft2(z)) ** 2, 1e-12).reshape(-1)
    return math.exp(float(np.mean(np.log(psd)))) / float(np.mean(psd))


def run_drone_flyby_cameranoise(building_rgb: np.ndarray, n_frames: int = 16, n_trials: int = 30, seed: int = 20261202):
    """Simulate 16-frame campus architectural drone dolly-in + pan + roll on building.jpg and audit latent noise warping."""
    rng = np.random.default_rng(seed)
    # Render 4 key RGB frames (t=0, 5, 10, 15) from real building.jpg for intuitive visual pairing!
    H_img, W_img, _ = building_rgb.shape
    H_step_img = build_camera_homography(H_img, W_img, tx=11.6, ty=-6.0, zoom=1.018, roll_deg=0.60)
    rgb_frames = []
    H_cum = np.eye(3, dtype=np.float64)
    for t in range(n_frames):
        if t in (0, 5, 10, 15):
            warped_rgb = np.clip(cv2.warpPerspective(building_rgb, H_cum, (W_img, H_img), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0.0, 1.0)
            rgb_frames.append((t, warped_rgb))
        H_cum = H_step_img @ H_cum

    # Exact corresponding 64x64 latent noise trajectory (8x downscaled motion: tx=1.45, ty=-0.75, zoom=1.018, roll=0.60)
    H_lat = 64
    H_step_lat = build_camera_homography(H_lat, H_lat, tx=1.45, ty=-0.75, zoom=1.018, roll_deg=0.60)
    H_step_inv = np.linalg.inv(H_step_lat)

    methods = ["naive_bilinear", "nearest_neighbor", "zscore_bilinear", "innov_whitened_grw"]
    acc = {m: {k: np.zeros((n_trials, n_frames)) for k in ["var", "lag1", "ks", "flat", "flow"]} for m in methods}
    final_fields_demo = {}

    for tr in range(n_trials):
        eps0 = rng.standard_normal((H_lat, H_lat))
        st = {m: eps0.copy() for m in methods}
        for t in range(n_frames):
            for m in methods:
                cur = st[m]
                acc[m]["var"][tr, t] = float(np.var(cur))
                acc[m]["lag1"][tr, t] = lag1_corr(cur)
                acc[m]["ks"][tr, t] = float(stats.kstest(cur.reshape(-1), "norm").statistic)
                acc[m]["flat"][tr, t] = spec_flatness(cur)
            if t == n_frames - 1:
                if tr == 0:
                    for m in methods:
                        final_fields_demo[m] = st[m].copy()
                break
            fresh = rng.standard_normal((H_lat, H_lat))
            for m in methods:
                prev = st[m]
                wb, sw2, val, sx, sy = warp_noise_bilinear(prev, H_step_inv)
                if m == "naive_bilinear":
                    nxt = np.where(val, wb, fresh)
                elif m == "nearest_neighbor":
                    nx = np.clip(np.rint(sx).astype(np.int32), 0, H_lat - 1)
                    ny = np.clip(np.rint(sy).astype(np.int32), 0, H_lat - 1)
                    nxt = np.where(val, prev[ny, nx], fresh)
                elif m == "zscore_bilinear":
                    raw = np.where(val, wb, fresh)
                    nxt = (raw - raw.mean()) / max(raw.std(), 1e-8)
                else:
                    raw = np.where(val, wb + np.sqrt(np.clip(1.0 - sw2, 0.0, 1.0)) * fresh, fresh)
                    nxt = spectral_whiten_phase_lock(raw)
                vm = val & (np.abs(wb) > 0)
                acc[m]["flow"][tr, t + 1] = float(np.corrcoef(wb[vm], nxt[vm])[0, 1])
                st[m] = nxt
        for m in methods:
            acc[m]["flow"][tr, 0] = 1.0

    summary = {}
    curves = {}
    for m in methods:
        summary[m] = {
            "final_var": round(float(acc[m]["var"][:, -1].mean()), 4),
            "final_lag1_corr": round(float(acc[m]["lag1"][:, -1].mean()), 4),
            "final_ks_stat": round(float(acc[m]["ks"][:, -1].mean()), 4),
            "final_spec_flatness": round(float(acc[m]["flat"][:, -1].mean()), 4),
            "mean_flow_corr": round(float(acc[m]["flow"][:, 1:].mean()), 4),
        }
        curves[m] = {k: acc[m][k].mean(axis=0).tolist() for k in ["var", "lag1", "flat"]}
    return summary, curves, rgb_frames, final_fields_demo


# ---------------------------------------------------------------------------
# High-Impact Real-Scene Figures (Zero Overlap)
# ---------------------------------------------------------------------------
def make_real_scene_figures(refocus_res, showcase, cam_curves, rgb_frames, final_fields_demo):
    # Figure A: Real-Scene Small-Object & Shadow Removal Showcase + Quantitative Curves
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.2), constrained_layout=True)

    # Row 1: Real campus building facade showcase (0.8% small clutter + cast shadow)
    clean, obs, mask, rg, rr, bbox, pg, pr = showcase["building.jpg"]
    y0, y1, x0, x1 = bbox
    pad = 36
    ry0, ry1 = max(0, y0 - pad), min(512, y1 + pad)
    rx0, rx1 = max(0, x0 - pad), min(512, x1 + pad)

    # Panel (0,0): Full campus architectural scene with red ROI crop box
    obs_box = obs.copy()
    cv2.rectangle(obs_box, (rx0, ry0), (rx1, ry1), (0.85, 0.15, 0.15), 3)
    axes[0, 0].imshow(obs_box)
    axes[0, 0].set_title("(a) 校园建筑实景输入（红框为 0.8% 小目标区）", fontsize=9.8, fontweight="bold", pad=6)
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    # Panel (0,1): Zoomed comparison on building.jpg: Input | Global 8x | Local Refocus | GT
    def make_4strip(c_im, o_im, g_im, r_im, b_box):
        yy0, yy1, xx0, xx1 = b_box
        p = 28
        a0, a1 = max(0, yy0 - p), min(512, yy1 + p)
        b0, b1 = max(0, xx0 - p), min(512, xx1 + p)
        sep = np.ones((a1 - a0, 4, 3), dtype=np.float32)
        return np.concatenate([o_im[a0:a1, b0:b1], sep, g_im[a0:a1, b0:b1], sep, r_im[a0:a1, b0:b1], sep, c_im[a0:a1, b0:b1]], axis=1)

    axes[0, 1].imshow(make_4strip(clean, obs, rg, rr, bbox))
    axes[0, 1].set_title(f"(b) 建筑立面：输入|全局8×({pg:.1f}dB)|重聚焦({pr:.1f}dB)|真值", fontsize=8.8, fontweight="bold", pad=6)
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

    # Panel (0,2): Second real scene (home.jpg cultural heritage building)
    c2, o2, m2, g2, r2, b2, pg2, pr2 = showcase["home.jpg"]
    axes[0, 2].imshow(make_4strip(c2, o2, g2, r2, b2))
    axes[0, 2].set_title(f"(c) 文旅古建：输入|全局8×({pg2:.1f}dB)|重聚焦({pr2:.1f}dB)|真值", fontsize=8.8, fontweight="bold", pad=6)
    axes[0, 2].set_xticks([]); axes[0, 2].set_yticks([])

    # Row 2: Quantitative real-scene metrics across 60 trials on 6 real photos
    ratios = [r["area_ratio_pct"] for r in refocus_res]
    psnr_g = [r["global_8x_psnr"] for r in refocus_res]
    psnr_r = [r["refocus_psnr"] for r in refocus_res]
    ssim_g = [r["global_8x_ssim"] for r in refocus_res]
    ssim_r = [r["refocus_ssim"] for r in refocus_res]
    sh_g = [r["global_8x_shadow_l1"] for r in refocus_res]
    sh_r = [r["refocus_shadow_l1"] for r in refocus_res]

    axes[1, 0].plot(ratios, psnr_g, "-s", color=RUST, lw=2.0, label="全局 8× 潜空间修复")
    axes[1, 0].plot(ratios, psnr_r, "-D", color=TEAL, lw=2.2, label="相机自适应局部 ROI 重聚焦")
    offsets_d = [(-4, 10), (16, 4), (10, 8), (0, 8), (-6, 8)]
    for (x, g, r), off in zip(zip(ratios, psnr_g, psnr_r), offsets_d):
        axes[1, 0].annotate(f"{r-g:+.1f}dB", (x, r), textcoords="offset points", xytext=off,
                            ha="center", fontsize=8.0, color=TEAL, fontweight="bold")
    axes[1, 0].set_ylim(min(psnr_g) - 1.5, max(psnr_r) + 2.8)
    axes[1, 0].set_xlabel("小目标与投射阴影面积占比 (%)")
    axes[1, 0].set_ylabel("真实 RGB 掩码区 PSNR (dB, ↑)")
    axes[1, 0].set_title("(d) 60组真实照片小目标擦除 PSNR 对比", fontsize=9.8, fontweight="bold", pad=6)
    axes[1, 0].legend(fontsize=8.0, loc="upper right")
    axes[1, 0].grid(color="#E5E7EB", lw=0.8)
    axes[1, 0].spines["top"].set_visible(False); axes[1, 0].spines["right"].set_visible(False)

    axes[1, 1].plot(ratios, ssim_g, "-s", color=RUST, lw=2.0, label="全局 8× 潜空间修复")
    axes[1, 1].plot(ratios, ssim_r, "-D", color=NAVY, lw=2.2, label="相机自适应局部 ROI 重聚焦")
    axes[1, 1].set_xlabel("小目标与投射阴影面积占比 (%)")
    axes[1, 1].set_ylabel("局部上下文 RGB SSIM (↑)")
    axes[1, 1].set_title("(e) 真实场景纹理结构保真度 (SSIM)", fontsize=9.8, fontweight="bold", pad=6)
    axes[1, 1].legend(fontsize=8.0, loc="lower left")
    axes[1, 1].grid(color="#E5E7EB", lw=0.8)
    axes[1, 1].spines["top"].set_visible(False); axes[1, 1].spines["right"].set_visible(False)

    axes[1, 2].plot(ratios, sh_g, "-s", color=RUST, lw=2.0, label="全局 8× 潜空间修复")
    axes[1, 2].plot(ratios, sh_r, "-D", color=AMBER, lw=2.2, label="相机自适应局部 ROI 重聚焦")
    axes[1, 2].set_xlabel("小目标与投射阴影面积占比 (%)")
    axes[1, 2].set_ylabel("投射阴影区绝对残差 L1 (↓)")
    axes[1, 2].set_title("(f) 真实光照投射阴影区域修复误差", fontsize=9.8, fontweight="bold", pad=6)
    axes[1, 2].legend(fontsize=8.0, loc="lower right")
    axes[1, 2].grid(color="#E5E7EB", lw=0.8)
    axes[1, 2].spines["top"].set_visible(False); axes[1, 2].spines["right"].set_visible(False)

    p1 = OUT_DIR / "real_scene_refocus_benchmark.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)

    # Figure B: Real Architectural Drone Fly-By CameraNoise Diagnostics
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.0), constrained_layout=True)

    # Row 1: 4 key frames of real building.jpg simulated drone fly-by
    for idx_f, (t_step, fr_rgb) in enumerate(rgb_frames):
        axes[0, idx_f].imshow(fr_rgb)
        axes[0, idx_f].set_title(f"航拍推镜帧 t = {t_step}（平移+缩放+滚转）", fontsize=9.2, fontweight="bold", pad=5)
        axes[0, idx_f].set_xticks([]); axes[0, idx_f].set_yticks([])

    # Row 2 Cols 0-1: Visual comparison of t=15 warped noise fields (Z-Score Bilinear low-pass blob vs VarPres-GRW crisp white noise)
    axes[1, 0].imshow(final_fields_demo["zscore_bilinear"], cmap="gray", vmin=-2.5, vmax=2.5)
    axes[1, 0].set_title("(e) t=15 帧级标准化双线性噪声（严重低通成团）", fontsize=8.8, fontweight="bold", pad=5)
    axes[1, 0].set_xticks([]); axes[1, 0].set_yticks([])

    axes[1, 1].imshow(final_fields_demo["innov_whitened_grw"], cmap="gray", vmin=-2.5, vmax=2.5)
    axes[1, 1].set_title("(f) t=15 新息+谱白化几何流噪声（保持白噪声结构）", fontsize=8.8, fontweight="bold", pad=5)
    axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])

    # Row 2 Cols 2-3: Quantitative 16-frame drift curves
    fs = np.arange(len(cam_curves["naive_bilinear"]["var"]))
    styles = [
        ("naive_bilinear", "朴素双线性", RUST, "-o"),
        ("nearest_neighbor", "最近邻", AMBER, "-s"),
        ("zscore_bilinear", "Z-Score双线性", "#2563EB", "-^"),
        ("innov_whitened_grw", "VarPres-GRW", TEAL, "-D"),
    ]
    for m, lbl, col, mk in styles:
        axes[1, 2].plot(fs, cam_curves[m]["lag1"], mk, color=col, lw=1.8, ms=4, label=lbl)
        axes[1, 3].plot(fs, cam_curves[m]["flat"], mk, color=col, lw=1.8, ms=4, label=lbl)

    axes[1, 2].axhline(0.0, color="#374151", ls="--", lw=0.9)
    axes[1, 2].set_title("(g) 16帧航拍轨迹诱导空间自相关 $\\hat{\\rho}_1$", fontsize=9.2, fontweight="bold", pad=5)
    axes[1, 2].set_xlabel("视频帧序 t")
    axes[1, 2].set_ylabel("滞后一阶自相关 (↓ 理想 0)")
    axes[1, 2].legend(fontsize=7.6, loc="upper left")
    axes[1, 2].grid(color="#E5E7EB", lw=0.8)
    axes[1, 2].spines["top"].set_visible(False); axes[1, 2].spines["right"].set_visible(False)

    axes[1, 3].axhline(0.562, color="#374151", ls="--", lw=0.9, label="理论白噪声")
    axes[1, 3].set_title("(h) 16帧二维频谱平坦度（白噪声保真）", fontsize=9.2, fontweight="bold", pad=5)
    axes[1, 3].set_xlabel("视频帧序 t")
    axes[1, 3].set_ylabel("Wiener 熵 (↑ 越接近白噪声)")
    axes[1, 3].legend(fontsize=7.4, loc="lower left")
    axes[1, 3].grid(color="#E5E7EB", lw=0.8)
    axes[1, 3].spines["top"].set_visible(False); axes[1, 3].spines["right"].set_visible(False)

    p2 = OUT_DIR / "real_scene_drone_cameranoise.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    return str(p1), str(p2)


def main():
    print("=== Running Project 3: Real-Scene Campus/Heritage Aerial Preprocessing Pipeline ===")
    scenes = load_real_scenes()
    print(f"Loaded {len(scenes)} real RGB photographs:", list(scenes.keys()))

    refocus_res, showcase = run_real_scene_refocus_benchmark(scenes)
    print("[Real-Scene ReFocus Benchmark (60 real-photo trials)]")
    print(json.dumps(refocus_res, indent=2, ensure_ascii=False))

    cam_summary, cam_curves, rgb_frames, final_fields_demo = run_drone_flyby_cameranoise(scenes["building.jpg"])
    print("[Real-Scene Drone Fly-By CameraNoise Audit]")
    print(json.dumps(cam_summary, indent=2, ensure_ascii=False))

    p1, p2 = make_real_scene_figures(refocus_res, showcase, cam_curves, rgb_frames, final_fields_demo)
    out = {
        "application_scenario": "校园与文旅实景航拍视频的小目标杂物/阴影局部重聚焦擦除与镜头一致噪声保真预处理",
        "real_scenes_used": list(scenes.keys()),
        "real_scene_refocus_benchmark": refocus_res,
        "drone_flyby_cameranoise_audit": cam_summary,
        "figures": [p1, p2],
    }
    with open(OUT_DIR / "real_scene_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("=== REAL-SCENE PROJECT 3 COMPLETE ===")


if __name__ == "__main__":
    main()
