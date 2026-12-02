"""
Generate 4 crisp, spacious, zero-overlap figures for Project 3's plain-LaTeX PDF report:
  fig1_refocus_real_showcase.png      - 2 real outdoor/heritage scenes (building.jpg & home.jpg) 4-col comparison
  fig2_refocus_scaling_law.png        - 60-trial multi-scale RGB PSNR, SSIM, and cast-shadow L1 curves
  fig3_drone_flyby_noise_visual.png   - 4 real drone fly-by frames + 4 warped noise fields at t=15
  fig4_cameranoise_drift_curves.png   - 16-frame variance, lag-1 autocorr, and 2D spectral flatness drift
"""

import json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from real_scene_pipeline import (
    load_real_scenes,
    run_real_scene_refocus_benchmark,
    run_drone_flyby_cameranoise,
)

FIG_DIR = Path(__file__).resolve().parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "xtick.color": "#1F2937",
    "ytick.color": "#1F2937",
    "text.color": "#111827",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1F3A5F"
TEAL = "#2A7B76"
RUST = "#B84A39"
AMBER = "#C58B2B"
SLATE = "#64748B"


def make_fig1(showcase):
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.2), constrained_layout=True)
    rows = [
        ("building.jpg", "校园现代建筑"),
        ("home.jpg", "文旅古建与飞鸟"),
    ]
    for r_idx, (key, label) in enumerate(rows):
        clean, obs, mask, rg, rr, bbox, pg, pr = showcase[key]
        y0, y1, x0, x1 = bbox
        pad = 34
        ry0, ry1 = max(0, y0 - pad), min(512, y1 + pad)
        rx0, rx1 = max(0, x0 - pad), min(512, x1 + pad)

        obs_box = obs.copy()
        cv2.rectangle(obs_box, (rx0, ry0), (rx1, ry1), (0.86, 0.16, 0.14), 4)

        panels = [
            (obs_box, f"{label}原图（红框0.8%目标）"),
            (obs[ry0:ry1, rx0:rx1], "局部放大输入（含投射阴影）"),
            (rg[ry0:ry1, rx0:rx1], f"全局 8× 潜空间修复 ({pg:.1f} dB)"),
            (rr[ry0:ry1, rx0:rx1], f"自适应局部重聚焦 ({pr:.1f} dB)"),
        ]
        for c_idx, (im_arr, title) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(im_arr, 0.0, 1.0))
            ax.set_title(title, fontsize=9.2, fontweight="bold" if c_idx == 3 else "normal", pad=5)
            ax.set_xticks([])
            ax.set_yticks([])

    out = FIG_DIR / "fig1_refocus_real_showcase.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def make_fig2(refocus_res):
    ratios = [r["area_ratio_pct"] for r in refocus_res]
    psnr_g = [r["global_8x_psnr"] for r in refocus_res]
    psnr_r = [r["refocus_psnr"] for r in refocus_res]
    ssim_g = [r["global_8x_ssim"] for r in refocus_res]
    ssim_r = [r["refocus_ssim"] for r in refocus_res]
    sh_g = [r["global_8x_shadow_l1"] for r in refocus_res]
    sh_r = [r["refocus_shadow_l1"] for r in refocus_res]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)

    # Panel (a): PSNR
    axes[0].plot(ratios, psnr_g, "-s", color=RUST, lw=2.0, ms=5.5, label="全局 8× 潜空间修复")
    axes[0].plot(ratios, psnr_r, "-D", color=TEAL, lw=2.2, ms=5.5, label="自适应局部 ROI 重聚焦")
    offs = [(0, 10), (16, 4), (12, 9), (0, 9), (-10, 9)]
    for (x, g, r), off in zip(zip(ratios, psnr_g, psnr_r), offs):
        axes[0].annotate(f"{r-g:+.1f}dB", (x, r), textcoords="offset points", xytext=off,
                         ha="center", fontsize=8.0, color=TEAL, fontweight="bold")
    axes[0].set_ylim(12.2, 22.0)
    axes[0].set_xlim(-0.1, 6.5)
    axes[0].set_xlabel("目标与投射阴影面积占比 (%)", fontsize=9.0)
    axes[0].set_ylabel("真实 RGB 掩码区 PSNR (dB, ↑)", fontsize=9.0)
    axes[0].set_title("(a) 60组真实照片擦除 PSNR 对比", fontsize=10.0, fontweight="bold", pad=7)
    axes[0].legend(fontsize=8.0, loc="upper right", frameon=True)
    axes[0].grid(color="#E5E7EB", lw=0.8)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    # Panel (b): SSIM
    axes[1].plot(ratios, ssim_g, "-s", color=RUST, lw=2.0, ms=5.5, label="全局 8× 潜空间修复")
    axes[1].plot(ratios, ssim_r, "-D", color=NAVY, lw=2.2, ms=5.5, label="自适应局部 ROI 重聚焦")
    axes[1].set_ylim(0.72, 0.92)
    axes[1].set_xlim(-0.1, 6.5)
    axes[1].set_xlabel("目标与投射阴影面积占比 (%)", fontsize=9.0)
    axes[1].set_ylabel("局部上下文 RGB SSIM (↑)", fontsize=9.0)
    axes[1].set_title("(b) 真实建筑与场景结构相似度", fontsize=10.0, fontweight="bold", pad=7)
    axes[1].legend(fontsize=8.0, loc="lower left", frameon=True)
    axes[1].grid(color="#E5E7EB", lw=0.8)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    # Panel (c): Shadow L1
    axes[2].plot(ratios, sh_g, "-s", color=RUST, lw=2.0, ms=5.5, label="全局 8× 潜空间修复")
    axes[2].plot(ratios, sh_r, "-D", color=AMBER, lw=2.2, ms=5.5, label="自适应局部 ROI 重聚焦")
    axes[2].set_xlim(-0.1, 6.5)
    axes[2].set_xlabel("目标与投射阴影面积占比 (%)", fontsize=9.0)
    axes[2].set_ylabel("投射阴影区平均绝对误差 L1 (↓)", fontsize=9.0)
    axes[2].set_title("(c) 真实光照投射阴影修复误差", fontsize=10.0, fontweight="bold", pad=7)
    axes[2].legend(fontsize=8.0, loc="lower right", frameon=True)
    axes[2].grid(color="#E5E7EB", lw=0.8)
    axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

    out = FIG_DIR / "fig2_refocus_scaling_law.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def make_fig3(rgb_frames, final_fields_demo):
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.4), constrained_layout=True)

    # Row 1: 4 key drone fly-by frames on real building.jpg
    for idx, (t_step, fr) in enumerate(rgb_frames):
        axes[0, idx].imshow(np.clip(fr, 0.0, 1.0))
        axes[0, idx].set_title(f"校园建筑航拍帧 t = {t_step}", fontsize=9.4, fontweight="bold", pad=5)
        axes[0, idx].set_xticks([]); axes[0, idx].set_yticks([])

    # Row 2: 4 warping operators' noise field at t=15
    noise_specs = [
        ("naive_bilinear", "朴素双线性（方差塌缩 91%）"),
        ("nearest_neighbor", "最近邻（缩放块状重复）"),
        ("zscore_bilinear", "Z-Score 双线性（低通成团）"),
        ("innov_whitened_grw", "VarPres-GRW（保持白噪声）"),
    ]
    for idx, (key, title) in enumerate(noise_specs):
        axes[1, idx].imshow(final_fields_demo[key], cmap="gray", vmin=-2.4, vmax=2.4, interpolation="nearest")
        axes[1, idx].set_title(title, fontsize=9.0, fontweight="bold" if idx == 3 else "normal", pad=5)
        axes[1, idx].set_xticks([]); axes[1, idx].set_yticks([])

    out = FIG_DIR / "fig3_drone_flyby_noise_visual.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def make_fig4(cam_curves):
    fs = np.arange(len(cam_curves["naive_bilinear"]["var"]))
    styles = [
        ("naive_bilinear", "朴素双线性扭曲", RUST, "-o"),
        ("nearest_neighbor", "最近邻扭曲", AMBER, "-s"),
        ("zscore_bilinear", "Z-Score 双线性", "#2563EB", "-^"),
        ("innov_whitened_grw", "VarPres-GRW（本文）", TEAL, "-D"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    for m, lbl, col, mk in styles:
        axes[0].plot(fs, cam_curves[m]["var"], mk, color=col, lw=1.9, ms=4.2, label=lbl)
        axes[1].plot(fs, cam_curves[m]["lag1"], mk, color=col, lw=1.9, ms=4.2, label=lbl)
        axes[2].plot(fs, cam_curves[m]["flat"], mk, color=col, lw=1.9, ms=4.2, label=lbl)

    axes[0].axhline(1.0, color="#374151", ls="--", lw=1.0, label="理想 $\\mathcal{N}(0,1)$")
    axes[0].set_ylim(-0.02, 1.12)
    axes[0].set_xlabel("无人机航拍帧序 t", fontsize=9.0)
    axes[0].set_ylabel("噪声边际方差 $\\hat{\\sigma}^2$", fontsize=9.0)
    axes[0].set_title("(a) 16帧边际方差漂移曲线", fontsize=10.0, fontweight="bold", pad=7)
    axes[0].legend(fontsize=7.8, loc="lower left", frameon=True)
    axes[0].grid(color="#E5E7EB", lw=0.8)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    axes[1].axhline(0.0, color="#374151", ls="--", lw=1.0)
    axes[1].set_ylim(-0.05, 0.94)
    axes[1].set_xlabel("无人机航拍帧序 t", fontsize=9.0)
    axes[1].set_ylabel("滞后一阶空间自相关 $\\hat{\\rho}_1$ (↓ 理想 0)", fontsize=9.0)
    axes[1].set_title("(b) 诱导空间自相关累积曲线", fontsize=10.0, fontweight="bold", pad=7)
    axes[1].legend(fontsize=7.8, loc="upper left", frameon=True)
    axes[1].grid(color="#E5E7EB", lw=0.8)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    axes[2].axhline(0.562, color="#374151", ls="--", lw=1.0, label="白噪声基准 (0.562)")
    axes[2].set_ylim(0.02, 0.62)
    axes[2].set_xlabel("无人机航拍帧序 t", fontsize=9.0)
    axes[2].set_ylabel("二维频谱平坦度 / Wiener 熵 (↑)", fontsize=9.0)
    axes[2].set_title("(c) 二维频谱白噪声保真度", fontsize=10.0, fontweight="bold", pad=7)
    axes[2].legend(fontsize=7.6, loc="lower left", frameon=True)
    axes[2].grid(color="#E5E7EB", lw=0.8)
    axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

    out = FIG_DIR / "fig4_cameranoise_drift_curves.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def main():
    scenes = load_real_scenes()
    refocus_res, showcase = run_real_scene_refocus_benchmark(scenes)
    cam_summary, cam_curves, rgb_frames, final_fields_demo = run_drone_flyby_cameranoise(scenes["building.jpg"])
    for p in [
        make_fig1(showcase),
        make_fig2(refocus_res),
        make_fig3(rgb_frames, final_fields_demo),
        make_fig4(cam_curves),
    ]:
        print("Saved:", p)


if __name__ == "__main__":
    main()
