"""Deterministic synthetic test clips with ground-truth alpha and thin-prop masks.

Benchmarks must be reproducible on any machine without client footage. Each clip
contains three deliberately hard elements for video matting models:
  1. A fast, thin moving prop (limb-sized rod) that models tend to drop on frames.
  2. Fine high-contrast strands around the subject's head.
  3. A foreground occluder bar that crosses in front of the subject mid-clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class SyntheticClip:
    frames: np.ndarray  # float32 (N, H, W, 3) in [0, 1], RGB
    gt_alpha: np.ndarray  # float32 (N, H, W) in [0, 1]
    thin_alpha: np.ndarray  # float32 (N, H, W) in [0, 1] alpha of the thin prop only


def generate_clip(
    n_frames: int = 24,
    width: int = 960,
    height: int = 540,
    seed: int = 7,
) -> SyntheticClip:
    """Generate a deterministic RGB clip with ground-truth and thin-prop alpha."""
    rng = np.random.default_rng(seed)
    phase0 = float(rng.uniform(0, np.pi))

    scale = 2
    w2, h2 = width * scale, height * scale
    frames = np.empty((n_frames, height, width, 3), dtype=np.float32)
    gt_alpha = np.empty((n_frames, height, width), dtype=np.float32)
    thin_alpha = np.empty((n_frames, height, width), dtype=np.float32)

    # Static background drawn at target resolution.
    bg_small_img = Image.new("RGB", (width, height))
    draw_b = ImageDraw.Draw(bg_small_img)
    for y in range(0, height, 2):
        t = y / max(1, height - 1)
        draw_b.rectangle([0, y, width, y + 1], fill=(int(28 + 55 * t), int(32 + 40 * (1 - t)), int(45 + 50 * t)))
    for x in range(0, width, 32):
        draw_b.line([(x, 0), (x, height)], fill=(62, 70, 88), width=1)
    for y in range(0, height, 24):
        draw_b.line([(0, y), (width, y)], fill=(62, 70, 88), width=1)
    bg_small = np.asarray(bg_small_img, dtype=np.float32) / 255.0

    for f in range(n_frames):
        t_norm = f / max(1, n_frames - 1)
        fg2 = bg_small_img.resize((w2, h2), Image.Resampling.NEAREST)
        d_fg = ImageDraw.Draw(fg2)
        gt_mask = Image.new("L", (w2, h2), 0)
        d_gt = ImageDraw.Draw(gt_mask)

        # Person-like torso and head.
        cx = int((0.30 + 0.40 * t_norm) * w2)
        cy = int((0.56 + 0.03 * np.sin(t_norm * 12.0)) * h2)
        body_rx, body_ry = int(0.085 * w2), int(0.22 * h2)
        for draw, color in ((d_fg, (168, 112, 78)), (d_gt, 255)):
            draw.ellipse([cx - body_rx, cy - body_ry, cx + body_rx, cy + body_ry], fill=color)

        head_cy = cy - body_ry - int(0.075 * h2)
        head_r = int(0.055 * w2)
        for draw, color in ((d_fg, (192, 146, 112)), (d_gt, 255)):
            draw.ellipse([cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r], fill=color)

        # Fine strands around the head.
        for k in range(-7, 8):
            x0 = cx + k * head_r // 7
            sway = int(10 * np.sin(f * 0.9 + k))
            seg = [(x0, head_cy - head_r + 6), (x0 + sway, head_cy - int(head_r * 1.55))]
            d_fg.line(seg, fill=(235, 230, 215), width=2)
            d_gt.line(seg, fill=255, width=2)

        # Fast, thin swinging prop.
        phase = t_norm * 2.0 * np.pi * 1.5 + phase0
        prop_angle = -0.5 + 1.3 * np.sin(phase)
        prop_len = int(0.24 * w2)
        px0, py0 = cx - int(0.04 * w2), cy - int(0.08 * h2)
        px1 = int(px0 + prop_len * np.cos(prop_angle))
        py1 = int(py0 - prop_len * np.sin(prop_angle) * 0.75)
        prop_mask = Image.new("L", (w2, h2), 0)
        dp = ImageDraw.Draw(prop_mask)
        prop_color = (int(210 + 30 * np.cos(phase)), 190, 90)
        d_fg.line([(px0, py0), (px1, py1)], fill=prop_color, width=12)
        dp.line([(px0, py0), (px1, py1)], fill=255, width=12)
        gt_arr = np.maximum(np.asarray(gt_mask, dtype=np.float32), np.asarray(prop_mask, dtype=np.float32))
        gt_mask = Image.fromarray(gt_arr.astype(np.uint8))

        # Foreground occluder bar crossing mid-clip.
        ox = int((-0.2 + 1.4 * t_norm) * w2)
        bar_w = int(0.06 * w2)
        if -bar_w < ox < w2:
            for draw, color in ((d_fg, (36, 44, 58)), (d_gt, 255)):
                draw.rectangle([ox - bar_w, 0, ox, h2], fill=color)

        alpha_small = np.asarray(
            gt_mask.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
        ) / 255.0
        thin_small = np.asarray(
            prop_mask.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
        ) / 255.0
        fg_small = np.asarray(fg2.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

        frames[f] = fg_small * alpha_small[..., None] + bg_small * (1.0 - alpha_small[..., None])
        gt_alpha[f] = alpha_small
        thin_alpha[f] = thin_small

    return SyntheticClip(frames=frames, gt_alpha=gt_alpha, thin_alpha=thin_alpha)
