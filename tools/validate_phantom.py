"""実機ファントムでの検証: 高線量画像から模擬した低線量画像を、実際の低線量画像と比較する.

    python tools/validate_phantom.py HIGH_DIR LOW_DIR --first 80 --last 220 --out docs
    python tools/validate_phantom.py PHANTOM_DIR --first 80 --last 220      (1フォルダに2シリーズ)

水ファントム (挿入物があってもよい) を想定。指定範囲のスライスについて
  - 高線量(実機) / 低線量(模擬) / 低線量(実機) の CT値・ノイズSD (中心/辺縁)
  - 挿入物の CT値
  - 半径ごとのノイズSD
  - NPS (ノイズパワースペクトル)
を計算し、図と JSON を出力する。ノイズは「各スライス − 全スライス平均画像」として
z方向に一定な構造 (挿入物・リング・カッピング等) を除いて評価する.
必要: scipy (pip install scipy)
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from ctlowdose import core

PALETTE = {"high": "#4C78A8", "sim": "#E45756", "low": "#54A24B"}
KINDS = ("high", "sim", "low")


def load_stack(series, first, last):
    dss, imgs = [], []
    for p in series.paths[first:last + 1]:
        ds, hu = core.read_slice(p)
        dss.append(ds)
        imgs.append(hu)
    return dss, np.stack(imgs)


def phantom_geometry(mean_img):
    #寝台などを除くため最大の連結成分をファントムとする
    lab, n = ndimage.label(mean_img > -500)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    ph = ndimage.binary_fill_holes(lab == (np.argmax(sizes) + 1))
    yy, xx = np.nonzero(ph)
    return float(yy.mean()), float(xx.mean()), float(np.sqrt(ph.sum() / np.pi))


def water_mask(mean_img, cy, cx, r, tol=40, margin=4):
    #水 (|HU|<tol) の領域。挿入物・外壁の境界から margin 画素離す
    m = (np.abs(mean_img) < tol) & core.circle_mask(mean_img.shape, cy, cx, 0.92 * r)
    return ndimage.binary_erosion(m, iterations=margin)


def find_inserts(mean_img, cy, cx, r, min_area=200):
    lab, n = ndimage.label((np.abs(mean_img) > 60) & core.circle_mask(mean_img.shape, cy, cx, 0.9 * r))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < min_area:
            continue
        y, x = np.nonzero(m)
        out.append((float(y.mean()), float(x.mean()), float(0.7 * np.sqrt(m.sum() / np.pi))))   #境界を避けて縮小
    return sorted(out, key=lambda t: float(mean_img[core.circle_mask(mean_img.shape, *t)].mean()))


def noise_rois(water, cy, cx, r):
    #中心 + 半径0.35r/0.65r の8方向に候補を置き、水領域に完全に入るものを使う
    rad = 0.1 * r
    rois = {"center": (cy, cx, rad)}
    for f in (0.35, 0.65):
        for k in range(8):
            th = np.pi / 4 * k
            rois[f"r{f:.2f}_{k * 45}deg"] = (cy - f * r * np.cos(th), cx + f * r * np.sin(th), rad)
    return {k: v for k, v in rois.items() if water[core.circle_mask(water.shape, *v)].all()}


def noise_stack(stack):
    #z方向に一定な構造を除いたノイズ (分散が (n-1)/n 倍になる分を補正)
    n = len(stack)
    return (stack - stack.mean(axis=0)) * np.sqrt(n / (n - 1))


def roi_stats(stack, noise, rois):
    out = {}
    for name, roi in rois.items():
        m = core.circle_mask(stack.shape[1:], *roi)
        out[name] = {"mean": float(stack[:, m].mean()), "sd": float(np.sqrt(noise[:, m].var(axis=1).mean()))}
    return out


def radial_sd(noise, water, cy, cx, r, nbins=14):
    yy, xx = np.mgrid[:noise.shape[1], :noise.shape[2]]
    rr = np.hypot(yy - cy, xx - cx) / r
    edges = np.linspace(0, 0.9, nbins + 1)
    xs, sds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rr >= lo) & (rr < hi) & water
        if m.sum() < 200:
            continue
        xs.append(0.5 * (lo + hi))
        sds.append(float(np.sqrt(noise[:, m].var(axis=1).mean())))
    return np.array(xs), np.array(sds)


def nps_square(water, cy, cx, size):
    #中心から上方向へずらしながら、水領域に完全に入る size×size の正方形を探す
    for dy in range(0, int(cy)):
        y0, x0 = int(round(cy)) - dy - size // 2, int(round(cx)) - size // 2
        if y0 < 0:
            break
        if water[y0:y0 + size, x0:x0 + size].all():
            return y0, x0
    raise ValueError("NPS用の均一な領域が見つかりません。--nps-size を小さくしてください")


def nps_radial(noise, y0, x0, size, pixel_mm):
    patches = noise[:, y0:y0 + size, x0:x0 + size]
    patches = patches - patches.mean(axis=(1, 2), keepdims=True)
    nps2d = (np.abs(np.fft.fftshift(np.fft.fft2(patches), axes=(1, 2))) ** 2).mean(axis=0)
    nps2d *= pixel_mm ** 2 / (size * size)                         #[HU² mm²]
    f = np.fft.fftshift(np.fft.fftfreq(size, d=pixel_mm))          #[1/mm]
    fy, fx = np.meshgrid(f, f, indexing="ij")
    fr = np.hypot(fy, fx)
    df = f[1] - f[0]
    bins = np.arange(0, f.max() + df, df)
    idx = np.digitize(fr.ravel(), bins)
    radial = np.array([nps2d.ravel()[idx == i].mean() for i in range(1, len(bins))])
    return 0.5 * (bins[:-1] + bins[1:]), radial


def pick_series(dirs):
    if len(dirs) == 2:
        hi, lo = core.scan_folder(dirs[0])[0], core.scan_folder(dirs[1])[0]
    else:
        ss = core.scan_folder(dirs[0])
        if len(ss) != 2:
            raise SystemExit(f"フォルダ内のシリーズ数が {len(ss)} です (2つ必要)")
        hi, lo = sorted(ss, key=lambda s: -s.mAs[0])
    if lo.mAs[0] >= hi.mAs[0]:
        hi, lo = lo, hi
    return hi, lo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", help="HIGH_DIR LOW_DIR、または2シリーズを含む1フォルダ")
    ap.add_argument("--first", type=int, required=True, help="解析する最初のスライス番号 (0始まり, z順)")
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--nps-size", type=int, default=96)
    ap.add_argument("--window", type=int, nargs=2, default=[400, 40], metavar=("WW", "WL"))
    ap.add_argument("--out", default="docs")
    ap.add_argument("--prefix", default="validation_phantom")
    args = ap.parse_args(argv)

    s_hi, s_lo = pick_series(args.dirs)
    if len(s_hi.paths) != len(s_lo.paths) or abs(s_hi.positions[args.first] - s_lo.positions[args.first]) > 0.01:
        raise SystemExit("2シリーズのスライス位置が一致しません")
    mAs_hi, mAs_lo = s_hi.mAs[args.first], s_lo.mAs[args.first]
    a = mAs_lo / mAs_hi
    print(f"高線量 {mAs_hi:g} mAs → 低線量 {mAs_lo:g} mAs (x{a:.3g})  kernel {s_hi.kernel}")

    dss, hi = load_stack(s_hi, args.first, args.last)
    _, lo = load_stack(s_lo, args.first, args.last)
    pixel_mm = float(dss[0].PixelSpacing[0])
    L = pixel_mm / 10
    mean_hi = hi.mean(axis=0)
    cy, cx, r = phantom_geometry(mean_hi)
    water = water_mask(mean_hi, cy, cx, r)
    rois = noise_rois(water, cy, cx, r)
    inserts = find_inserts(mean_hi, cy, cx, r)
    print(f"ファントム中心 ({cy:.1f}, {cx:.1f}) 直径 {2 * r * pixel_mm / 10:.1f} cm  ノイズROI {len(rois)}個  挿入物 {len(inserts)}個")

    #校正: 高線量画像の水ROIで photons_per_mAs を決める (範囲内の3スライス)
    calib_idx = [len(hi) * k // 4 for k in (1, 2, 3)]
    masks = [core.circle_mask(hi.shape[1:], *roi) for roi in rois.values()]
    cfg = core.SimConfig()
    with core.Simulator(cfg, kvp=s_hi.kvp) as sim:
        res = sim.calibrate([core.CalibrationSample(hi[i], L, mAs_hi, masks) for i in calib_idx], log=print)
        cfg.photons_per_mAs = res.photons_per_mAs
    with core.Simulator(cfg, kvp=s_hi.kvp) as sim:
        sim_lo = np.stack([sim.simulate(img, L, mAs_hi, a) for img in hi])
        mu_w = sim.mu_water

    stacks = {"high": hi, "sim": sim_lo, "low": lo}
    noises = {k: noise_stack(v) for k, v in stacks.items()}
    labels = {"high": f"real {mAs_hi:g} mAs", "sim": f"simulated {mAs_lo:g} mAs", "low": f"real {mAs_lo:g} mAs"}

    stats = {k: roi_stats(stacks[k], noises[k], rois) for k in KINDS}
    ins_stats = {k: roi_stats(stacks[k], noises[k], {f"insert{i + 1}": t for i, t in enumerate(inserts)}) for k in KINDS}
    radial = {k: radial_sd(noises[k], water, cy, cx, r) for k in KINDS}
    y0, x0 = nps_square(water, cy, cx, args.nps_size)
    nps = {k: nps_radial(noises[k], y0, x0, args.nps_size, pixel_mm) for k in KINDS}

    def pooled_sd(k, names):
        return float(np.sqrt(np.mean([stats[k][n]["sd"] ** 2 for n in names])))

    inner_names = [n for n in rois if n == "center" or n.startswith("r0.35")]
    outer_names = [n for n in rois if n.startswith("r0.65")]
    summary = {
        "high": os.path.basename(os.path.dirname(s_hi.paths[0])), "slices": [args.first, args.last],
        "mAs_high": mAs_hi, "mAs_low": mAs_lo, "dose_ratio": a,
        "kvp": s_hi.kvp, "kernel": s_hi.kernel, "manufacturer": s_hi.manufacturer,
        "slice_thickness_mm": float(dss[0].get("SliceThickness", 0) or 0), "pixel_mm": pixel_mm,
        "mu_water": mu_w, "phantom_diameter_cm": 2 * r * pixel_mm / 10,
        "photons_per_mAs": res.photons_per_mAs, "calibration_converged": res.converged,
        "noise_rois": {k: list(v) for k, v in rois.items()},
        "sd_inner": {k: pooled_sd(k, inner_names) for k in KINDS},
        "sd_outer": {k: pooled_sd(k, outer_names) for k in KINDS},
        "sd_all": {k: pooled_sd(k, list(rois)) for k in KINDS},
        "water_mean": {k: float(np.mean([stats[k][n]["mean"] for n in rois])) for k in KINDS},
        "inserts": {k: ins_stats[k] for k in KINDS},
        "nps_mean_freq": {k: float((nps[k][0] * nps[k][1]).sum() / nps[k][1].sum()) for k in KINDS},
        "roi": stats,
    }
    for k in KINDS:
        ins_txt = " ".join(f"{v['mean']:.0f}" for v in ins_stats[k].values())
        print(f"{labels[k]:22s} 水 {summary['water_mean'][k]:6.1f} HU  SD内側 {summary['sd_inner'][k]:5.2f}  "
              f"SD外側 {summary['sd_outer'][k]:5.2f}  NPS平均周波数 {summary['nps_mean_freq'][k]:.3f} /mm  挿入物 {ins_txt}")
    ratio_real = summary["sd_all"]["low"] / summary["sd_all"]["high"]
    ratio_sim = summary["sd_all"]["sim"] / summary["sd_all"]["high"]
    summary["sd_ratio"] = {"real": ratio_real, "sim": ratio_sim, "theory": float(1 / np.sqrt(a))}
    print(f"SD比 (低/高) 実機 {ratio_real:.3f}  模擬 {ratio_sim:.3f}  理論 {1 / np.sqrt(a):.3f}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, args.prefix + ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    #図1: 画像比較 (全体 + 拡大)
    k_mid = len(hi) // 2
    ww, wl = args.window
    vmin, vmax = wl - ww / 2, wl + ww / 2
    half = int(0.3 * r)
    zy, zx = int(cy), int(cx - 0.25 * r)          #挿入物を含む領域を拡大
    pad = int(0.06 * r)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.4))
    for j, k in enumerate(KINDS):
        img = stacks[k][k_mid]
        axes[0, j].imshow(img[int(cy - r - pad):int(cy + r + pad), int(cx - r - pad):int(cx + r + pad)],
                          cmap="gray", vmin=vmin, vmax=vmax)
        axes[0, j].add_patch(plt.Rectangle((zx - half - (cx - r - pad), zy - half - (cy - r - pad)), 2 * half, 2 * half,
                                           fill=False, ec="#F2C14E", lw=1))
        axes[0, j].set_title(f"{labels[k]}\nnoise SD {summary['sd_all'][k]:.1f} HU", fontsize=11)
        axes[1, j].imshow(img[zy - half:zy + half, zx - half:zx + half], cmap="gray", vmin=vmin, vmax=vmax)
        for ax in axes[:, j]:
            ax.set_axis_off()
    fig.suptitle(f"{s_hi.manufacturer} {s_hi.kernel}, {summary['slice_thickness_mm']:g} mm, W{ww}/L{wl}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, args.prefix + "_images.png"), dpi=100)
    plt.close(fig)

    #図2: 半径方向のSD と NPS
    trapezoid = getattr(np, "trapezoid", None) or np.trapz     #NumPy 2 で改名
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for k in KINDS:
        x, sd = radial[k]
        axes[0].plot(x, sd, "-o", ms=3, color=PALETTE[k], label=labels[k])
        f, p = nps[k]
        axes[1].plot(f, p, color=PALETTE[k], label=labels[k])
        axes[2].plot(f, p / trapezoid(p, f), color=PALETTE[k], label=labels[k])
    axes[0].set(xlabel="radius / phantom radius", ylabel="noise SD [HU]", title="Noise SD vs. radius (water)")
    axes[1].set(xlabel="spatial frequency [1/mm]", ylabel="NPS [HU² mm²]", title="Noise power spectrum")
    axes[2].set(xlabel="spatial frequency [1/mm]", ylabel="normalized NPS", title="Normalized NPS (texture)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, args.prefix + "_noise.png"), dpi=100)
    plt.close(fig)
    print("saved:", os.path.join(args.out, args.prefix + "_*.png"))


if __name__ == "__main__":
    main()
