#!/usr/bin/env python3
"""
Ramachandran analysis pipeline.

Usage:
  python rama_pipeline.py input.pdb prefix --chem-data-dir /path/to/rotarama_data --out-dir results --keep-raw

Outputs in --out-dir (default current directory):
  prefix.png, prefix_compact.png, five per-region PNGs,
  prefix_rama_multi.csv, prefix_residue_outlier.csv, prefix_rama_metrics.csv.
  With --keep-raw: prefix_phenix_raw.txt.

Frame assumption: preprocessed single-chain PDB with monotonically increasing
residue numbers within each frame, resetting between frames. This is not a
general MODEL-aware PDB parser. Scientific analysis logic is retained from the
user-provided script; this public candidate adds portable configuration only.
"""

import sys, os, re, argparse, subprocess, warnings, time
from collections import defaultdict
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

try:
    from scipy.interpolate import griddata
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[警告] 未找到 scipy，请运行: conda install scipy -y")


# ══════════════════════════════════════════════════════════════════════════════
# 配置
# ══════════════════════════════════════════════════════════════════════════════

# Supply the data directory from your own licensed/local Phenix installation.
CHEM_DATA_DIR = os.environ.get('PHENIX_ROTARAMA_DATA', '')
DATA_FILES = {
    'General': os.path.join(CHEM_DATA_DIR, 'rama8000-general-noGPIVpreP.data'),
    'Ile-Val': os.path.join(CHEM_DATA_DIR, 'rama8000-ileval-nopreP.data'),
    'GLY':     os.path.join(CHEM_DATA_DIR, 'rama8000-gly-sym.data'),
    'PRE-PRO': os.path.join(CHEM_DATA_DIR, 'rama8000-prepro-noGP.data'),
    'PRO':     os.path.join(CHEM_DATA_DIR, 'rama8000-transpro.data'),
}

THRESH_FAVORED  = 0.02
THRESH_ALLOWED  = 0.0005
GRID_RES        = 1.0
PANEL_ORDER     = ['General', 'Ile-Val', 'GLY', 'PRE-PRO', 'PRO']
QUALITY_THRESH  = 2.0   # outlier% 低于此值视为通过


# ══════════════════════════════════════════════════════════════════════════════
# Step 1：运行 phenix.ramalyze
# ══════════════════════════════════════════════════════════════════════════════

def run_ramalyze(pdb_path, out_txt, phenix_cmd='phenix.ramalyze'):
    #print(f"  命令: {phenix_cmd} {pdb_path}")
    t0 = time.time()
    result = subprocess.run([phenix_cmd, pdb_path], capture_output=True, text=True)
    elapsed = time.time() - t0
    if result.returncode != 0 and not result.stdout:
        print(f"  ✗ 运行失败:\n{result.stderr[:500]}")
        sys.exit(1)
    with open(out_txt, 'w') as f:
        f.write(result.stdout)
    #print(f"  ✓ 完成（{elapsed:.1f}s），原始数据: {out_txt}")


# ══════════════════════════════════════════════════════════════════════════════
# Step 2：解析 ramalyze 输出（含帧检测）
# ══════════════════════════════════════════════════════════════════════════════

REGION_MAP = {
    'general':              'General',
    'glycine':              'GLY',
    'pre-proline':          'PRE-PRO',
    'proline':              'PRO',
    'trans-proline':        'PRO',
    'cis-proline':          'PRO',
    'isoleucine or valine': 'Ile-Val',
    'ile or val':           'Ile-Val',
}

# 捕获 chain resnum resname score phi psi cls region
LINE_RE = re.compile(
    r'^\s*(\S+)\s+(\d+)\s+([A-Z]{3}):([\d.]+):'
    r'([+-]?\d+\.?\d*):([+-]?\d+\.?\d*):'
    r'(Favored|Allowed|OUTLIER):(.+)$',
    re.IGNORECASE
)
SUMMARY_RE = re.compile(
    r'SUMMARY:\s+(\d+)\s+Favored,\s+(\d+)\s+Allowed,\s+(\d+)\s+Outlier'
    r'\s+out\s+of\s+(\d+)', re.IGNORECASE
)

def _map_region(raw):
    key = raw.strip().lower()
    if key in REGION_MAP: return REGION_MAP[key]
    if 'gly' in key: return 'GLY'
    if 'pre' in key and 'pro' in key: return 'PRE-PRO'
    if 'pro' in key: return 'PRO'
    if 'ile' in key or 'val' in key: return 'Ile-Val'
    return 'General'


def parse_ramalyze(txt_path):
    """
    解析 phenix.ramalyze 原始输出。
    同时通过残基编号回退检测帧边界（方案B）。

    返回:
        all_records  : list of dict，每条残基记录
        frames       : list of list[dict]，按帧分组
        data         : dict，用于绘图的 phi/psi/cls 列表
        summary      : dict，SUMMARY 行解析结果
    """
    all_records = []
    summary     = {}

    with open(txt_path) as f:
        for line in f:
            m = SUMMARY_RE.search(line)
            if m:
                summary = dict(
                    favored=int(m.group(1)), allowed=int(m.group(2)),
                    outlier=int(m.group(3)), total=int(m.group(4))
                )
                continue
            m = LINE_RE.match(line)
            if not m: continue
            rec = dict(
                chain   = m.group(1),
                resnum  = int(m.group(2)),
                resname = m.group(3).upper(),
                score   = float(m.group(4)),
                phi     = float(m.group(5)),
                psi     = float(m.group(6)),
                cls     = m.group(7).upper(),
                region  = _map_region(m.group(8)),
                raw     = line.rstrip(),
            )
            all_records.append(rec)

    # ── 帧检测：残基编号回退 → 新帧 ────────────────────────────
    frames = []
    cur_frame = []
    prev_resnum = None
    for rec in all_records:
        rn = rec['resnum']
        if prev_resnum is not None and rn < prev_resnum:
            frames.append(cur_frame)
            cur_frame = []
        cur_frame.append(rec)
        prev_resnum = rn
    if cur_frame:
        frames.append(cur_frame)

    # ── 组装绘图用 data dict ─────────────────────────────────────
    data = {k: {'phi': [], 'psi': [], 'cls': []} for k in PANEL_ORDER}
    for rec in all_records:
        k = rec['region']
        data[k]['phi'].append(rec['phi'])
        data[k]['psi'].append(rec['psi'])
        data[k]['cls'].append(rec['cls'])

    return all_records, frames, data, summary


# ══════════════════════════════════════════════════════════════════════════════
# Step 3：写带帧标识的 rama_multi.txt
# ══════════════════════════════════════════════════════════════════════════════

def write_rama_multi(frames, out_path):
    out_path = out_path.replace('_rama_multi.txt', '_rama_multi.csv')
    n_total  = len(frames)
    with open(out_path, 'w') as f:
        f.write("frame,chain,resnum,resname,score,phi,psi,classification,type\n")
        for i, frame in enumerate(frames, 1):
            for rec in frame:
                f.write(
                    f"{i},{rec['chain']},{rec['resnum']},{rec['resname']},"
                    f"{rec['score']:.2f},{rec['phi']:.2f},{rec['psi']:.2f},"
                    f"{rec['cls']},{rec['region']}\n"
                )
    #print(f"  ✓ 帧数据: {out_path}  ({n_total} 帧)")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Step 4：写 residue_outlier.csv
# ══════════════════════════════════════════════════════════════════════════════

def write_residue_outlier_csv(all_records, out_path):
    """
    统计所有帧中 outlier 残基的氨基酸类型分布。
    分母 = 所有帧中 outlier 残基总次数。
    只输出有 outlier 的类型。
    """
    counts = defaultdict(int)
    for rec in all_records:
        if rec['cls'] == 'OUTLIER':
            counts[rec['resname']] += 1

    total_out = sum(counts.values())
    rows = sorted(counts.items(), key=lambda x: -x[1])

    with open(out_path, 'w') as f:
        f.write("residue,count,pct_of_outliers\n")
        for resname, cnt in rows:
            pct = 100.0 * cnt / total_out if total_out else 0.0
            f.write(f"{resname},{cnt},{pct:.2f}\n")
        f.write(f"TOTAL,{total_out},100.00\n")

    print(f"  ✓ Outlier 统计: {out_path}  ({len(rows)} 种氨基酸, 共 {total_out} 个 outlier)")


# ══════════════════════════════════════════════════════════════════════════════
# Step 5：写 rama_metrics.csv
# ══════════════════════════════════════════════════════════════════════════════

def write_metrics_csv(all_records, frames, summary, data, out_path):
    """
    全量统计指标，包含：
    - 基本计数与百分比
    - 逐帧 outlier/favored 率的 mean/std/median/p95/min/max
    - 通过率
    - 各区域 outlier 百分比（分母=该区域残基总数）
    - 常见 outlier 氨基酸 Top5
    """
    n_frames = len(frames)

    # ── 全局统计 ──────────────────────────────────────────────
    total_all = len(all_records)
    n_fav = sum(1 for r in all_records if r['cls'] == 'FAVORED')
    n_alw = sum(1 for r in all_records if r['cls'] == 'ALLOWED')
    n_out = sum(1 for r in all_records if r['cls'] == 'OUTLIER')
    pf_all = 100.0 * n_fav / total_all if total_all else 0
    pa_all = 100.0 * n_alw / total_all if total_all else 0
    po_all = 100.0 * n_out / total_all if total_all else 0

    # ── 逐帧统计 ──────────────────────────────────────────────
    frame_outlier_rates  = []
    frame_favored_rates  = []
    frame_allowed_rates  = []
    frame_sizes          = []
    for frame in frames:
        n  = len(frame)
        nf = sum(1 for r in frame if r['cls'] == 'FAVORED')
        na = sum(1 for r in frame if r['cls'] == 'ALLOWED')
        no = sum(1 for r in frame if r['cls'] == 'OUTLIER')
        frame_sizes.append(n)
        frame_outlier_rates.append(100.0 * no / n if n else 0)
        frame_favored_rates.append(100.0 * nf / n if n else 0)
        frame_allowed_rates.append(100.0 * na / n if n else 0)

    def _stats(arr):
        a = np.array(arr)
        return dict(
            mean   = float(np.mean(a)),
            std    = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            median = float(np.median(a)),
            p95    = float(np.percentile(a, 95)),
            p05    = float(np.percentile(a, 5)),
            mn     = float(np.min(a)),
            mx     = float(np.max(a)),
        )

    out_stats = _stats(frame_outlier_rates)
    fav_stats = _stats(frame_favored_rates)
    alw_stats = _stats(frame_allowed_rates)

    n_pass_out = sum(1 for r in frame_outlier_rates if r < QUALITY_THRESH)
    n_res_per_frame = int(np.median(frame_sizes)) if frame_sizes else 0

    # ── 各区域统计 ─────────────────────────────────────────────
    region_stats = {}
    for k in PANEL_ORDER:
        recs = [r for r in all_records if r['region'] == k]
        n_r  = len(recs)
        n_rf = sum(1 for r in recs if r['cls'] == 'FAVORED')
        n_ra = sum(1 for r in recs if r['cls'] == 'ALLOWED')
        n_ro = sum(1 for r in recs if r['cls'] == 'OUTLIER')
        region_stats[k] = dict(
            n=n_r,
            n_fav=n_rf, n_alw=n_ra, n_out=n_ro,
            pct_fav=100.0*n_rf/n_r if n_r else 0,
            pct_alw=100.0*n_ra/n_r if n_r else 0,
            pct_out=100.0*n_ro/n_r if n_r else 0,
        )

    # ── Outlier 氨基酸 Top5 ────────────────────────────────────
    out_counts = defaultdict(int)
    for r in all_records:
        if r['cls'] == 'OUTLIER':
            out_counts[r['resname']] += 1
    top5 = sorted(out_counts.items(), key=lambda x: -x[1])[:5]

    # ── 写 CSV ────────────────────────────────────────────────
    rows = [
        ("# === 基本信息 ===",                ""),
        ("n_frames",                          n_frames),
        ("n_residues_per_frame",              n_res_per_frame),
        ("total_residues",                    total_all),
        ("",                                  ""),
        ("# === 全局分类计数 ===",             ""),
        ("favored_count",                     n_fav),
        ("favored_pct",                       f"{pf_all:.3f}"),
        ("allowed_count",                     n_alw),
        ("allowed_pct",                       f"{pa_all:.3f}"),
        ("outlier_count",                     n_out),
        ("outlier_pct",                       f"{po_all:.3f}"),
        ("",                                  ""),
        ("# === 逐帧 Outlier 率 (%) ===",     ""),
        ("outlier_rate_mean_pct",             f"{out_stats['mean']:.3f}"),
        ("outlier_rate_std_pct",              f"{out_stats['std']:.3f}"),
        ("outlier_rate_median_pct",           f"{out_stats['median']:.3f}"),
        ("outlier_rate_p05_pct",              f"{out_stats['p05']:.3f}"),
        ("outlier_rate_p95_pct",              f"{out_stats['p95']:.3f}"),
        ("outlier_rate_min_pct",              f"{out_stats['mn']:.3f}"),
        ("outlier_rate_max_pct",              f"{out_stats['mx']:.3f}"),
        ("",                                  ""),
        ("# === 逐帧 Favored 率 (%) ===",     ""),
        ("favored_rate_mean_pct",             f"{fav_stats['mean']:.3f}"),
        ("favored_rate_std_pct",              f"{fav_stats['std']:.3f}"),
        ("favored_rate_median_pct",           f"{fav_stats['median']:.3f}"),
        ("favored_rate_p05_pct",              f"{fav_stats['p05']:.3f}"),
        ("favored_rate_p95_pct",              f"{fav_stats['p95']:.3f}"),
        ("favored_rate_min_pct",              f"{fav_stats['mn']:.3f}"),
        ("favored_rate_max_pct",              f"{fav_stats['mx']:.3f}"),
        ("",                                  ""),
        ("# === 逐帧 Allowed 率 (%) ===",     ""),
        ("allowed_rate_mean_pct",             f"{alw_stats['mean']:.3f}"),
        ("allowed_rate_std_pct",              f"{alw_stats['std']:.3f}"),
        ("allowed_rate_median_pct",           f"{alw_stats['median']:.3f}"),
        ("",                                  ""),
        ("# === 质量通过率 ===",               ""),
        ("quality_threshold_outlier_pct",     QUALITY_THRESH),
        ("n_frames_pass_outlier",             n_pass_out),
        ("n_frames_total",                    n_frames),
        ("pass_rate_outlier_pct",             f"{100.0*n_pass_out/n_frames:.1f}" if n_frames else "N/A"),
        ("",                                  ""),
        ("# === 各区域统计 ===",               ""),
    ]

    # 各区域详细
    region_label = {
        'General': 'general',
        'Ile-Val': 'ile_val',
        'GLY':     'gly',
        'PRE-PRO': 'pre_pro',
        'PRO':     'pro',
    }
    for k in PANEL_ORDER:
        s  = region_stats[k]
        lb = region_label[k]
        rows += [
            (f"n_{lb}",              s['n']),
            (f"favored_pct_{lb}",   f"{s['pct_fav']:.3f}"),
            (f"allowed_pct_{lb}",   f"{s['pct_alw']:.3f}"),
            (f"outlier_pct_{lb}",   f"{s['pct_out']:.3f}"),
            (f"n_outlier_{lb}",     s['n_out']),
            ("",                    ""),
        ]

    # Top5 outlier 氨基酸
    rows.append(("# === Outlier 氨基酸 Top5 ===", ""))
    for i, (resname, cnt) in enumerate(top5, 1):
        pct = 100.0 * cnt / n_out if n_out else 0
        rows.append((f"top{i}_outlier_resname",  resname))
        rows.append((f"top{i}_outlier_count",    cnt))
        rows.append((f"top{i}_outlier_pct",      f"{pct:.2f}"))

    with open(out_path, 'w') as f:
        f.write("metric,value\n")
        for metric, value in rows:
            if metric.startswith("#"):
                f.write(f"\n{metric}\n")
            else:
                f.write(f"{metric},{value}\n")

    #print(f"  ✓ 统计指标: {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Step 6：加载 Top8000 背景数据
# ══════════════════════════════════════════════════════════════════════════════

_DATA_CACHE = {}

def load_grid(region_key):
    if region_key in _DATA_CACHE:
        return _DATA_CACHE[region_key]
    path = DATA_FILES.get(region_key)
    if not path or not os.path.exists(path):
        _DATA_CACHE[region_key] = None
        return None
    raw     = np.loadtxt(path, comments='#')
    phi_pts = raw[:, 0]
    psi_pts = raw[:, 1]
    score   = raw[:, 2]
    xi = np.arange(-180, 180, GRID_RES)
    yi = np.arange(-180, 180, GRID_RES)
    Xi, Yi = np.meshgrid(xi, yi)
    method = 'linear' if HAS_SCIPY else 'nearest'
    Zi = griddata(np.column_stack([phi_pts, psi_pts]),
                  score, (Xi, Yi), method=method, fill_value=0.0)
    _DATA_CACHE[region_key] = (xi, yi, Zi)
    return (xi, yi, Zi)


# ══════════════════════════════════════════════════════════════════════════════
# Step 7：绘图（3×3 GridSpec）
# ══════════════════════════════════════════════════════════════════════════════

PANEL_CFG = {
    'General': dict(title='General',
        lc=['white','#ddeeff','#6baed6'], cc=['#4292c6','#08519c']),
    'Ile-Val': dict(title='Ile or Val',
        lc=['white','#ddeeff','#6baed6'], cc=['#4292c6','#08519c']),
    'GLY':     dict(title='Glycine',
        lc=['white','#feeac8','#fdae6b'], cc=['#f16913','#a63603']),
    'PRE-PRO': dict(title='Pre-Pro',
        lc=['white','#ddeeff','#6baed6'], cc=['#4292c6','#08519c']),
    'PRO':     dict(title='Proline',
        lc=['white','#e5f5e0','#74c476'], cc=['#41ab5d','#005a32']),
}

S_FAV = dict(c='#08306b', s=6,  alpha=0.60, linewidths=0, zorder=5)
S_ALW = dict(c='#2171b5', s=6,  alpha=0.28, linewidths=0, zorder=5)
S_OUT = dict(c='#cb181d', s=14, alpha=0.90,
             linewidths=0.6, edgecolors='#67000d', zorder=6)


def _draw_panel(ax, rkey, data, large=False):
    cfg = PANEL_CFG[rkey]
    ax.set_facecolor('white')

    grid = load_grid(rkey)
    if grid is not None:
        xi, yi, Zi = grid
        ax.contourf(xi, yi, Zi,
                    levels=[0, THRESH_ALLOWED, THRESH_FAVORED, Zi.max()+1e-9],
                    colors=cfg['lc'], extend='neither', zorder=1)
        ax.contour(xi, yi, Zi,
                   levels=[THRESH_ALLOWED, THRESH_FAVORED],
                   colors=cfg['cc'], linewidths=[0.6, 0.9], zorder=2)

    ax.axhline(0, color='black', lw=0.7, zorder=3)
    ax.axvline(0, color='black', lw=0.7, zorder=3)

    phis = np.array(data[rkey]['phi'])
    psis = np.array(data[rkey]['psi'])
    clss = np.array(data[rkey]['cls'])
    n_f = n_a = n_o = 0
    if len(phis):
        mf, ma, mo = clss=='FAVORED', clss=='ALLOWED', clss=='OUTLIER'
        sf = dict(S_FAV, s=7  if large else 5)
        sa = dict(S_ALW, s=7  if large else 5)
        so = dict(S_OUT, s=16 if large else 11)
        if mf.any(): ax.scatter(phis[mf], psis[mf], **sf)
        if ma.any(): ax.scatter(phis[ma], psis[ma], **sa)
        if mo.any(): ax.scatter(phis[mo], psis[mo], **so)
        n_f, n_a, n_o = int(mf.sum()), int(ma.sum()), int(mo.sum())

    fs_tick  = 12   if large else 10
    fs_label = 15  if large else 12
    fs_title = 18  if large else 14
    fs_stat  = 14 if large else 12

    ax.set_xlim(-180, 180); ax.set_ylim(-180, 180)
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-120, -60, 0, 60, 120])
    ax.tick_params(labelsize=fs_tick, direction='in', length=3)
    ax.set_xlabel('φ (°)', fontsize=fs_label)
    ax.set_ylabel('ψ (°)', fontsize=fs_label)
    ax.set_title(cfg['title'], fontsize=fs_title, fontweight='bold', pad=4)
    ax.grid(True, ls=':', lw=0.4, color='gray', alpha=0.4, zorder=0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)

    n_tot = len(phis)
    pf_k  = 100*n_f/n_tot if n_tot else 0
    po_k  = 100*n_o/n_tot if n_tot else 0
    ax.text(0.98, 0.02,
            f"n={n_tot}\nFav {pf_k:.1f}%\nOut {po_k:.2f}%" if n_tot else "n=0",
            transform=ax.transAxes, fontsize=fs_stat,
            va='bottom', ha='right', zorder=7,
            bbox=dict(boxstyle='round,pad=0.3', fc='white',
                      alpha=0.82, ec='#bbbbbb', lw=0.5))
    return n_f, n_a, n_o


def draw_plot(data, output_png, title):
    fig = plt.figure(figsize=(13, 11), facecolor='white')
    gs  = GridSpec(3, 3, figure=fig, wspace=0.30, hspace=0.38)

    ax_gen = fig.add_subplot(gs[0:2, 0:2])
    ax_gly = fig.add_subplot(gs[0, 2])
    ax_pro = fig.add_subplot(gs[1, 2])
    ax_ile = fig.add_subplot(gs[2, 0])
    ax_pp  = fig.add_subplot(gs[2, 1])
    ax_sum = fig.add_subplot(gs[2, 2])

# === 修改后的代码 ===
    total_f = total_a = total_o = 0
    for ax, rkey, large in [
        (ax_gen, 'General', True),
        (ax_gly, 'GLY',     False),
        (ax_ile, 'Ile-Val', False),
        (ax_pro, 'PRO',     False),
        (ax_pp,  'PRE-PRO', False),
    ]:
        nf, na, no = _draw_panel(ax, rkey, data, large=large)
        total_f += nf; total_a += na; total_o += no


    ax_sum.set_axis_off()
    total_all = total_f + total_a + total_o
    pf_all = 100*total_f/total_all if total_all else 0
    pa_all = 100*total_a/total_all if total_all else 0
    po_all = 100*total_o/total_all if total_all else 0

    ax_sum.text(0.06, 0.96,
        f"Summary\n{'─'*24}\n"
        f"{'Total':<9}{total_all:>7,}\n"
        f"{'Favored':<9}{total_f:>7,}  ({pf_all:.2f}%)\n"
        f"{'Allowed':<9}{total_a:>7,}  ({pa_all:.2f}%)\n"
        f"{'Outlier':<9}{total_o:>7,}  ({po_all:.2f}%)",
        transform=ax_sum.transAxes, fontsize=9,
        va='top', ha='left', fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', fc='#f8f9fa', ec='#cccccc', lw=1.0))

    ax_sum.legend(handles=[
        mpatches.Patch(color=S_FAV['c'], alpha=0.85, label=f'Favored ({total_f:,})'),
        mpatches.Patch(color=S_ALW['c'], alpha=0.45, label=f'Allowed ({total_a:,})'),
        mpatches.Patch(color=S_OUT['c'], alpha=0.90, label=f'Outlier ({total_o:,})'),
    ], loc='lower left', bbox_to_anchor=(0.05, 0.02),
       fontsize=9, framealpha=0.9, edgecolor='#cccccc',
       handlelength=1.2, handleheight=1.0)

    fig.suptitle(
        f'{title}\n'
        f'Favored: {pf_all:.2f}%   Allowed: {pa_all:.2f}%   '
        f'Outlier: {po_all:.2f}%   (n = {total_all:,})',
        fontsize=12, fontweight='bold', y=1.01)

    plt.savefig(output_png, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    #print(f"  ✓ 图像: {output_png}")


def draw_plot_compact(data, output_png, title):
    """新布局：2×4，Ile-Val 和 Pre-Pro 移至最右列，无 summary/legend。"""
    fig = plt.figure(figsize=(16, 8), facecolor='white')
    gs  = GridSpec(2, 4, figure=fig, wspace=0.18, hspace=0.15)

    ax_gen = fig.add_subplot(gs[0:2, 0:2])
    ax_gly = fig.add_subplot(gs[0, 2])
    ax_ile = fig.add_subplot(gs[0, 3])
    ax_pro = fig.add_subplot(gs[1, 2])
    ax_pp  = fig.add_subplot(gs[1, 3])

    # === 修改后的代码 ===
    total_f = total_a = total_o = 0
    for ax, rkey, large in [
        (ax_gen, 'General', True),
        (ax_gly, 'GLY',     False),
        (ax_ile, 'Ile-Val', False),
        (ax_pro, 'PRO',     False),
        (ax_pp,  'PRE-PRO', False),
    ]:
        nf, na, no = _draw_panel(ax, rkey, data, large=large)
        total_f += nf; total_a += na; total_o += no

        # --- 添加以下代码来专门去除 compact 图中小图的坐标轴 ---
        if not large:
            # 去除坐标轴上的数字
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            # 去除坐标轴的标题 (φ 和 ψ)
            ax.set_xlabel('')
            ax.set_ylabel('')
        # ----------------------------------------------------

    total_all = total_f + total_a + total_o
    pf_all = 100*total_f/total_all if total_all else 0
    pa_all = 100*total_a/total_all if total_all else 0
    po_all = 100*total_o/total_all if total_all else 0

    fig.suptitle(
        f'{title}\n'
        f'Favored: {pf_all:.2f}%   Allowed: {pa_all:.2f}%   '
        f'Outlier: {po_all:.2f}%   (n = {total_all:,})',
        fontsize=12, fontweight='bold', y=1.01)

    plt.savefig(output_png, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Step 8：单独输出每个分类图片
# ══════════════════════════════════════════════════════════════════════════════

# 文件名安全标签
PANEL_FNAME = {
    'General': 'General',
    'Ile-Val': 'IleVal',
    'GLY':     'GLY',
    'PRE-PRO': 'PrePro',
    'PRO':     'PRO',
}

def draw_single_panels(data, out_dir, safe_pfx):
    """为每个氨基酸分类单独输出一张图，无 legend。"""
    #print("  输出各分类单图...")
    for rkey in PANEL_ORDER:
        cfg = PANEL_CFG[rkey]

        fig, ax = plt.subplots(figsize=(5, 5), facecolor='white')
        ax.set_facecolor('white')

        # 背景密度
        grid = load_grid(rkey)
        if grid is not None:
            xi, yi, Zi = grid
            ax.contourf(xi, yi, Zi,
                        levels=[0, THRESH_ALLOWED, THRESH_FAVORED, Zi.max()+1e-9],
                        colors=cfg['lc'], extend='neither', zorder=1)
            ax.contour(xi, yi, Zi,
                       levels=[THRESH_ALLOWED, THRESH_FAVORED],
                       colors=cfg['cc'], linewidths=[0.6, 0.9], zorder=2)

        # 参考线
        ax.axhline(0, color='black', lw=0.7, zorder=3)
        ax.axvline(0, color='black', lw=0.7, zorder=3)

        # 散点
        phis = np.array(data[rkey]['phi'])
        psis = np.array(data[rkey]['psi'])
        clss = np.array(data[rkey]['cls'])
        n_f = n_a = n_o = 0
        if len(phis):
            mf, ma, mo = clss=='FAVORED', clss=='ALLOWED', clss=='OUTLIER'
            if mf.any(): ax.scatter(phis[mf], psis[mf], **dict(S_FAV, s=6))
            if ma.any(): ax.scatter(phis[ma], psis[ma], **dict(S_ALW, s=6))
            if mo.any(): ax.scatter(phis[mo], psis[mo], **dict(S_OUT, s=13))
            n_f, n_a, n_o = int(mf.sum()), int(ma.sum()), int(mo.sum())

        # 轴格式
        ax.set_xlim(-180, 180); ax.set_ylim(-180, 180)
        ax.set_xticks([-120, -60, 0, 60, 120])
        ax.set_yticks([-120, -60, 0, 60, 120])
        ax.tick_params(labelsize=9, direction='in', length=3)
        ax.set_xlabel('φ (°)', fontsize=11)
        ax.set_ylabel('ψ (°)', fontsize=11)
        ax.set_title(cfg['title'], fontsize=13, fontweight='bold', pad=5)
        ax.grid(True, ls=':', lw=0.4, color='gray', alpha=0.4, zorder=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)

        # 右下角统计标注
        n_tot = len(phis)
        pf_k  = 100*n_f/n_tot if n_tot else 0
        po_k  = 100*n_o/n_tot if n_tot else 0
        ax.text(0.98, 0.02,
                f"n={n_tot}\nFav {pf_k:.1f}%\nOut {po_k:.2f}%" if n_tot else "n=0",
                transform=ax.transAxes, fontsize=11,
                va='bottom', ha='right', zorder=7,
                bbox=dict(boxstyle='round,pad=0.3', fc='white',
                          alpha=0.82, ec='#bbbbbb', lw=0.5))

        fname  = PANEL_FNAME[rkey]
        out_p  = os.path.join(out_dir, f"{safe_pfx}_{fname}.png")
        plt.tight_layout()
        plt.savefig(out_p, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()
        #print(f"    ✓ {os.path.basename(out_p)}")


# ══════════════════════════════════════════════════════════════════════════════
# 终端打印摘要
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(all_records, frames, data, prefix):
    total = len(all_records)
    n_fav = sum(1 for r in all_records if r['cls'] == 'FAVORED')
    n_alw = sum(1 for r in all_records if r['cls'] == 'ALLOWED')
    n_out = sum(1 for r in all_records if r['cls'] == 'OUTLIER')
    pf = 100*n_fav/total if total else 0
    pa = 100*n_alw/total if total else 0
    po = 100*n_out/total if total else 0

    #print()
    #print("╔" + "═"*56 + "╗")
    #print(f"║  Ramachandran 统计  —  {prefix[:32]:<32}║")
    #print("╠" + "═"*56 + "╣")
    #print(f"║  检测帧数  : {len(frames):>6}                                  ║")
    #print(f"║  总残基数  : {total:>8,}                                ║")
    #print(f"║  Favored   : {n_fav:>8,}  ({pf:6.2f}%)                    ║")
    #print(f"║  Allowed   : {n_alw:>8,}  ({pa:6.2f}%)                    ║")
    #print(f"║  Outlier   : {n_out:>8,}  ({po:6.2f}%)                    ║")
    #print("╠" + "═"*56 + "╣")
    for k in PANEL_ORDER:
        recs = [r for r in all_records if r['region'] == k]
        n  = len(recs)
        nf = sum(1 for r in recs if r['cls'] == 'FAVORED')
        no = sum(1 for r in recs if r['cls'] == 'OUTLIER')
    #    print(f"║  {k:<10}: {n:>6}  Fav {100*nf/n:5.1f}%  Out {100*no/n:5.2f}%          ║")
    #print("╠" + "═"*56 + "╣")
    #txt = f"Ramachandran: {pf:.2f}% favored, {pa:.2f}% allowed, {po:.2f}% outliers"
    #print(f"║  论文写法: {txt:<46}║")
    #print("╚" + "═"*56 + "╝")

    #outliers = [r for r in all_records if r['cls'] == 'OUTLIER']
    #if outliers:
    #    print(f"\n  Outlier 残基示例（共 {len(outliers)} 条，前10）:")
    #    for r in outliers[:10]:
    #        print(f"    {r['raw']}")
    #    if len(outliers) > 10:
    #        print(f"    ... 还有 {len(outliers)-10} 条")


# ══════════════════════════════════════════════════════════════════════════════
# 主程序
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Ramachandran 全自动流水线：PDB → 4个输出文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
输出文件（与 PDB 同目录）:
  表头.png                 - Ramachandran 图
  表头_residue_outlier.csv - outlier 氨基酸类型统计
  表头_rama_multi.txt      - phenix 原始数据（含帧标识）
  表头_rama_metrics.csv    - 全量统计指标

示例:
  python rama_pipeline.py aligned_2-3VVX.pdb "3VVX 100frames"
        """
    )
    parser.add_argument('pdb',    help='输入 PDB 文件路径')
    parser.add_argument('prefix', help='输出文件前缀（也用作图标题）')
    parser.add_argument('--phenix-cmd', default='phenix.ramalyze',
                        help='phenix.ramalyze 命令路径')
    parser.add_argument('--chem-data-dir', default=CHEM_DATA_DIR,
                        help='Path to the rotarama_data directory in a local Phenix installation')
    parser.add_argument('--out-dir', default='.', help='Output directory (default: working directory)')
    parser.add_argument('--keep-raw', action='store_true', help='Retain raw Phenix text output')
    args = parser.parse_args()
    args.pdb = os.path.abspath(args.pdb)
    if not args.chem_data_dir:
        parser.error('Set --chem-data-dir or PHENIX_ROTARAMA_DATA to a local Phenix rotarama_data directory')
    data_dir = os.path.abspath(args.chem_data_dir)
    for region, data_path in DATA_FILES.items():
        DATA_FILES[region] = os.path.join(data_dir, os.path.basename(data_path))
    missing = [p for p in DATA_FILES.values() if not os.path.isfile(p)]
    if missing:
        parser.error('Missing Phenix reference data: ' + ', '.join(missing))
    # Resolve a user-specified relative executable before changing directories.
    if os.sep in args.phenix_cmd:
        args.phenix_cmd = os.path.abspath(args.phenix_cmd)
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(args.out_dir)

    if not os.path.exists(args.pdb):
        print(f"✗ 找不到 PDB 文件: {args.pdb}")
        sys.exit(1)

    # 输出目录与前缀
    out_dir   = './'
    prefix    = args.prefix
    safe_pfx  = re.sub(r'[^\w\-. ]', '_', prefix)   # 文件名安全

    #out_png     = os.path.join(out_dir, f"{safe_pfx}.png")
    #out_txt     = os.path.join(out_dir, f"{safe_pfx}_rama_multi.csv")
    #out_raw_txt = os.path.join(out_dir, f"{safe_pfx}_phenix_raw.txt")  # 临时
    #out_out_csv = os.path.join(out_dir, f"{safe_pfx}_residue_outlier.csv")
    #out_met_csv = os.path.join(out_dir, f"{safe_pfx}_rama_metrics.csv")
    
    out_png     = f"{safe_pfx}.png"
    out_png_compact = f"{safe_pfx}_compact.png"
    out_txt     = f"{safe_pfx}_rama_multi.csv"
    out_raw_txt = f"{safe_pfx}_phenix_raw.txt" # 临时
    out_out_csv = f"{safe_pfx}_residue_outlier.csv"
    out_met_csv = f"{safe_pfx}_rama_metrics.csv"

    t_start = time.time()

    #print(f"\n{'='*60}")
    #print(f"  Ramachandran 流水线")
    #print(f"  输入 : {args.pdb}")
    #print(f"  前缀 : {prefix}")
    #print(f"  目录 : {out_dir}")
    #print(f"{'='*60}")

    ## Step 1
    #print(f"\n[1/5] 运行 phenix.ramalyze ...")
    run_ramalyze(args.pdb, out_raw_txt, args.phenix_cmd)

    # Step 2
    #print(f"\n[2/5] 解析结果 + 检测帧边界 ...")
    all_records, frames, data, summary = parse_ramalyze(out_raw_txt)
    total = len(all_records)
    #print(f"  解析完成: {total:,} 条残基记录，检测到 {len(frames)} 帧")
    if total == 0:
        print("✗ 未解析到任何残基，请检查 PDB 文件格式")
        sys.exit(1)
    print_summary(all_records, frames, data, prefix)

    # Step 3
    #print(f"\n[3/5] 写带帧标识的 rama_multi.txt ...")
    write_rama_multi(frames, out_txt)

    # Step 4
    #print(f"\n[4/5] 写统计文件 ...")
    write_residue_outlier_csv(all_records, out_out_csv)
    write_metrics_csv(all_records, frames, summary, data, out_met_csv)

    # Step 5
    #print(f"\n[5/5] 绘图 ...")
    draw_plot(data, out_png, prefix)
    draw_plot_compact(data, out_png_compact, prefix)
    draw_single_panels(data, out_dir, safe_pfx)

    # 清理临时文件
    if not args.keep_raw and os.path.exists(out_raw_txt):
        os.remove(out_raw_txt)

    #print(f"\n{'='*60}")
    print(f"  ✓ 全部完成，耗时 {time.time()-t_start:.1f}s")
    #print(f"  输出文件:")
    single_pngs = [os.path.join(out_dir, f"{safe_pfx}_{PANEL_FNAME[k]}.png")
                   for k in PANEL_ORDER]
    for p in [out_png, out_txt, out_out_csv, out_met_csv] + single_pngs:
        size = os.path.getsize(p) // 1024 if os.path.exists(p) else 0
    #    print(f"    {os.path.basename(p)}  ({size} KB)")
    #print(f"{'='*60}\n")


if __name__ == '__main__':
    main()