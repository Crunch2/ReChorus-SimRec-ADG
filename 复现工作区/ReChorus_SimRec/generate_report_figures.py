# -*- coding: UTF-8 -*-
"""Generate Nature / NeurIPS / WWW publication-grade figures fig2–fig8
from verified JSON/NPZ/log outputs.

Style discipline:
- Pure flat white paper background (#FFFFFF), zero grey fill or zebra bands.
- Crisp thin spines (0.7 pt), outward ticks, whisper-light gridlines (#E6EAF0).
- Restrained NPG / Okabe-Ito academic palette.
- Neutral, concise core-content titles; zero floating commentary prose.
- Explicit axis labels and units (where applicable).
"""

import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import gaussian_kde


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'reports'
RUNS = ROOT / 'runs'
SNAPSHOT_PATH = REPORTS / 'figure_data_snapshot.json'
OUT = REPORTS / 'final_figures'
OUT.mkdir(parents=True, exist_ok=True)


def _has_live_raw():
    return (
        RUNS.is_dir()
        and (ROOT / '实验计划.json').is_file()
        and (REPORTS / 'native_analysis').is_dir()
    )


_SNAPSHOT_CACHE = None


def _get_snapshot():
    """Build compact snapshot from live runs/native_analysis, or load cached snapshot."""
    global _SNAPSHOT_CACHE
    if _SNAPSHOT_CACHE is not None:
        return _SNAPSHOT_CACHE
    if not _has_live_raw():
        if not SNAPSHOT_PATH.is_file():
            raise FileNotFoundError(
                f'Neither live runs/native_analysis nor {SNAPSHOT_PATH} was found.'
            )
        _SNAPSHOT_CACHE = read_json(SNAPSHOT_PATH)
        return _SNAPSHOT_CACHE

    # 1. fig4: 9 ablation variants x 3 datasets x 3 seeds
    plan = read_json(ROOT / '实验计划.json')
    variants = ['no_adaptive', 'no_l2_user', 'no_l2_item', 'no_l2',
                'no_l3_ui', 'no_l3_uu', 'no_l3_ii', 'no_l3', 'no_l1']
    ab_vals = {ds: {v: [] for v in variants} for ds in ('gowalla', 'yelp', 'amazon')}
    for t in plan['tasks']:
        if t.get('study') == 'ablation' or any(m.get('study') == 'ablation' for m in t.get('memberships', [])):
            parts = t['name'].split('_')
            ab_vals[parts[2]]['_'.join(parts[3:-1])].append(
                round(float(read_json(RUNS / t['name'] / 'best.results.json')['test']['NDCG@20']), 8)
            )

    # 2. fig6: Amazon 100-epoch validation curves
    def load_curves(tasks):
        return [
            [round(float(r['dev']['NDCG@20']), 6) for r in read_json(RUNS / t / 'best.last.json')]
            for t in tasks
        ]

    t_val = float(read_json(RUNS / 'core_teacher_amazon_s42/best.results.json')['validation']['NDCG@20'])
    fig6_data = {
        'teacher_val_ndcg20': round(t_val, 8),
        'teacher_curves': load_curves(['core_teacher_amazon_s42']),
        'simrec_curves': load_curves([f'core_student_amazon_s{s}' for s in (42, 43, 44)]),
        'no_l1_curves': load_curves([f'core_ablation_amazon_no_l1_s{s}' for s in (42, 43, 44)]),
        'adg_v2_curves': load_curves([f'adg_v2_amazon_s{s}' for s in (42, 43, 44)]),
    }

    # 3. fig7: native MAD pairs + 4 t-SNE coordinate arrays
    na = REPORTS / 'native_analysis'
    mad_task_map = {
        'gowalla': {
            'MLP-BPR':  'core_mlpbpr_gowalla_s42',
            'LightGCN': 'core_baseline_lightgcn_gowalla_s42',
            'SGL':      'core_tune_sgl_gowalla_reghigh_s42',
            'Teacher':  'core_teacher_gowalla_s42',
            'SimRec':   'core_student_gowalla_s42',
            'no_l3':    'core_ablation_gowalla_no_l3_s42',
            'no_l1':    'core_ablation_gowalla_no_l1_s42',
            'DirectAU': 'core_directau_gowalla_s42',
        },
        'yelp': {
            'MLP-BPR':  'core_mlpbpr_yelp_s42',
            'LightGCN': 'core_tune_lightgcn_yelp_reglow_s42',
            'SGL':      'core_tune_sgl_yelp_reghigh_s42',
            'Teacher':  'core_teacher_yelp_s42',
            'SimRec':   'core_student_yelp_s42',
            'no_l3':    'core_ablation_yelp_no_l3_s42',
            'no_l1':    'core_ablation_yelp_no_l1_s42',
            'DirectAU': 'core_directau_yelp_s42',
        },
        'amazon': {
            'MLP-BPR':  'core_mlpbpr_amazon_s42',
            'LightGCN': 'core_tune_lightgcn_amazon_reglow_s42',
            'SGL':      'core_tune_sgl_amazon_reghigh_s42',
            'Teacher':  'core_teacher_amazon_s42',
            'SimRec':   'core_student_amazon_s42',
            'no_l3':    'core_ablation_amazon_no_l3_s42',
            'no_l1':    'core_ablation_amazon_no_l1_s42',
            'DirectAU': 'core_directau_amazon_s42',
        },
    }
    mad_data = {}
    for ds, mapping in mad_task_map.items():
        mad_data[ds] = {}
        for m, task in mapping.items():
            s = read_json(na / task / 'embedding_summary.json')
            mad_data[ds][m] = {
                'user': round(float(s['users']['mad']), 6),
                'item': round(float(s['items']['mad']), 6),
            }
    tsne_tasks = [
        'core_mlpbpr_amazon_s42',
        'core_teacher_amazon_s42',
        'core_student_amazon_s42',
        'core_ablation_amazon_no_l3_s42',
    ]
    tsne_data = {}
    for task in tsne_tasks:
        coords = np.load(na / task / 'items_embeddings.npz')['coordinates']
        mad_val = float(read_json(na / task / 'embedding_summary.json')['items']['mad'])
        tsne_data[task] = {
            'mad': round(mad_val, 6),
            'coords': [[round(float(x), 3), round(float(y), 3)] for x, y in coords],
        }

    # 4. fig8: Amazon CUDA timing (compact, no absolute paths)
    raw_timing = read_json(na / 'amazon_baselines_inference_timing.json')
    timing_models = [
        {'model': m['model'], 'task': m['task'], 'mean': m['mean'], 'sd': m['sd']}
        for m in raw_timing['models']
    ]

    snap = {
        'note': 'Compact snapshot extracted from verified runs/ and reports/native_analysis/ so generate_report_figures.py runs standalone without raw checkpoints.',
        'fig4_ablation_ndcg20': ab_vals,
        'fig6_amazon_trajectory': fig6_data,
        'fig7_representation': {'mad': mad_data, 'tsne': tsne_data},
        'fig8_timing_amazon': {'models': timing_models},
    }
    SNAPSHOT_PATH.write_text(json.dumps(snap, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(f'[SAVED SNAPSHOT] {SNAPSHOT_PATH.name} ({SNAPSHOT_PATH.stat().st_size // 1024} KB)')
    _SNAPSHOT_CACHE = snap
    return snap

# Pure-white academic paper styling (Nature / NeurIPS / WWW)
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 9.4,
    'axes.titlesize': 10.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.6,
    'axes.labelcolor': '#1E293B',
    'axes.facecolor': '#FFFFFF',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.color': '#334155',
    'ytick.color': '#1E293B',
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'xtick.minor.size': 2.0,
    'xtick.minor.width': 0.5,
    'xtick.labelsize': 8.4,
    'ytick.labelsize': 8.4,
    'legend.frameon': True,
    'legend.facecolor': '#FFFFFF',
    'legend.edgecolor': '#CBD5E1',
    'legend.framealpha': 0.96,
    'legend.borderpad': 0.45,
    'figure.facecolor': '#FFFFFF',
    'savefig.facecolor': '#FFFFFF',
    'savefig.dpi': 280,
})

# Restrained NPG / Okabe-Ito scientific palette
C_OURS = '#C84B2A'       # SimRecADG v2 (terracotta)
C_NAVY = '#1F4E79'       # SimRec baseline (deep steel blue)
C_TEAL = '#1B8A78'       # Author teacher / Frontier / gamma(e)
C_INDIGO = '#5B4B9E'     # SSL / Contrastive / Surpass
C_BLUE = '#4A81B0'       # Standard GNN
C_AMBER = '#C58B2A'      # no_l1 / SimRecPlus
C_SLATE = '#7D8A99'      # Non-graph baselines
C_INK = '#1E293B'        # Paper ref / Teacher
C_CRIMSON = '#B22A2A'    # Negative change badge
C_GRID = '#E6EAF0'       # Subtle hairline grid

# Desaturated scientific diverging colormap (red <-> warm off-white <-> blue)
DIV_CMAP = LinearSegmentedColormap.from_list(
    'sci_div',
    [
        (0.00, '#6E1414'),
        (0.18, '#B23A2E'),
        (0.36, '#DF8B78'),
        (0.50, '#F7F7F5'),
        (0.68, '#7AA6CE'),
        (0.85, '#2C6BA0'),
        (1.00, '#123A63'),
    ],
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_fig(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=280, bbox_inches='tight', pad_inches=0.16)
    plt.close(fig)
    print(f'[SAVED] {path.name} ({path.stat().st_size // 1024} KB)')


def family_of(model, study):
    if study == 'adg':
        return 'adg'
    if study == 'main':
        return 'simrec'
    if study == 'author_teacher_control':
        return 'author'
    if study == 'own_teacher':
        return 'teacher'
    if model in ('SGL', 'NCL', 'HCCF', 'DirectAU', 'BUIR', 'SLRec'):
        return 'ssl'
    if model in ('LightGCN', 'GCCF', 'NGCF', 'DGCF', 'GCMC', 'STAR-GCN', 'PinSage'):
        return 'gnn'
    return 'nongraph'


def tier_of(fam):
    if fam in ('adg', 'author', 'simrec', 'teacher'):
        return 3
    if fam == 'ssl':
        return 2
    if fam == 'gnn':
        return 1
    return 0


def fig2_original_benchmarks():
    """Paradigm-grouped dual-metric forest plot (NDCG@20 filled + Recall@20 open)."""
    summ = read_json(REPORTS / 'summary_results.json')
    adg = read_json(REPORTS / 'adg_v2_summary.json')
    paper = read_json(REPORTS / 'native_paper_comparison.json')
    adg_n = {r['dataset']: r['adg_v2_ndcg20'] for r in adg['three_seed_comparison']}
    adg_r = {r['dataset']: r['adg_v2_recall_or_hr20'] for r in adg['three_seed_comparison']}
    paper_ref = {
        g['dataset']: {m['metric']: m['paper'] for m in g['metrics']}
        for g in paper['groups']
    }

    keep_studies = {'paper_baseline', 'added_baseline', 'main', 'author_teacher_control', 'own_teacher', 'mlp_bpr'}
    style_map = {
        'adg':      (C_OURS,   'D', 48),
        'simrec':   (C_NAVY,   'o', 42),
        'author':   (C_TEAL,   's', 38),
        'teacher':  (C_INK,    '^', 38),
        'ssl':      (C_INDIGO, 'o', 28),
        'gnn':      (C_BLUE,   'o', 28),
        'nongraph': (C_SLATE,  'o', 26),
    }
    tier_colors = {0: C_SLATE, 1: C_BLUE, 2: C_INDIGO, 3: C_OURS}

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 7.6), gridspec_kw={'wspace': 0.48})
    ds_titles = [
        ('gowalla', 'Gowalla（25.6K 用户 · 19.7K 物品）'),
        ('yelp',    'Yelp（42.7K 用户 · 26.8K 物品）'),
        ('amazon',  'Amazon（76.5K 用户 · 83.8K 物品）'),
    ]

    for ax, (ds, title) in zip(axes, ds_titles):
        rows = []
        for g in summ['groups']:
            if g['dataset'] != ds or g['study'] not in keep_studies:
                continue
            label = g['model']
            if g['study'] == 'main':
                label = 'SimRec (自训)'
            elif g['study'] == 'author_teacher_control':
                label = 'SimRec (作者教师)'
            elif g['study'] == 'own_teacher':
                label = 'SimRecTeacher'
            elif g['study'] == 'added_baseline':
                label = f"{g['model']} *"
            fam = family_of(g['model'], g['study'])
            n20 = g['metrics']['NDCG@20']
            r20 = g['metrics']['RECALL@20']
            rows.append((label, n20['mean'], n20['sd'] or 0.0, r20['mean'], r20['sd'] or 0.0, fam, tier_of(fam)))

        vn, vr = adg_n[ds], adg_r[ds]
        rows.append(('SimRecADG v2', vn['mean'], vn['sd'], vr['mean'], vr['sd'], 'adg', 3))
        rows.sort(key=lambda x: (x[6], x[1]))

        # Assign y positions with crisp inter-paradigm gaps
        ys = []
        tier_bounds = {}
        dividers = []
        curr_y = 0.0
        prev_t = rows[0][6]
        tier_start = curr_y
        for i, row in enumerate(rows):
            t = row[6]
            if t != prev_t:
                tier_bounds[prev_t] = (tier_start, curr_y - 1.0)
                dividers.append(curr_y - 0.15)
                curr_y += 0.70
                tier_start = curr_y
                prev_t = t
            ys.append(curr_y)
            curr_y += 1.0
        tier_bounds[prev_t] = (tier_start, curr_y - 1.0)

        for dy in dividers:
            ax.axhline(dy, color='#CBD5E1', linewidth=0.75, zorder=0)

        # Paper Table 2 reference hairlines
        pn = paper_ref[ds]['NDCG@20']
        pr = paper_ref[ds]['RECALL@20']
        ax.axvline(pn, color=C_INK, linestyle='--', linewidth=0.95, alpha=0.65, zorder=1)
        ax.axvline(pr, color=C_INK, linestyle=':', linewidth=1.05, alpha=0.60, zorder=1)

        xmax = max(max(r[3] + r[4] for r in rows), pr)

        for yi, (lbl, nm, nsd, rm, rsd, fam, _) in zip(ys, rows):
            col, mk, sz = style_map[fam]
            lw_bridge = 1.6 if fam in ('adg', 'simrec', 'author') else 1.0
            ax.plot([nm, rm], [yi, yi], color=col, linewidth=lw_bridge, alpha=0.55 if fam not in ('adg', 'simrec') else 0.85, zorder=2)

            if nsd > 0:
                ax.errorbar(nm, yi, xerr=nsd, fmt='none', ecolor=col, elinewidth=0.9, capsize=1.8, zorder=3)
            if rsd > 0:
                ax.errorbar(rm, yi, xerr=rsd, fmt='none', ecolor=col, elinewidth=0.9, capsize=1.8, zorder=3)

            # NDCG@20 filled marker
            ax.scatter(nm, yi, s=sz, color=col, marker=mk, edgecolors='#FFFFFF', linewidths=0.7, zorder=5)
            # Recall@20 open white-faced marker
            ax.scatter(rm, yi, s=sz * 0.92, facecolor='#FFFFFF', edgecolor=col, marker=mk, linewidths=1.25, zorder=5)

            if fam in ('adg', 'simrec', 'author'):
                ax.text(rm + rsd + xmax * 0.028, yi, f'{nm:.4f} / {rm:.4f}',
                        va='center', ha='left', fontsize=6.6,
                        fontweight='bold' if fam == 'adg' else 'normal',
                        color=col)

        # Slim vertical left-rail paradigm color indicators
        for t, (y0, y1) in tier_bounds.items():
            ax.plot([-0.015, -0.015], [y0 - 0.30, y1 + 0.30],
                    transform=ax.get_yaxis_transform(), color=tier_colors[t],
                    linewidth=2.8, solid_capstyle='butt', clip_on=False)

        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.1)
        for tl, r in zip(ax.get_yticklabels(), rows):
            if r[5] == 'adg':
                tl.set_fontweight('bold'); tl.set_color(C_OURS)
            elif r[5] == 'simrec':
                tl.set_fontweight('bold'); tl.set_color(C_NAVY)
            elif r[5] == 'author':
                tl.set_fontweight('bold'); tl.set_color(C_TEAL)

        ax.set_xlim(0, xmax * 1.44)
        ax.set_ylim(-0.75, ys[-1] + 0.75)
        ax.set_xlabel('测试集指标值（NDCG@20 / Recall@20）', labelpad=7)
        if ds == 'gowalla':
            ax.set_ylabel('推荐模型', labelpad=14)
        ax.set_title(title, pad=10, fontsize=10.6)
        ax.grid(axis='x', color=C_GRID, linewidth=0.55, zorder=0)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=8)

    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_INK, markersize=7.0, label='NDCG@20（实心）'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#FFFFFF', markeredgecolor=C_INK, markeredgewidth=1.2, markersize=6.8, label='Recall@20（空心）'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor=C_OURS, markersize=6.8, label='SimRecADG v2 (◆)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C_TEAL, markersize=6.8, label='SimRec 作者教师 (■)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor=C_INK, markersize=6.8, label='SimRecTeacher (▲)'),
        Line2D([0], [0], color=C_INK, linestyle='--', linewidth=1.0, label='原论文 NDCG@20'),
        Line2D([0], [0], color=C_INK, linestyle=':', linewidth=1.15, label='原论文 Recall@20'),
        Line2D([0], [0], color=C_OURS, lw=2.8, label='教师与 SimRec 系列'),
        Line2D([0], [0], color=C_INDIGO, lw=2.8, label='自监督/对比基线'),
        Line2D([0], [0], color=C_BLUE, lw=2.8, label='图卷积基线'),
        Line2D([0], [0], color=C_SLATE, lw=2.8, label='非图基线'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.095),
               fontsize=8.1, columnspacing=1.5, handlelength=2.1)
    fig.suptitle('原三数据集测试集 NDCG@20 与 Recall@20 对比（* 为新增基线）',
                 fontsize=13.0, fontweight='bold', y=1.01)
    save_fig(fig, 'fig2_original_benchmarks.png')


def fig3_supplemental_benchmarks():
    """2D HR@20-NDCG@20 frontier with iso-harmonic contours and magnified top-right inset."""
    summ = read_json(REPORTS / 'summary_results.json')
    adg = read_json(REPORTS / 'adg_v2_summary.json')
    adg_map = {r['dataset']: r for r in adg['three_seed_comparison']}

    specs = [
        ('DirectAU', 'added_baseline',       'DirectAU(默认)', C_SLATE,  'o', 52),
        ('DirectAU', 'added_baseline_tuned', 'DirectAU(调优)', C_INDIGO, 'o', 64),
        ('BUIR',     'added_baseline',       'BUIR(默认)',     C_SLATE,  's', 50),
        ('BUIR',     'added_baseline_tuned', 'BUIR(调优)',     C_INDIGO, 's', 62),
        ('BPRMF',    'added_baseline',       'BPRMF',          C_BLUE,   '^', 62),
        ('LightGCN', 'added_baseline',       'LightGCN',       C_BLUE,   'v', 66),
        ('SimRecTeacher', 'supplemental_teacher', 'Teacher',   C_INK,    'P', 70),
        ('SimRec',   'main',                 'SimRec(原版)',   C_NAVY,   'o', 82),
        ('SimRecPlus', 'innovation',         'SimRecPlus',     C_AMBER,  'X', 74),
    ]

    inset_cfg = {
        'Grocery_and_Gourmet_Food': {
            'bounds': [0.46, 0.06, 0.50, 0.44],
            'xlim': (0.588, 0.629),
            'ylim': (0.3125, 0.3355),
            'xticks': [0.59, 0.60, 0.61, 0.62],
            'yticks': [0.315, 0.320, 0.325, 0.330],
            'outer_labels': {
                'DirectAU(默认)': (0.004, -0.004, 'left'),
                'BUIR(默认)':     (0.006, 0.000, 'left'),
            },
            'inset_labels': {
                'DirectAU(调优)': (-0.0022, -0.0018, 'left'),
                'SimRecPlus':     (0.0016, -0.0024, 'left'),
                'SimRec(原版)':   (-0.0018, 0.0032, 'right'),
                'SimRecADG v2':   (0.0022, -0.0016, 'left'),
                'BPRMF':          (0.0032, 0.0016, 'left'),
                'Teacher':        (-0.0022, 0.0052, 'right'),
                'BUIR(调优)':     (0.0020, 0.0042, 'left'),
                'LightGCN':       (-0.0016, 0.0000, 'right'),
            },
        },
        'ml-1m': {
            'bounds': [0.06, 0.55, 0.47, 0.40],
            'xlim': (0.831, 0.846),
            'ylim': (0.434, 0.452),
            'xticks': [0.832, 0.836, 0.840, 0.844],
            'yticks': [0.436, 0.442, 0.448],
            'outer_labels': {
                'DirectAU(默认)': (0.005, -0.004, 'left'),
                'DirectAU(调优)': (-0.005, -0.007, 'right'),
                'BUIR(默认)':     (0.005, -0.007, 'left'),
                'BUIR(调优)':     (0.009, -0.005, 'left'),
            },
            'inset_labels': {
                'LightGCN':     (0.0012, -0.0012, 'left'),
                'SimRec(原版)': (-0.0014, -0.0022, 'right'),
                'Teacher':      (-0.0016, 0.0020, 'right'),
                'SimRecADG v2': (0.0013, 0.0014, 'left'),
                'SimRecPlus':   (-0.0012, 0.0016, 'right'),
                'BPRMF':        (0.0008, -0.0032, 'left'),
            },
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={'wspace': 0.23})
    for ax, (ds, title) in zip(axes, [('Grocery_and_Gourmet_Food', 'Grocery_and_Gourmet_Food（1+99 负采样）'),
                                      ('ml-1m', 'ml-1m（1+99 负采样）')]):
        lookup = {(g['model'], g['study']): g for g in summ['groups'] if g['dataset'] == ds}
        cfg = inset_cfg[ds]
        pts = {}

        if 'Grocery' in ds:
            xlim, ylim = (0.478, 0.636), (0.238, 0.343)
            h_levels = [0.38, 0.41, 0.44]
        else:
            xlim, ylim = (0.668, 0.862), (0.348, 0.466)
            h_levels = [0.48, 0.51, 0.54, 0.57]

        # Whisper-light iso-harmonic-mean contours
        gx = np.linspace(xlim[0], xlim[1], 120)
        gy = np.linspace(ylim[0], ylim[1], 120)
        XX, YY = np.meshgrid(gx, gy)
        HH = 2.0 * XX * YY / np.maximum(XX + YY, 1e-9)
        cs = ax.contour(XX, YY, HH, levels=h_levels, colors='#DCE3EC', linewidths=0.75, linestyles='--', zorder=0)
        ax.clabel(cs, fmt='H=%.2f', fontsize=6.6, colors='#94A3B8', inline=True, inline_spacing=4)

        axins = ax.inset_axes(cfg['bounds'])
        axins.set_facecolor('#FFFFFF')
        for sp in axins.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor('#64748B')
            sp.set_linewidth(0.85)

        for model, study, lbl, col, mk, sz in specs:
            g = lookup[(model, study)]
            xh, yh = g['metrics']['HR@20']['mean'], g['metrics']['NDCG@20']['mean']
            xsd, ysd = g['metrics']['HR@20']['sd'] or 0.0, g['metrics']['NDCG@20']['sd'] or 0.0
            pts[lbl] = (xh, yh)
            for target_ax, sc in [(ax, 1.0), (axins, 1.15)]:
                target_ax.errorbar(xh, yh, xerr=xsd, yerr=ysd, fmt='none', ecolor=col, alpha=0.45,
                                   elinewidth=0.85, capsize=2.0, zorder=2)
                target_ax.scatter(xh, yh, s=sz * sc, color=col, marker=mk, edgecolors='#FFFFFF',
                                  linewidths=0.85, zorder=5)

        v2 = adg_map[ds]
        vx, vy = v2['adg_v2_recall_or_hr20']['mean'], v2['adg_v2_ndcg20']['mean']
        vxsd, vysd = v2['adg_v2_recall_or_hr20']['sd'], v2['adg_v2_ndcg20']['sd']
        pts['SimRecADG v2'] = (vx, vy)
        for target_ax, sc in [(ax, 1.0), (axins, 1.2)]:
            target_ax.errorbar(vx, vy, xerr=vxsd, yerr=vysd, fmt='none', ecolor=C_OURS, alpha=0.65,
                               elinewidth=1.0, capsize=2.2, zorder=4)
            target_ax.scatter(vx, vy, s=110 * sc, color=C_OURS, marker='D', edgecolors='#1E293B',
                              linewidths=0.85, zorder=7)

        # Curved tuning arrows on main axes
        for base_lbl, tuned_lbl, rad in [('DirectAU(默认)', 'DirectAU(调优)', -0.22),
                                         ('BUIR(默认)', 'BUIR(调优)', 0.22)]:
            p0, p1 = pts[base_lbl], pts[tuned_lbl]
            ax.annotate('', xy=p1, xytext=p0,
                        arrowprops=dict(arrowstyle='-|>,head_width=0.22,head_length=0.42',
                                        color=C_INDIGO, lw=1.15, linestyle='--',
                                        connectionstyle=f'arc3,rad={rad}', alpha=0.72), zorder=3)

        # Outer labels (points outside inset only)
        for lbl, (dx, dy, ha) in cfg['outer_labels'].items():
            px, py = pts[lbl]
            ax.annotate(lbl, xy=(px, py), xytext=(px + dx, py + dy),
                        ha=ha, va='center', fontsize=7.6, color='#334155',
                        arrowprops=dict(arrowstyle='-', color='#94A3B8', lw=0.6))

        # Inset labels (top-right cluster)
        for lbl, (dx, dy, ha) in cfg['inset_labels'].items():
            px, py = pts[lbl]
            col = C_OURS if lbl == 'SimRecADG v2' else (C_NAVY if lbl == 'SimRec(原版)' else '#1E293B')
            axins.annotate(lbl, xy=(px, py), xytext=(px + dx, py + dy),
                           ha=ha, va='center', fontsize=7.0,
                           fontweight='bold' if lbl in ('SimRecADG v2', 'SimRec(原版)', 'LightGCN') else 'normal',
                           color=col,
                           arrowprops=dict(arrowstyle='-', color='#94A3B8', lw=0.6, shrinkA=0, shrinkB=2.5),
                           zorder=8)

        axins.set_xlim(cfg['xlim'])
        axins.set_ylim(cfg['ylim'])
        axins.set_xticks(cfg['xticks'])
        axins.set_yticks(cfg['yticks'])
        axins.tick_params(labelsize=6.8, length=2.4, pad=2)
        axins.grid(color=C_GRID, linewidth=0.5, zorder=0)
        ax.indicate_inset_zoom(axins, edgecolor='#64748B', alpha=0.58, linewidth=0.8)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel('测试集 HR@20', labelpad=7)
        ax.set_ylabel('测试集 NDCG@20', labelpad=7)
        ax.set_title(title, pad=10, fontsize=10.8)
        ax.grid(color=C_GRID, linewidth=0.55, zorder=0)

    handles = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor=C_OURS, markeredgecolor='#1E293B', markersize=7.8, label='SimRecADG v2'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_NAVY, markersize=7.6, label='SimRec（原版）'),
        Line2D([0], [0], marker='X', color='w', markerfacecolor=C_AMBER, markersize=7.6, label='SimRecPlus'),
        Line2D([0], [0], marker='P', color='w', markerfacecolor=C_INK, markersize=7.6, label='SimRecTeacher'),
        Line2D([0], [0], marker='v', color='w', markerfacecolor=C_BLUE, markersize=7.4, label='LightGCN (▼)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor=C_BLUE, markersize=7.4, label='BPRMF (▲)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_INDIGO, markersize=7.2, label='DirectAU (●)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C_INDIGO, markersize=7.2, label='BUIR (■)'),
        Line2D([0], [0], color=C_INDIGO, linestyle='--', lw=1.2, label='默认 → 验证调优'),
        Line2D([0], [0], color='#94A3B8', linestyle='--', lw=0.9, label='等调和均值轮廓 (H)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.095), fontsize=8.0, columnspacing=1.35)
    fig.suptitle('补充双数据集测试集 HR@20 与 NDCG@20 对比',
                 fontsize=13.0, fontweight='bold', y=1.01)
    save_fig(fig, 'fig3_supplemental_benchmarks.png')


def fig4_ablation_and_teacher():
    """Grouped-bracket nonlinear diverging heatmap (left) + gap-closure slopegraph (right)."""
    summ = read_json(REPORTS / 'summary_results.json')
    paper = read_json(REPORTS / 'native_paper_comparison.json')
    snap = _get_snapshot()

    main_ndcg = {g['dataset']: g['metrics']['NDCG@20']['mean']
                 for g in summ['groups'] if g['study'] == 'main' and g['dataset'] in ('gowalla', 'yelp', 'amazon')}

    variants = ['no_adaptive', 'no_l2_user', 'no_l2_item', 'no_l2', 'no_l3_ui', 'no_l3_uu', 'no_l3_ii', 'no_l3', 'no_l1']
    v_labels = ['固定 L3 权重（去自适应）', '去 L2-用户', '去 L2-物品', '去全部 L2（表示蒸馏）',
                '去 L3-UI', '去 L3-UU', '去 L3-II', '去全部 L3（对比正则）', '去 L1（排序蒸馏）']
    ab_vals = snap['fig4_ablation_ndcg20']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.1), gridspec_kw={'width_ratios': [1.18, 1.0], 'wspace': 0.34})

    # Left: Piecewise-normalized diverging heatmap preserving contrast across -40% / -72% / -87%
    ds_keys = ['gowalla', 'yelp', 'amazon']
    ds_labels = ['Gowalla', 'Yelp', 'Amazon']
    mat = np.array([
        [(statistics.mean(ab_vals[ds][v]) - main_ndcg[ds]) / main_ndcg[ds] * 100.0 for ds in ds_keys]
        for v in variants
    ])

    xp = np.array([-90.0, -40.0, -15.0, 0.0, 10.0, 25.0])
    fp = np.array([0.00, 0.18, 0.35, 0.50, 0.72, 1.00])
    norm = FuncNorm((lambda x: np.interp(x, xp, fp), lambda y: np.interp(y, fp, xp)), vmin=-90.0, vmax=25.0)
    im = ax1.imshow(mat, cmap=DIV_CMAP, norm=norm, aspect='auto')

    # Crisp white cell borders + thicker dividers between ablation groups
    ax1.set_xticks(np.arange(len(ds_keys) + 1) - 0.5, minor=True)
    ax1.set_yticks(np.arange(len(variants) + 1) - 0.5, minor=True)
    ax1.grid(which='minor', color='#FFFFFF', linestyle='-', linewidth=2.2)
    ax1.tick_params(which='minor', bottom=False, left=False)
    for sep in (0.5, 3.5, 7.5):
        ax1.axhline(sep, color='#FFFFFF', linewidth=4.8, zorder=3)
        ax1.axhline(sep, color='#CBD5E1', linewidth=0.75, zorder=4)

    for i in range(len(variants)):
        for j in range(len(ds_keys)):
            val = mat[i, j]
            txt_col = '#FFFFFF' if (val <= -28.0 or val >= 14.0) else '#1E293B'
            ax1.text(j, i, f'{val:+.1f}%', ha='center', va='center',
                     fontsize=8.5, fontweight='bold' if abs(val) >= 14.0 else 'normal',
                     color=txt_col, zorder=5)

    # Grouping brackets on the right of heatmap? Put clean thin group bars + labels on right edge outside heatmap!
    groups = [(0, 0, '自适应'), (1, 3, 'L2 蒸馏'), (4, 7, 'L3 对比'), (8, 8, 'L1 排序')]
    for r0, r1, glbl in groups:
        ax1.plot([2.58, 2.58], [r0 - 0.34, r1 + 0.34], color='#475569', linewidth=1.2, clip_on=False)
        ax1.text(2.64, (r0 + r1) / 2.0, glbl, va='center', ha='left', fontsize=7.6,
                 color='#475569', fontweight='bold', clip_on=False)

    ax1.set_xticks(np.arange(len(ds_keys)))
    ax1.set_xticklabels(ds_labels, fontsize=9.4, fontweight='bold')
    ax1.set_yticks(np.arange(len(variants)))
    ax1.set_yticklabels(v_labels, fontsize=8.6)
    ax1.set_xlabel('数据集', labelpad=8)
    ax1.set_ylabel('消融变体', labelpad=8)
    ax1.set_title('九变体消融相对变化热力图', pad=10)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.14)
    cbar.set_ticks([-80, -40, -15, 0, 10, 20])
    cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{int(v):+d}%' if v != 0 else '0%'))
    cbar.set_label('测试集 NDCG@20 相对变化 (%)', fontsize=8.6, labelpad=7)
    cbar.ax.tick_params(labelsize=7.8, width=0.6)
    cbar.outline.set_visible(False)

    # Right: 3-column Slopegraph with subtle gap-closure shading to Paper Table 2 target
    paper_lookup = {(g['dataset'], m['metric']): m['paper'] for g in paper['groups'] for m in g['metrics']}
    main_lookup = {(g['dataset'], m): g['metrics'][m]['mean']
                   for g in summ['groups'] if g['study'] == 'main' and g['dataset'] in ('yelp', 'amazon')
                   for m in ('RECALL@20', 'NDCG@20')}
    auth_lookup = {(g['dataset'], m): g['metrics'][m]['mean']
                   for g in summ['groups'] if g['study'] == 'author_teacher_control' and g['dataset'] in ('yelp', 'amazon')
                   for m in ('RECALL@20', 'NDCG@20')}

    xs = np.array([0, 1, 2])
    ax2.set_xticks(xs)
    ax2.set_xticklabels(['自训教师\nSimRec (n=5)', '作者教师对照\n(n=3)', '原论文\nTable 2'], fontsize=8.9, fontweight='bold')
    for xv in xs:
        ax2.axvline(xv, color='#CBD5E1', linewidth=1.0, zorder=1)

    series = [
        ('amazon', 'RECALL@20', 'Amazon R@20', C_OURS,   'D'),
        ('yelp',   'RECALL@20', 'Yelp R@20',   C_TEAL,   's'),
        ('amazon', 'NDCG@20',   'Amazon N@20', C_NAVY,   'o'),
        ('yelp',   'NDCG@20',   'Yelp N@20',   C_INDIGO, '^'),
    ]
    for ds, met, lbl, col, mk in series:
        vals = np.array([main_lookup[(ds, met)], auth_lookup[(ds, met)], paper_lookup[(ds, met)]])
        target = np.full(3, vals[2])
        # Pale shaded band illustrating gap closure toward Paper Table 2
        ax2.fill_between(xs, vals, target, color=col, alpha=0.10, zorder=2)
        ax2.plot([0, 2], [vals[2], vals[2]], color=col, linestyle=':', linewidth=0.8, alpha=0.55, zorder=2)
        ax2.plot(xs, vals, color=col, linewidth=2.2, alpha=0.95, zorder=4)
        ax2.scatter(xs, vals, color=col, marker=mk, s=56, edgecolors='#FFFFFF', linewidths=0.85, zorder=5)
        ax2.text(-0.08, vals[0], f'{vals[0]:.4f}', ha='right', va='center', fontsize=7.6, color=col, fontweight='bold')
        ax2.text(1.0, vals[1] + 0.0033, f'{vals[1]:.4f}', ha='center', va='bottom', fontsize=7.2, color=col)
        ax2.text(2.08, vals[2], f'{lbl}\n{vals[2]:.4f}', ha='left', va='center', fontsize=7.3, color=col, fontweight='bold')

    ax2.set_xlim(-0.46, 2.70)
    ax2.set_ylim(0.032, 0.118)
    ax2.set_xlabel('教师来源与参考基准', labelpad=8)
    ax2.set_ylabel('测试集指标值（Recall@20 / NDCG@20）', labelpad=7)
    ax2.grid(axis='y', color=C_GRID, linewidth=0.55, zorder=0)
    ax2.set_title('教师来源对照', pad=10)
    ax2.spines['left'].set_visible(False)

    fig.suptitle('原论文九变体消融与教师来源对照', fontsize=13.0, fontweight='bold', y=1.01)
    save_fig(fig, 'fig4_ablation_and_teacher.png')


def fig5_adg_v2_gain_and_ablation():
    """5-dataset 3-seed dumbbell facets (left) + 5x3 component complementarity heatmap (right)."""
    adg = read_json(REPORTS / 'adg_v2_summary.json')
    innov = read_json(REPORTS / 'innovation_evidence_20261120.json')
    plus_map = {g['dataset']: g['plus_three_seed_mean'] for g in innov['groups']}

    ds_specs = [
        ('Grocery_and_Gourmet_Food', 'Grocery'),
        ('ml-1m', 'ml-1m'),
        ('gowalla', 'Gowalla'),
        ('yelp', 'Yelp'),
        ('amazon', 'Amazon'),
    ]
    ts_map = {r['dataset']: r for r in adg['three_seed_comparison']}
    ab_map = {r['dataset']: r['relative_change_percent_vs_simrec'] for r in adg['component_ablation_s42']}

    fig = plt.figure(figsize=(14.4, 6.1))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 0.96], wspace=0.28)
    left_gs = outer[0].subgridspec(5, 1, hspace=0.58)
    ax_r = fig.add_subplot(outer[1])

    # Left: Pure-white 5 independent dumbbell facets with seed dots
    for idx, (ds, label) in enumerate(ds_specs):
        ax = fig.add_subplot(left_gs[idx])
        entry = ts_map[ds]
        b_vals = entry['simrec_ndcg20']['values']
        v_vals = entry['adg_v2_ndcg20']['values']
        bm, vm = entry['simrec_ndcg20']['mean'], entry['adg_v2_ndcg20']['mean']
        pct = entry['ndcg20_relative_change_percent']

        all_x = list(b_vals) + list(v_vals)
        if ds in plus_map:
            all_x.append(plus_map[ds])
        lo, hi = min(all_x), max(all_x)
        span = max(hi - lo, 0.002)
        ax.set_xlim(lo - span * 0.20, hi + span * 0.44)
        ax.set_ylim(-0.58, 0.58)
        ax.set_yticks([])

        jy = [-0.21, 0.0, 0.21]
        ax.scatter(b_vals, jy, s=22, color=C_NAVY, alpha=0.45, edgecolors='none', zorder=3)
        ax.scatter(v_vals, jy, s=24, color=C_OURS, alpha=0.45, edgecolors='none', zorder=3)

        if ds in plus_map:
            ax.scatter(plus_map[ds], 0.34, s=40, color=C_INDIGO, marker='P',
                       edgecolors='#FFFFFF', linewidths=0.6, zorder=4,
                       label='SimRecPlus 均值' if idx == 0 else '')

        ax.annotate('', xy=(vm, 0), xytext=(bm, 0),
                    arrowprops=dict(arrowstyle='-|>,head_width=0.20,head_length=0.36',
                                    color=C_OURS if pct >= 0 else C_CRIMSON, lw=2.1), zorder=5)
        ax.scatter(bm, 0, s=68, color=C_NAVY, edgecolors='#FFFFFF', linewidths=0.8, zorder=6,
                   label='SimRec 均值 (3 种子)' if idx == 0 else '')
        ax.scatter(vm, 0, s=78, color=C_OURS, marker='D', edgecolors='#1E293B', linewidths=0.7, zorder=7,
                   label='SimRecADG v2 均值 (3 种子)' if idx == 0 else '')

        badge_col = C_TEAL if pct > 0.05 else (C_CRIMSON if pct < -0.1 else C_SLATE)
        ax.text(0.985, 0.5, f'{pct:+.2f}%', transform=ax.transAxes, ha='right', va='center',
                fontsize=8.0, fontweight='bold', color='#FFFFFF',
                bbox=dict(boxstyle='round,pad=0.22', facecolor=badge_col, edgecolor='none'))
        ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9.2, fontweight='bold', labelpad=10)
        ax.grid(axis='x', color=C_GRID, linewidth=0.55)
        ax.tick_params(axis='x', labelsize=7.6)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.spines['left'].set_visible(False)
        if idx == 0:
            ax.set_title('五数据集 3 种子对比', pad=24, fontsize=10.8)
            h_left = [
                Line2D([0], [0], marker='P', color='w', markerfacecolor=C_INDIGO, markersize=6.6, label='SimRecPlus 均值'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=C_NAVY, markersize=6.8, label='SimRec 均值'),
                Line2D([0], [0], marker='D', color='w', markerfacecolor=C_OURS, markeredgecolor='#1E293B', markersize=6.8, label='SimRecADG v2 均值'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#94A3B8', alpha=0.65, markersize=4.8, label='单种子结果'),
            ]
            ax.legend(handles=h_left, loc='lower center', bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=7.0, columnspacing=1.0, handletextpad=0.35)
        if idx == 4:
            ax.set_xlabel('测试集 NDCG@20', labelpad=6)

    fig.text(0.055, 0.50, '数据集', rotation=90, va='center', ha='center', fontsize=9.8, color=C_INK)

    # Right: 5x3 Dual-Component Complementarity Heatmap
    cols = [('only_surpass', '仅超越放权'), ('only_frontier', '仅边界蒸馏'), ('full_v2', '完整 SimRecADG v2')]
    mat = np.array([[ab_map[ds][k] for k, _ in cols] for ds, _ in ds_specs])

    xp = np.array([-5.0, -1.0, 0.0, 0.7, 25.0])
    fp = np.array([0.08, 0.34, 0.50, 0.70, 1.00])
    norm = FuncNorm((lambda x: np.interp(x, xp, fp), lambda y: np.interp(y, fp, xp)), vmin=-5.0, vmax=25.0)
    im = ax_r.imshow(mat, cmap=DIV_CMAP, norm=norm, aspect='auto')

    ax_r.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax_r.set_yticks(np.arange(len(ds_specs) + 1) - 0.5, minor=True)
    ax_r.grid(which='minor', color='#FFFFFF', linestyle='-', linewidth=2.8)
    ax_r.tick_params(which='minor', bottom=False, left=False)

    for i in range(len(ds_specs)):
        for j in range(len(cols)):
            val = mat[i, j]
            txt_col = '#FFFFFF' if (val <= -2.5 or val >= 10.0) else '#1E293B'
            ax_r.text(j, i, f'{val:+.2f}%', ha='center', va='center',
                      fontsize=9.2, fontweight='bold' if abs(val) >= 0.45 else 'normal',
                      color=txt_col)

    ax_r.set_xticks(np.arange(len(cols)))
    ax_r.set_xticklabels([c[1] for c in cols], fontsize=8.8, fontweight='bold')
    ax_r.set_yticks(np.arange(len(ds_specs)))
    ax_r.set_yticklabels([d[1] for d in ds_specs], fontsize=9.2, fontweight='bold')
    ax_r.set_xlabel('消融配置（seed 42）', labelpad=8)
    ax_r.set_ylabel('数据集', labelpad=8)
    ax_r.set_title('双组件消融热力图（seed 42）', pad=12, fontsize=10.8)
    for sp in ax_r.spines.values():
        sp.set_visible(False)

    cbar = fig.colorbar(im, ax=ax_r, fraction=0.050, pad=0.04)
    cbar.set_ticks([-4, -1, 0, 0.5, 5, 15, 22])
    cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:+.1f}%' if v == 0.5 else (f'{int(v):+d}%' if v != 0 else '0%')))
    cbar.set_label('测试集 NDCG@20 相对变化 (%)', fontsize=8.6, labelpad=7)
    cbar.ax.tick_params(labelsize=7.8, width=0.6)
    cbar.outline.set_visible(False)

    fig.suptitle('SimRecADG v2 五数据集对比与双组件消融', fontsize=13.0, fontweight='bold', y=1.03)
    save_fig(fig, 'fig5_adg_v2_gain_and_ablation.png')


def fig6_amazon_trajectory():
    """3-seed mean ± 1 SD validation trajectory and automatic L1 decay curve."""
    snap = _get_snapshot()['fig6_amazon_trajectory']

    def stats_of(curves):
        arr = np.array(curves, dtype=float)
        return arr.mean(axis=0), arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1]), arr

    t_val = float(snap['teacher_val_ndcg20'])
    ep = np.arange(1, 101)

    t_mean, _, _ = stats_of(snap['teacher_curves'])
    s_mean, s_sd, _ = stats_of(snap['simrec_curves'])
    nl_mean, nl_sd, _ = stats_of(snap['no_l1_curves'])
    v2_mean, v2_sd, v2_raw = stats_of(snap['adg_v2_curves'])

    # Per-seed gamma(e) trajectories
    gamma_all = []
    cross_eps = []
    for row in v2_raw:
        g_seed = []
        running_best = 0.0
        for val in row:
            excess = max(0.0, (running_best - t_val) / t_val)
            g_seed.append(max(0.02, math.exp(-10.0 * excess)))
            running_best = max(running_best, val)
        gamma_all.append(g_seed)
        cross_eps.append(int(next(i + 1 for i, gv in enumerate(g_seed) if gv < 0.999)))
    gamma_all = np.array(gamma_all)
    g_mean = gamma_all.mean(axis=0)
    g_sd = gamma_all.std(axis=0, ddof=1)
    cross_ep = int(round(np.mean(cross_eps)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 5.9), sharex=True,
                                   gridspec_kw={'height_ratios': [2.45, 1.0], 'hspace': 0.14})

    # Top panel: mean ± 1 SD ribbons
    ax1.axhline(t_val, color=C_INK, linewidth=0.95, linestyle='-.', alpha=0.72, zorder=1,
                label=f'冻结教师验证上限 ({t_val:.4f})')
    ax1.plot(ep, t_mean, color=C_INK, linewidth=1.45, linestyle=':', label=f'自训教师（best={t_mean.max():.4f}）', zorder=2)

    ax1.fill_between(ep, s_mean - s_sd, s_mean + s_sd, color=C_NAVY, alpha=0.17, zorder=2)
    ax1.plot(ep, s_mean, color=C_NAVY, linewidth=2.0, label=f'原版 SimRec（best={s_mean.max():.4f}）', zorder=4)

    ax1.fill_between(ep, nl_mean - nl_sd, nl_mean + nl_sd, color=C_AMBER, alpha=0.17, zorder=2)
    ax1.plot(ep, nl_mean, color=C_AMBER, linewidth=1.8, linestyle='--', label=f'no_l1（best={nl_mean.max():.4f}）', zorder=4)

    ax1.fill_between(ep, v2_mean - v2_sd, v2_mean + v2_sd, color=C_OURS, alpha=0.19, zorder=3)
    ax1.plot(ep, v2_mean, color=C_OURS, linewidth=2.25, label=f'SimRecADG v2（best={v2_mean.max():.4f}）', zorder=5)

    ax1.axvline(cross_ep, color=C_TEAL, linestyle='--', linewidth=1.1, alpha=0.82, zorder=2,
                label=f'衰减触发均值（Epoch {cross_ep}）')

    ax1.set_ylabel('验证集 NDCG@20', labelpad=7)
    ax1.set_ylim(0.0, 0.070)
    ax1.grid(color=C_GRID, linewidth=0.55)
    ax1.legend(loc='lower right', fontsize=8.0, ncol=2)
    ax1.set_title('Amazon 训练曲线与 L1 衰减系数（3 种子均值 ± 标准差）', pad=11, fontsize=12.2)

    # Bottom panel: gamma(e) mean ± 1 SD
    ax2.fill_between(ep, np.maximum(0.0, g_mean - g_sd), np.minimum(1.05, g_mean + g_sd),
                     color=C_TEAL, alpha=0.20, step='post', zorder=1)
    ax2.step(ep, g_mean, where='post', color=C_TEAL, linewidth=2.0, zorder=3, label='γ(e) 均值 ± 1 SD')
    ax2.axvline(cross_ep, color=C_TEAL, linestyle='--', linewidth=1.1, alpha=0.82, zorder=2,
                label=f'Epoch {cross_ep}')
    ax2.scatter([cross_ep], [g_mean[cross_ep - 1]], color=C_TEAL, s=38, edgecolors='#FFFFFF', zorder=5)

    ax2.set_xlabel('训练轮次 (Epoch)', labelpad=7)
    ax2.set_ylabel('L1 衰减系数 γ(e)', labelpad=7)
    ax2.set_xlim(1, 100)
    ax2.set_ylim(-0.04, 1.12)
    ax2.set_yticks([0.02, 0.5, 1.0])
    ax2.grid(color=C_GRID, linewidth=0.55)
    ax2.legend(loc='upper right', fontsize=8.0, ncol=2)

    save_fig(fig, 'fig6_amazon_trajectory.png')


def fig7_representation_mad_tsne():
    """Pure-white iso-mean MAD plane (left) + 2x2 marginal-density KDE contour tiles (right)."""
    rep_snap = _get_snapshot()['fig7_representation']
    mad_data = rep_snap['mad']
    tsne_data = rep_snap['tsne']
    fig = plt.figure(figsize=(15.0, 6.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22)
    ax_p = fig.add_subplot(outer[0])

    # Iso-mean-MAD diagonals: (User + Item)/2 = c
    gx = np.linspace(0.778, 1.012, 60)
    for c_iso in (0.80, 0.85, 0.90, 0.95):
        gy = 2.0 * c_iso - gx
        mask = (gy >= 0.665) & (gy <= 1.010)
        if np.any(mask):
            ax_p.plot(gx[mask], gy[mask], color='#E6EAF0', linewidth=0.8, zorder=0)
            lx, ly = gx[mask][-1], gy[mask][-1]
            if ly < 0.998:
                ax_p.text(lx - 0.002, ly + 0.003, f'{c_iso:.2f}', fontsize=6.6, color='#94A3B8', ha='right', va='bottom')
            else:
                ax_p.text(gx[mask][0] + 0.002, gy[mask][0] - 0.003, f'{c_iso:.2f}', fontsize=6.6, color='#94A3B8', ha='left', va='top')

    diag = np.linspace(0.66, 1.01, 20)
    ax_p.plot(diag, diag, color='#94A3B8', linestyle='--', linewidth=0.95, zorder=1)

    path_models = ['MLP-BPR', 'LightGCN', 'Teacher', 'SimRec', 'DirectAU']
    mk_map = {'MLP-BPR': 'v', 'LightGCN': 's', 'Teacher': '^', 'SimRec': 'D', 'DirectAU': 'o',
              'SGL': 'P', 'no_l3': 'o', 'no_l1': '^'}
    ds_cols = [('gowalla', 'Gowalla', C_NAVY), ('yelp', 'Yelp', C_TEAL), ('amazon', 'Amazon', C_OURS)]

    for ds, dlabel, col in ds_cols:
        xs, ys = [], []
        for m in path_models:
            s = mad_data[ds][m]
            xs.append(s['user'])
            ys.append(s['item'])
        ax_p.plot(xs, ys, color=col, linewidth=1.75, alpha=0.72, zorder=2, label=dlabel)
        for m, x0, y0 in zip(path_models, xs, ys):
            sz = 84 if m == 'SimRec' else 52
            ax_p.scatter(x0, y0, s=sz, color=col, marker=mk_map[m], edgecolors='#FFFFFF', linewidths=0.8, zorder=5)

        if 'SGL' in mad_data[ds]:
            s_sgl = mad_data[ds]['SGL']
            ax_p.scatter(s_sgl['user'], s_sgl['item'], s=68, color=col, marker=mk_map['SGL'],
                         edgecolors='#FFFFFF', linewidths=0.8, zorder=6)

        s_sim = mad_data[ds]['SimRec']
        for ab in ('no_l3', 'no_l1'):
            s_ab = mad_data[ds][ab]
            ax_p.plot([s_sim['user'], s_ab['user']],
                      [s_sim['item'], s_ab['item']],
                      color=col, linestyle=':', linewidth=1.05, alpha=0.78, zorder=3)
            ax_p.scatter(s_ab['user'], s_ab['item'], s=54, facecolors='#FFFFFF',
                         edgecolors=col, linewidths=1.35, marker=mk_map[ab], zorder=6)

    am_ann = [
        ('MLP-BPR',  (0.004, -0.014, 'left')),
        ('LightGCN', (0.005, -0.014, 'left')),
        ('Teacher',  (0.010, -0.013, 'left')),
        ('SGL',      (-0.008, -0.014, 'right')),
        ('SimRec',   (-0.009, 0.004, 'right')),
        ('no_l3',    (-0.008, -0.012, 'right')),
        ('no_l1',    (0.009, -0.011, 'left')),
        ('DirectAU', (-0.012, 0.024, 'right')),
    ]
    for m, (dx, dy, ha) in am_ann:
        s = mad_data['amazon'][m]
        ax_p.annotate(m, xy=(s['user'], s['item']),
                      xytext=(s['user'] + dx, s['item'] + dy),
                      fontsize=7.3, ha=ha, va='center',
                      fontweight='bold' if m in ('SimRec', 'no_l1', 'no_l3') else 'normal',
                      color=C_OURS,
                      arrowprops=dict(arrowstyle='-', color=C_OURS, lw=0.6, alpha=0.6))

    for m, dx, dy, ha in [('MLP-BPR', -0.005, 0.014, 'right'), ('no_l1', 0.000, -0.014, 'center'), ('SimRec', -0.006, 0.014, 'right')]:
        s = mad_data['yelp'][m]
        ax_p.annotate(f'Yelp {m}' if m == 'no_l1' else m,
                      xy=(s['user'], s['item']),
                      xytext=(s['user'] + dx, s['item'] + dy),
                      fontsize=7.0, ha=ha, va='center', color=C_TEAL,
                      bbox=dict(facecolor='#FFFFFF', edgecolor='none', pad=0.6, alpha=0.92) if m == 'no_l1' else None,
                      arrowprops=dict(arrowstyle='-', color=C_TEAL, lw=0.6, alpha=0.65) if m == 'no_l1' else None)

    ax_p.set_xlim(0.778, 1.012)
    ax_p.set_ylim(0.665, 1.010)
    ax_p.set_xlabel('用户表示平均余弦距离 (User MAD)', labelpad=7)
    ax_p.set_ylabel('物品表示平均余弦距离 (Item MAD)', labelpad=7)
    ax_p.set_title('二维表示分散度平面', pad=10, fontsize=10.8)
    ax_p.grid(color=C_GRID, linewidth=0.5)

    legend_h = [
        Line2D([0], [0], color=C_NAVY, lw=2, label='Gowalla'),
        Line2D([0], [0], color=C_TEAL, lw=2, label='Yelp'),
        Line2D([0], [0], color=C_OURS, lw=2, label='Amazon'),
        Line2D([0], [0], color='#94A3B8', linestyle='--', lw=1.0, label='y = x 参考线'),
        Line2D([0], [0], color='#CBD5E1', lw=1.0, label='(U+I)/2 等均值线'),
        Line2D([0], [0], marker='v', color='w', markerfacecolor='#475569', markersize=6.0, label='MLP-BPR (▼)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#475569', markersize=5.8, label='LightGCN (■)'),
        Line2D([0], [0], marker='P', color='w', markerfacecolor='#475569', markersize=6.2, label='SGL (+)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#475569', markersize=6.0, label='Teacher (▲)'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='#475569', markersize=6.0, label='SimRec (◆)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#475569', markersize=5.8, label='DirectAU (●)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#FFFFFF', markeredgecolor='#475569', markeredgewidth=1.2, markersize=5.8, label='no_l3 (○)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#FFFFFF', markeredgecolor='#475569', markeredgewidth=1.2, markersize=5.8, label='no_l1 (△)'),
    ]
    ax_p.legend(handles=legend_h, loc='upper center', bbox_to_anchor=(0.5, -0.145),
                fontsize=6.9, ncol=5, columnspacing=1.0, handletextpad=0.45)

    # Right half: 2x2 Marginal-Density KDE Contour Tiles
    right_gs = outer[1].subgridspec(2, 2, hspace=0.28, wspace=0.22)
    kde_cases = [
        (0, 0, 'MLP-BPR', 'core_mlpbpr_amazon_s42'),
        (0, 1, 'Teacher', 'core_teacher_amazon_s42'),
        (1, 0, 'SimRec',  'core_student_amazon_s42'),
        (1, 1, 'no_l3',   'core_ablation_amazon_no_l3_s42'),
    ]
    for r, c, title, task in kde_cases:
        tile_gs = right_gs[r, c].subgridspec(2, 2, width_ratios=[4.6, 1.0], height_ratios=[1.0, 4.6],
                                             wspace=0.04, hspace=0.04)
        ax_top = fig.add_subplot(tile_gs[0, 0])
        ax_main = fig.add_subplot(tile_gs[1, 0])
        ax_right = fig.add_subplot(tile_gs[1, 1])

        coords = np.array(tsne_data[task]['coords'], dtype=float)
        mad_val = float(tsne_data[task]['mad'])

        x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
        y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
        xg = np.linspace(x_min, x_max, 110)
        yg = np.linspace(y_min, y_max, 110)
        xx, yy = np.meshgrid(xg, yg)
        kde2 = gaussian_kde(coords.T, bw_method='scott')
        zz = kde2(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

        ax_main.contourf(xx, yy, zz, levels=12, cmap='YlGnBu', alpha=0.90)
        ax_main.contour(xx, yy, zz, levels=6, colors='#1E3A5F', linewidths=0.38, alpha=0.36)
        ax_main.scatter(coords[:, 0], coords[:, 1], s=1.4, alpha=0.18, color='#0F2C4C', edgecolors='none')
        ax_main.set_xlim(x_min, x_max)
        ax_main.set_ylim(y_min, y_max)
        ax_main.set_xticks([]); ax_main.set_yticks([])
        for sp in ax_main.spines.values():
            sp.set_visible(True)
            sp.set_color('#94A3B8')
            sp.set_linewidth(0.7)
        if r == 1:
            ax_main.set_xlabel('t-SNE 维度 1', fontsize=8.3, labelpad=4)
        if c == 0:
            ax_main.set_ylabel('t-SNE 维度 2', fontsize=8.3, labelpad=4)
        ax_main.text(0.95, 0.05, f'MAD {mad_val:.4f}', transform=ax_main.transAxes, ha='right', va='bottom',
                     fontsize=6.9, fontweight='bold', color=C_NAVY,
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='#FFFFFF', edgecolor='#CBD5E1', lw=0.6, alpha=0.92))

        # Top 1D marginal density
        kx = gaussian_kde(coords[:, 0], bw_method='scott')(xg)
        ax_top.fill_between(xg, 0, kx, color=C_BLUE, alpha=0.30)
        ax_top.plot(xg, kx, color=C_NAVY, linewidth=0.9)
        ax_top.set_xlim(x_min, x_max)
        ax_top.set_ylim(0, kx.max() * 1.15)
        ax_top.set_xticks([]); ax_top.set_yticks([])
        for sp in ('top', 'right', 'left'):
            ax_top.spines[sp].set_visible(False)
        ax_top.spines['bottom'].set_color('#94A3B8')
        ax_top.spines['bottom'].set_linewidth(0.6)
        ax_top.set_title(f'Amazon · {title}', fontsize=9.0, pad=3)

        # Right 1D marginal density
        ky = gaussian_kde(coords[:, 1], bw_method='scott')(yg)
        ax_right.fill_betweenx(yg, 0, ky, color=C_BLUE, alpha=0.30)
        ax_right.plot(ky, yg, color=C_NAVY, linewidth=0.9)
        ax_right.set_ylim(y_min, y_max)
        ax_right.set_xlim(0, ky.max() * 1.15)
        ax_right.set_xticks([]); ax_right.set_yticks([])
        for sp in ('top', 'right', 'bottom'):
            ax_right.spines[sp].set_visible(False)
        ax_right.spines['left'].set_color('#94A3B8')
        ax_right.spines['left'].set_linewidth(0.6)

    fig.suptitle('原空间表示分散度与 Amazon 热门物品 t-SNE/KDE 密度分布',
                 fontsize=13.0, fontweight='bold', y=1.02)
    save_fig(fig, 'fig7_representation_mad_tsne.png')


def fig8_inference_efficiency():
    """Pareto frontier (left) + split dual-track encoding (log) & end-to-end latency (right)."""
    summ = read_json(REPORTS / 'summary_results.json')
    adg = read_json(REPORTS / 'adg_v2_summary.json')

    d = _get_snapshot()['fig8_timing_amazon']
    timed = {}
    for m in d['models']:
        name = m['model']
        if name == 'PaperBaseline':
            name = m['task'].split('_')[2].upper()
        timed[name] = (
            m['mean']['encoding_seconds'] * 1000.0,
            m['mean']['ranking_seconds'] * 1000.0,
            m['mean']['total_seconds'] * 1000.0,
            m['sd']['total_seconds'] * 1000.0,
        )

    acc_map = {}
    for g in summ['groups']:
        if g['dataset'] != 'amazon':
            continue
        if g['study'] == 'main':
            acc_map['SimRec'] = g['metrics']['NDCG@20']['mean']
        elif g['study'] == 'own_teacher':
            acc_map['SimRecTeacher'] = g['metrics']['NDCG@20']['mean']
        elif g['study'] in ('paper_baseline', 'added_baseline', 'mlp_bpr'):
            acc_map[g['model'].upper()] = g['metrics']['NDCG@20']['mean']
            acc_map[g['model']] = g['metrics']['NDCG@20']['mean']

    adg_am = next(r for r in adg['three_seed_comparison'] if r['dataset'] == 'amazon')['adg_v2_ndcg20']['mean']

    points = [
        ('DirectAU',      timed['DirectAU'][0],      acc_map['DirectAU'],      C_INDIGO, 'o', 68,  (1.24, -0.002, 'left')),
        ('MLP-BPR',       timed['MLP-BPR'][0],       acc_map['MLP-BPR'],       C_SLATE,  'v', 64,  (1.24, 0.000, 'left')),
        ('SimRec',        timed['SimRec'][0],        acc_map['SimRec'],        C_NAVY,   'o', 96,  (0.76, -0.004, 'right')),
        ('SimRecADG v2',  timed['SimRec'][0],        adg_am,                   C_OURS,   'D', 118, (1.32, 0.0038, 'left')),
        ('LightGCN',      timed['LightGCN'][0],      acc_map['LIGHTGCN'],      C_BLUE,   's', 62,  (0.78, -0.003, 'right')),
        ('SGL',           timed['SGL'][0],           acc_map['SGL'],           C_INDIGO, 's', 70,  (0.78, 0.003, 'right')),
        ('HCCF',          timed['HCCF'][0],          acc_map['HCCF'],          C_INDIGO, '^', 62,  (0.78, 0.000, 'right')),
        ('GCCF',          timed['GCCF'][0],          acc_map['GCCF'],          C_BLUE,   '^', 62,  (1.20, 0.002, 'left')),
        ('SimRecTeacher', timed['SimRecTeacher'][0], acc_map['SimRecTeacher'], C_INK,    'P', 80,  (1.20, 0.002, 'left')),
        ('NGCF',          timed['NGCF'][0],          acc_map['NGCF'],          C_BLUE,   'o', 62,  (1.20, -0.003, 'left')),
    ]

    fig = plt.figure(figsize=(15.4, 5.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.30], wspace=0.28)
    ax1 = fig.add_subplot(outer[0])
    right_gs = outer[1].subgridspec(1, 2, width_ratios=[0.88, 1.0], wspace=0.08)
    ax_enc = fig.add_subplot(right_gs[0])
    ax_tot = fig.add_subplot(right_gs[1], sharey=ax_enc)

    # Left: Pareto Frontier with subtle dominance shading
    pareto_pts = sorted([(timed['DirectAU'][0], acc_map['DirectAU']), (timed['SimRec'][0], adg_am)], key=lambda p: p[0])
    px_line = [p[0] for p in pareto_pts] + [55.0]
    py_line = [p[1] for p in pareto_pts] + [pareto_pts[-1][1]]
    ax1.fill_between(px_line, 0.015, py_line, step='post', color=C_OURS, alpha=0.05, zorder=0)
    ax1.step(px_line, py_line, where='post', color=C_OURS, linestyle='--', linewidth=1.3, alpha=0.85,
             zorder=2, label='帕累托前沿')

    for name, tx, ay, col, mk, sz, (xm, dy, ha) in points:
        ax1.scatter(tx, ay, s=sz, color=col, marker=mk,
                    edgecolors='#1E293B' if name == 'SimRecADG v2' else '#FFFFFF',
                    linewidths=0.85, zorder=6 if name == 'SimRecADG v2' else 5)
        disp = name.replace('SimRecTeacher', 'Teacher')
        ax1.annotate(disp, xy=(tx, ay), xytext=(tx * xm, ay + dy),
                     ha=ha, va='center', fontsize=7.6,
                     fontweight='bold' if name in ('SimRecADG v2', 'SimRec', 'SGL', 'DirectAU') else 'normal',
                     color=C_OURS if name == 'SimRecADG v2' else (C_NAVY if name == 'SimRec' else '#1E293B'),
                     arrowprops=dict(arrowstyle='-', color='#94A3B8', lw=0.6))

    ax1.annotate('', xy=(timed['SimRec'][0], adg_am - 0.0022), xytext=(timed['SimRec'][0], acc_map['SimRec'] + 0.0022),
                 arrowprops=dict(arrowstyle='-|>,head_width=0.19,head_length=0.34', color=C_OURS, lw=1.3), zorder=4)

    ax1.set_xscale('log')
    ax1.set_xlim(0.018, 52)
    ax1.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    ax1.get_xaxis().set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_ylim(0.015, 0.097)
    ax1.set_xlabel('全节点编码耗时 (ms，对数坐标)', labelpad=7)
    ax1.set_ylabel('测试集 NDCG@20', labelpad=7)
    ax1.grid(color=C_GRID, linewidth=0.55)
    ax1.legend(loc='lower right', fontsize=8.0)
    ax1.set_title('Amazon 精度与编码耗时分布', pad=10, fontsize=10.8)

    # Right Track A: Log-scale stem + dot encoding latency
    order = sorted(timed.keys(), key=lambda m: timed[m][0], reverse=True)
    y = np.arange(len(order))
    enc_vals = [timed[m][0] for m in order]
    rnk_vals = [timed[m][1] for m in order]
    tot_vals = [timed[m][2] for m in order]
    tot_sds = [timed[m][3] for m in order]

    for i, m in enumerate(order):
        col = C_OURS if m == 'SimRec' else C_NAVY
        ax_enc.plot([0.015, enc_vals[i]], [i, i], color=col, linewidth=1.6, alpha=0.80, zorder=2)
        ax_enc.scatter(enc_vals[i], i, s=46 if m == 'SimRec' else 36, color=col,
                       edgecolors='#FFFFFF', linewidths=0.7, zorder=4)
        ax_enc.text(enc_vals[i] * 1.28, i, f'{enc_vals[i]:.2f}', va='center', ha='left', fontsize=7.5,
                    fontweight='bold' if m in ('SimRec', 'SimRecTeacher', 'NGCF') else 'normal',
                    color=C_OURS if m == 'SimRec' else '#1E293B')

    ax_enc.set_xscale('log')
    ax_enc.set_xlim(0.015, 95)
    ax_enc.set_xticks([0.03, 0.3, 3, 30])
    ax_enc.get_xaxis().set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax_enc.xaxis.set_minor_locator(mticker.NullLocator())
    ax_enc.set_yticks(y)
    ax_enc.set_yticklabels([m.replace('SimRecTeacher', 'Teacher') for m in order], fontsize=8.5)
    for tl, m in zip(ax_enc.get_yticklabels(), order):
        if m == 'SimRec':
            tl.set_fontweight('bold'); tl.set_color(C_OURS)
    ax_enc.set_xlabel('编码耗时 (ms，对数)', labelpad=7)
    ax_enc.set_ylabel('模型', labelpad=7)
    ax_enc.set_title('全节点编码', pad=10, fontsize=10.6)
    ax_enc.grid(axis='x', color=C_GRID, linewidth=0.55)
    ax_enc.spines['left'].set_visible(False)
    ax_enc.tick_params(axis='y', length=0)

    # Right Track B: Linear end-to-end stacked bars with ±1 SD error bars
    ax_tot.barh(y, enc_vals, height=0.56, color=C_OURS, label='全节点编码')
    ax_tot.barh(y, rnk_vals, left=enc_vals, height=0.56, color=C_NAVY, alpha=0.84, label='全库打分与 Top-20')
    ax_tot.errorbar(tot_vals, y, xerr=tot_sds, fmt='none', ecolor='#475569',
                    elinewidth=0.95, capsize=2.2, zorder=5)
    for i, m in enumerate(order):
        ax_tot.text(tot_vals[i] + tot_sds[i] + 5.5, i, f'{tot_vals[i]:.0f}±{tot_sds[i]:.0f} ms',
                    va='center', ha='left', fontsize=7.0,
                    fontweight='bold' if m == 'SimRec' else 'normal',
                    color=C_OURS if m == 'SimRec' else '#1E293B')

    ax_tot.set_xlim(0, 338)
    ax_tot.set_xticks([0, 100, 200])
    ax_tot.set_xlabel('总耗时 (ms)', labelpad=7)
    ax_tot.set_title('端到端总耗时', pad=10, fontsize=10.6)
    ax_tot.grid(axis='x', color=C_GRID, linewidth=0.55)
    ax_tot.spines['left'].set_visible(False)
    ax_tot.tick_params(axis='y', left=False, labelleft=False)
    ax_tot.legend(loc='upper center', bbox_to_anchor=(0.35, -0.17), ncol=2, fontsize=7.9)

    fig.suptitle('Amazon CUDA 推理耗时分析', fontsize=13.0, fontweight='bold', y=1.02)
    save_fig(fig, 'fig8_inference_efficiency.png')


def main():
    fig2_original_benchmarks()
    fig3_supplemental_benchmarks()
    fig4_ablation_and_teacher()
    fig5_adg_v2_gain_and_ablation()
    fig6_amazon_trajectory()
    fig7_representation_mad_tsne()
    fig8_inference_efficiency()
    print('ALL 7 DATA FIGURES (fig2-fig8) GENERATED SUCCESSFULLY.')


if __name__ == '__main__':
    main()
