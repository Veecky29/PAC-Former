#!/usr/bin/env python3
"""Reproducible interpretability / analysis figures for PAC-Former.

Inputs (no retraining, CPU inference only):
  * code:        src/PAC-Former  (github.com/Veecky29/PAC-Former @ 9efe642)
  * checkpoints: src/PACFormer-models/checkpoints/<dataset>/H<h>.pt (release 20261118, seed 2026)
  * data:        src/code/PACFormer/data/benchmark/<dataset>.csv (checksums verified by prepare_data.py)
Usage:
  python3 make_analysis_figs.py verify   # strict load + full test-set MSE/MAE for all 28 checkpoints
  python3 make_analysis_figs.py stats    # gamma table, kernel table, bias-strength table
  python3 make_analysis_figs.py figs     # Fig. A (PLM), Fig. B (attention), Fig. C (weights / gamma)
  python3 make_analysis_figs.py all
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SRC = HERE / 'src'
CODE = SRC / 'PAC-Former'
CKPT = SRC / 'PACFormer-models'
DATA = SRC / 'code' / 'PACFormer' / 'data' / 'benchmark'
OUT = HERE / 'figures'
TAB = HERE / 'tables'
sys.path.insert(0, str(CODE))
from pacformer.model import create_model  # noqa: E402

DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Traffic']
HORIZONS = [96, 192, 336, 720]
L = 96
torch.set_num_threads(8)
AUDIT = json.loads((CODE / 'configs' / 'datasets.json').read_text())['datasets']
MANIFEST = {(m['dataset'], m['horizon']): m for m in json.loads((CKPT / 'manifest.json').read_text())}


# ----------------------------------------------------------------------------- data / model
_series_cache = {}
def load_series(name):
    """CPU replica of pacformer.training.Series (same columns, splits, StandardScaler on train)."""
    if name in _series_cache:
        return _series_cache[name]
    a = AUDIT[name]
    raw = pd.read_csv(DATA / f'{name}.csv')[a['columns']].to_numpy(dtype=np.float64)
    s = a['splits_steps']; ntr, nva, nte = s['train'], s['val'], s['test']
    used = ntr + nva + nte
    mu = raw[:ntr].mean(0); sd = raw[:ntr].std(0)  # population std == sklearn StandardScaler
    sd = np.where(sd == 0, 1.0, sd)
    scaled = ((raw[:used] - mu) / sd).astype(np.float32)
    d = dict(name=name, x=torch.from_numpy(scaled), ntr=ntr, nva=nva, used=used,
             columns=a['columns'], C=raw.shape[1])
    _series_cache[name] = d
    return d

def test_bounds(S, h):
    return S['ntr'] + S['nva'] - L, S['used'] - L - h + 1

def windows(S, starts, h=0):
    idx = torch.as_tensor(starts, dtype=torch.long)
    x = S['x'][idx[:, None] + torch.arange(L)[None, :]]
    y = S['x'][idx[:, None] + L + torch.arange(h)[None, :]] if h else None
    return x, y

def load_model(name, h):
    p = torch.load(CKPT / 'checkpoints' / name / f'H{h}.pt', map_location='cpu', weights_only=True)
    cfg = p['selection']['config']
    m = create_model(AUDIT[name]['channels'] if 'channels' in AUDIT[name] else len(AUDIT[name]['columns']),
                     h, cfg, variant='F', device='cpu')
    m.load_state_dict(p['model_state'], strict=True)
    m.eval().requires_grad_(False)
    return m, p


# ----------------------------------------------------------------------------- internals
@torch.no_grad()
def internals(m, x, layer=0):
    """Re-runs PACFormer.forward step by step and returns PLM input/output and attention pieces of `layer`.
    Matches pacformer/model.py exactly (eval mode, dropout inactive)."""
    xn = m.revin(x, mode='norm')
    mean_c = m.revin.mean.permute(0, 2, 1); std_c = m.revin.stdev.permute(0, 2, 1)
    xc = xn.permute(0, 2, 1)
    e = m.scale_mlp(torch.tanh(torch.cat([mean_c, torch.log(std_c + 1e-5)], -1)))
    G = torch.bmm(e, e.transpose(1, 2)) / math.sqrt(m.d_scale)          # Gram affinity
    xa = m.plm(xc)
    h = m.enc_embedding(xa)
    out = dict(plm_in=xc, plm_out=xa, G=G)
    for li, blk in enumerate(m.layers):
        at = blk.attn
        b, c, d = h.shape
        q = at.q_proj(h).view(b, c, at.n_heads, at.head_dim).transpose(1, 2)
        k = at.k_proj(h).view(b, c, at.n_heads, at.head_dim).transpose(1, 2)
        logits = q @ k.transpose(-2, -1) / math.sqrt(at.head_dim)       # (b, H, c, c)
        gamma = torch.tanh(at.scale_factor)
        bias = gamma * 3 * torch.tanh(G / 3)                             # (b, c, c), shared by heads
        if li == layer:
            out.update(logits=logits, bias=bias, gamma=float(gamma),
                       attn_raw=torch.softmax(logits, -1),
                       attn_final=torch.softmax(logits + bias.unsqueeze(1), -1))
            v = at.v_proj(h).view(b, c, at.n_heads, at.head_dim).transpose(1, 2)
            z = at.out_proj((out['attn_final'] @ v).transpose(1, 2).reshape(b, c, d))
            out['check'] = float((z - at(h, G)).abs().max())                 # re-implementation == module
        h = blk(h, G)
    return out


# ----------------------------------------------------------------------------- verify
@torch.no_grad()
def verify():
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in DATASETS:
        S = load_series(name)
        for h in HORIZONS:
            t0 = time.time()
            m, p = load_model(name, h)
            a, b = test_bounds(S, h)
            bs = 8 if S['C'] > 300 else 256
            sse = sae = 0.0; n = 0
            for st in range(a, b, bs):
                x, y = windows(S, range(st, min(b, st + bs)), h)
                e = (m(x).double() - y.double())
                sse += float(e.square().sum()); sae += float(e.abs().sum()); n += e.numel()
            ref = p['metrics']['test']; man = MANIFEST[(name, h)]
            r = dict(dataset=name, horizon=h, d_model=p['selection']['config']['d_model'],
                     kernel_size=p['selection']['config']['kernel_size'], strict_load=True,
                     windows=b - a, mse_cpu=sse / n, mae_cpu=sae / n, mse_ckpt=ref['mse'], mae_ckpt=ref['mae'],
                     mse_manifest=man['mse'])
            r['mse_rel_diff'] = abs(r['mse_cpu'] - r['mse_ckpt']) / r['mse_ckpt']
            r['mae_rel_diff'] = abs(r['mae_cpu'] - r['mae_ckpt']) / r['mae_ckpt']
            rows.append(r)
            print(f"{name:12s} H{h:<4d} mse {r['mse_cpu']:.6f} ref {r['mse_ckpt']:.6f} rel {r['mse_rel_diff']:.1e}  ({time.time()-t0:.0f}s)", flush=True)
            del m
    pd.DataFrame(rows).to_csv(TAB / 'checkpoint_verification.csv', index=False)


# ----------------------------------------------------------------------------- stats
def eval_starts(S, h, n):
    a, b = test_bounds(S, h)
    return np.unique(np.linspace(a, b - 1, n).round().astype(int))

def kernel_response(w, nfft=256):
    """Amplitude response |H(f)| of each depthwise kernel (rows of w: C x k), f in cycles/step."""
    H = np.abs(np.fft.rfft(w, n=nfft, axis=-1))
    return np.fft.rfftfreq(nfft), H

HF = 0.25  # high-frequency band: f > 0.25 cycles/step (upper half of the Nyquist band)

@torch.no_grad()
def stats():
    TAB.mkdir(parents=True, exist_ok=True)
    g_rows, k_rows, b_rows, p_rows = [], [], [], []
    for name in DATASETS:
        S = load_series(name)
        for h in HORIZONS:
            m, p = load_model(name, h)
            w = m.plm.dw_conv.weight.detach().squeeze(1).numpy()           # C x k
            f, H = kernel_response(w)
            k_rows.append(dict(dataset=name, horizon=h, kernel_size=w.shape[1], C=w.shape[0],
                               w_mean=w.mean(), w_std=w.std(ddof=1), w_absmax=np.abs(w).max(),
                               dc_gain_mean=H[:, 0].mean(), dc_gain_std=H[:, 0].std(ddof=1),
                               nyq_gain_mean=H[:, -1].mean(), nyq_gain_std=H[:, -1].std(ddof=1),
                               bias_mean=m.plm.dw_conv.bias.mean().item()))
            n = 64 if S['C'] > 300 else 512
            starts = eval_starts(S, h, n)
            acc = {}
            for chunk in np.array_split(starts, max(1, len(starts) // (8 if S['C'] > 300 else 128))):
                x, _ = windows(S, chunk)
                for li in range(len(m.layers)):
                    o = internals(m, x, layer=li)
                    if li == 0:
                        # PLM effect on non-flat windows: relative change and high-frequency energy share
                        Xi, Xo = o['plm_in'].numpy(), o['plm_out'].numpy()
                        Fi = np.abs(np.fft.rfft(Xi, axis=-1)) ** 2; Fo = np.abs(np.fft.rfft(Xo, axis=-1)) ** 2
                        fr = np.fft.rfftfreq(L)
                        ok = ((Xi ** 2).sum(2) > 1.0)                                   # skip flat (constant) windows
                        acc.setdefault('relchg', []).append(np.stack([(((Xo - Xi) ** 2).sum(2) * ok).sum(0), ((Xi ** 2).sum(2) * ok).sum(0)]))
                        with np.errstate(invalid='ignore', divide='ignore'):
                            acc.setdefault('hf_in', []).append(np.where(ok, Fi[..., fr > HF].sum(-1) / Fi[..., 1:].sum(-1), np.nan))
                            acc.setdefault('hf_out', []).append(np.where(ok, Fo[..., fr > HF].sum(-1) / Fo[..., 1:].sum(-1), np.nan))

                    assert o['check'] < 1e-4, o['check']
                    bi = o['bias']
                    tv = 0.5 * (o['attn_final'] - o['attn_raw']).abs().sum(-1).mean(1)   # per (b, row), head-avg
                    acc.setdefault(f'lstd{li}', []).append(o['logits'].std(-1).mean((1, 2)).numpy())
                    acc.setdefault(f'bstd{li}', []).append(bi.std(-1).mean(-1).numpy())
                    acc.setdefault(f'tv{li}', []).append(tv.mean(-1).numpy())
                    acc[f'gamma{li}'] = o['gamma']
            for li in range(len(m.layers)):
                a_raw = m.layers[li].attn.scale_factor.item()
                g_rows.append(dict(dataset=name, horizon=h, layer=li + 1, a=a_raw, gamma=math.tanh(a_raw)))
                lstd = np.concatenate(acc[f'lstd{li}']); bstd = np.concatenate(acc[f'bstd{li}'])
                tv = np.concatenate(acc[f'tv{li}'])
                b_rows.append(dict(dataset=name, horizon=h, layer=li + 1, gamma=math.tanh(a_raw), n_windows=len(lstd),
                                   logit_std=lstd.mean(), bias_std=bstd.mean(), bias_to_logit=bstd.mean() / lstd.mean(),
                                   attn_tv_mean=tv.mean(), attn_tv_std=tv.std(ddof=1)))
            rc = np.sum(acc['relchg'], 0)
            with np.errstate(invalid='ignore'):
                rc = np.sqrt(rc[0] / rc[1])
            hi = np.concatenate(acc['hf_in']); ho = np.concatenate(acc['hf_out'])
            p_rows.append(dict(dataset=name, horizon=h, n_windows=len(hi), relchg_median=np.nanmedian(rc),
                               relchg_var_min=np.nanmin(rc), relchg_var_max=np.nanmax(rc),
                               hf_in=np.nanmean(hi), hf_out=np.nanmean(ho), hf_ratio=np.nanmean(ho) / np.nanmean(hi)))
            print(name, h, 'gamma', [round(r['gamma'], 4) for r in g_rows[-2:]],
                  'tv', [round(r['attn_tv_mean'], 4) for r in b_rows[-2:]], 'relchg', round(np.nanmedian(rc), 3), flush=True)
            del m
    pd.DataFrame(g_rows).to_csv(TAB / 'sca_gamma.csv', index=False)
    pd.DataFrame(k_rows).to_csv(TAB / 'plm_kernels.csv', index=False)
    pd.DataFrame(b_rows).to_csv(TAB / 'sca_bias_strength.csv', index=False)
    pd.DataFrame(p_rows).to_csv(TAB / 'plm_effect.csv', index=False)


# ----------------------------------------------------------------------------- figure style
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec, colors as mcolors
from matplotlib.lines import Line2D

BLUE, VERM, GREEN, ORANGE, SKY, PURPLE, YELLOW, BLACK = (
    '#0072B2', '#D55E00', '#009E73', '#E69F00', '#56B4E9', '#CC79A7', '#F0E442', '#000000')  # Okabe-Ito
DS_COLOR = dict(ETTh1='#88CCEE', ETTh2='#44AA99', ETTm1='#117733', ETTm2='#999933',
                Weather='#DDCC77', Electricity='#CC6677', Traffic='#882255')            # Tol muted
H_COLOR = {96: '#BBCCEE', 192: '#6699CC', 336: '#225588', 720: '#002244'}

def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'legend.fontsize': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 0.9,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic'})

def label(ax, text, x=-0.02, y=1.02, rest_size=6.5, **kw):
    """Subpanel label: bold '(x)' followed by an optional plain-text identifier."""
    head, _, rest = text.partition(')')
    t = ax.text(x, y, head + ')', transform=ax.transAxes, fontsize=7, fontweight='bold', va='bottom', ha='left', **kw)
    if rest:
        ax.annotate(rest, xycoords=t, xy=(1, 0), va='bottom', ha='left', fontsize=rest_size, **kw)

def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('saved', stem)


# ----------------------------------------------------------------------------- Fig. A: PLM filtering
PLM_DATASETS = ['ETTh2', 'Weather', 'Electricity']

@torch.no_grad()
def fig_plm(h=96):
    style()
    fig = plt.figure(figsize=(7.2, 8.4))
    gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.62, wspace=0.28, height_ratios=[1, 1, 1, 1, 1.15])
    letters = iter('abcdefghijklmnopqrstuvwxyz')
    picks = {}
    for j, name in enumerate(PLM_DATASETS):
        S = load_series(name); m, _ = load_model(name, h)
        starts = eval_starts(S, h, 512 if S['C'] < 300 else 128)
        rc = []
        for chunk in np.array_split(starts, 8):
            o = internals(m, windows(S, chunk)[0])
            e_in = o['plm_in'].square().sum(2); ok = (e_in > 1.0).float()   # skip flat (constant) windows
            rc.append(np.stack([((o['plm_out'] - o['plm_in']).square().sum(2) * ok).sum(0).numpy(), (e_in * ok).sum(0).numpy()]))
        rc = np.sum(rc, 0); rc = np.sqrt(rc[0] / rc[1])       # relative change per variable: sqrt(sum||dx||^2 / sum||x||^2)
        order = np.argsort(-rc)
        cols = S['columns']
        v1 = int(order[0]); v2 = cols.index('OT') if cols[order[0]] != 'OT' else int(order[1])
        a, b = test_bounds(S, h)
        st = (a + b) // 2                                       # fixed window: middle of the test split
        o = internals(m, windows(S, [st])[0])
        xi, xo = o['plm_in'][0].numpy(), o['plm_out'][0].numpy()
        picks[name] = dict(v1=cols[v1], v1_relchg=float(rc[v1]), v2=cols[v2], v2_relchg=float(rc[v2]),
                           relchg_median=float(np.nanmedian(rc)), relchg_min=float(np.nanmin(rc)), relchg_max=float(np.nanmax(rc)), n_flat_vars=int(np.isnan(rc).sum()),
                           window_start=int(st))
        fr = np.fft.rfftfreq(L)
        for r, v in enumerate([v1, v2]):
            axt = fig.add_subplot(gs[2 * r, j]); axf = fig.add_subplot(gs[2 * r + 1, j])
            t = np.arange(L)
            axt.plot(t, xi[v], color=BLUE, lw=0.9, label='Before PLM')
            axt.plot(t, xo[v], color=VERM, lw=0.9, label='After PLM', alpha=0.9)
            axt.set_xlim(0, L - 1); axt.set_xlabel('Time step', labelpad=1)
            if j == 0: axt.set_ylabel('Normalized value')
            label(axt, f'({next(letters)}) {name}, {cols[v]}  (rel. change {rc[v]:.3f})', x=-0.12)
            Fi, Fo = np.abs(np.fft.rfft(xi[v])), np.abs(np.fft.rfft(xo[v]))
            axf.semilogy(fr[1:], Fi[1:], color=BLUE, lw=0.9, label='Before PLM')
            axf.semilogy(fr[1:], Fo[1:], color=VERM, lw=0.9, label='After PLM', alpha=0.9)
            axf.set_xlim(0, 0.5); axf.set_xlabel('Frequency (cycles / step)', labelpad=1)
            if j == 0: axf.set_ylabel('Amplitude')
            label(axf, f'({next(letters)}) {name}, {cols[v]}  spectrum', x=-0.12)
        # kernel amplitude responses
        w = m.plm.dw_conv.weight.squeeze(1).numpy()
        f, H = kernel_response(w)
        axk = fig.add_subplot(gs[4, j])
        cmap = plt.get_cmap('viridis')
        C = w.shape[0]; alpha = 0.9 if C < 30 else 0.18; lw = 0.8 if C < 30 else 0.4
        for c in range(C):
            axk.plot(f, H[c], color=cmap(c / max(1, C - 1)), lw=lw, alpha=alpha)
        axk.plot(f, np.median(H, 0), color='k', lw=1.3, ls='--')
        axk.set_xlim(0, 0.5); axk.set_ylim(bottom=0)
        axk.set_xlabel('Frequency (cycles / step)', labelpad=1)
        if j == 0: axk.set_ylabel(r'Kernel gain $|H_c(f)|$')
        label(axk, f'({next(letters)}) {name}: {C} kernels (k={w.shape[1]})', x=-0.12)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(1, C))
        cb = fig.colorbar(sm, ax=axk, pad=0.02, fraction=0.05, aspect=18)
        cb.set_label('Variable index', fontsize=6, labelpad=1); cb.ax.tick_params(labelsize=5, length=1.5)
        cb.outline.set_linewidth(0.4)
        del m
    handles = [Line2D([], [], color=BLUE, lw=1.2, label='Before PLM (normalized input)'),
               Line2D([], [], color=VERM, lw=1.2, label='After PLM'),
               Line2D([], [], color='k', lw=1.2, ls='--', label='Median kernel gain')]
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.935))
    save(fig, 'fig_plm_filtering')
    TAB.mkdir(exist_ok=True, parents=True)
    json.dump(picks, open(TAB / 'fig_plm_picks.json', 'w'), indent=2)


# ----------------------------------------------------------------------------- Fig. B: attention maps
ATT_DATASETS = ['ETTm1', 'Weather', 'Electricity', 'Traffic']
NSUB = 32

@torch.no_grad()
def attention_panels(name, h, sample_pos, layer=0):
    S = load_series(name); m, _ = load_model(name, h)
    a, b = test_bounds(S, h)
    st = int(round(a + sample_pos * (b - 1 - a)))
    o = internals(m, windows(S, [st])[0], layer=layer)
    C = S['C']; idx = np.arange(min(C, NSUB))
    raw = o['attn_raw'][0].mean(0).numpy() * C          # head-averaged, x C (1 = uniform attention)
    fin = o['attn_final'][0].mean(0).numpy() * C
    bias = o['bias'][0].numpy()
    sub = np.ix_(idx, idx)
    tv = 0.5 * np.abs(o['attn_final'][0] - o['attn_raw'][0]).sum(-1).mean().item()  # full matrix, all heads
    lr = np.log2(fin / raw)                              # multiplicative re-weighting induced by SCA
    return dict(raw=raw[sub], fin=fin[sub], bias=bias[sub], delta=lr[sub], C=C, start=st,
                gamma=o['gamma'], tv=tv, bias_absmax_full=float(np.abs(bias).max()), cols=S['columns'])

def fig_attention(sample_pos_list, stem, h=96):
    style()
    rows = [(d, sp) for sp in sample_pos_list for d in ATT_DATASETS] if len(sample_pos_list) > 1 else \
           [(d, sample_pos_list[0]) for d in ATT_DATASETS]
    P = [attention_panels(d, h, sp) for d, sp in rows]
    nrow = len(rows)
    supp = nrow > 4
    fig = plt.figure(figsize=(5.0, 1.2 * nrow + 0.45) if supp else (7.2, 1.78 * nrow + 0.5))
    gs = gridspec.GridSpec(nrow + 1, 4, figure=fig, height_ratios=[1] * nrow + [0.05],
                           hspace=0.62 if supp else 0.36, wspace=0.32)
    anorm = mcolors.LogNorm(0.1, 10)
    bmax = max(np.abs(p['bias']).max() for p in P); bmax = float(np.ceil(bmax * 10) / 10)
    dmax = 2.0
    bnorm = mcolors.TwoSlopeNorm(0, -bmax, bmax); dnorm = mcolors.TwoSlopeNorm(0, -dmax, dmax)
    letters = iter('abcdefghijklmnopqrstuvwxyz')
    ims = [None] * 4
    info = []
    for i, ((name, sp), p) in enumerate(zip(rows, P)):
        n = p['raw'].shape[0]
        mats = [(p['raw'], 'magma', anorm), (p['bias'], 'RdBu_r', bnorm), (p['fin'], 'magma', anorm), (np.clip(p['delta'], -dmax, dmax), 'PuOr_r', dnorm)]
        for j, (M, cm, nm) in enumerate(mats):
            ax = fig.add_subplot(gs[i, j])
            ims[j] = ax.imshow(np.clip(M, 0.1, 10) if j in (0, 2) else M, cmap=cm, norm=nm, interpolation='nearest')
            ticks = np.arange(n) if n <= 8 else np.arange(0, n, 8)
            ax.set_xticks(ticks); ax.set_yticks(ticks)
            if n <= 8 and name.startswith('ETT'):
                names = [c if len(c) <= 4 else c[:4] for c in p['cols'][:n]]
                ax.set_xticklabels(names, rotation=90); ax.set_yticklabels(names)
            else:
                ax.set_xticklabels(ticks + 1); ax.set_yticklabels(ticks + 1)
            ax.tick_params(length=1.5, pad=1, labelsize=5)
            for s_ in ax.spines.values(): s_.set_visible(True); s_.set_linewidth(0.4)
            sub = f' (var. 1-{n} of {p["C"]})' if n < p['C'] else ''
            if j == 0:
                ax.set_ylabel(f'{name}{sub}' + (f'\nwindow at {int(sp * 100)}% of test' if supp else ''), fontsize=5.5 if supp else 6)
            lab = f'({next(letters)})' if nrow * 4 <= 26 else f'({"abcdefghijklmnop"[i]}{j + 1})'
            if j == 1:
                lab += rf'  $\gamma_1$={p["gamma"]:+.3f}, max$|\gamma_1 B_{{\rm scale}}|$={np.abs(p["bias"]).max():.2f}'
            if j == 3:
                lab += f'  TV={p["tv"]:.3f}'
            label(ax, lab, x=0.0, y=1.01, rest_size=5 if supp else 6.5)
        info.append(dict(dataset=name, sample_pos=sp, window_start=p['start'], gamma_layer1=p['gamma'],
                         attn_tv_layer1=p['tv'], bias_absmax_full=p['bias_absmax_full'],
                         bias_absmax_shown=float(np.abs(p['bias']).max()), log2ratio_absmax_shown=float(np.abs(p['delta']).max())))
    titles = [r'Raw attention $\times C$ (log scale)', r'SCA bias $\gamma_1 B_{\rm scale}$ (logit units)',
              r'Final attention $\times C$ (log scale)', r'$\log_2$(final / raw)']
    for j in range(4):
        cax = fig.add_subplot(gs[nrow, j])
        cb = fig.colorbar(ims[j], cax=cax, orientation='horizontal')
        cb.set_label(titles[j].replace(' (log', '\n(log').replace(' (logit', '\n(logit') if supp else titles[j], fontsize=5.5 if supp else 6, labelpad=2); cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
        cb.outline.set_linewidth(0.4)
        if j in (0, 2):
            cb.set_ticks([0.1, 0.3, 1, 3, 10]); cb.set_ticklabels(['0.1', '0.3', '1', '3', '10'])
    save(fig, stem)
    return info

@torch.no_grad()
def fig_attention_all():
    info = fig_attention([0.5], 'fig_sca_attention')
    info += fig_attention([0.25, 0.75], 'fig_sca_attention_supp')
    pd.DataFrame(info).to_csv(TAB / 'fig_attention_panels.csv', index=False)


# ----------------------------------------------------------------------------- Fig. C: weights / gamma
@torch.no_grad()
def fig_weights():
    style()
    g = pd.read_csv(TAB / 'sca_gamma.csv'); bs = pd.read_csv(TAB / 'sca_bias_strength.csv')
    fig = plt.figure(figsize=(7.2, 6.6))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1, 1, 1.25], hspace=0.55)
    top = gridspec.GridSpecFromSubplotSpec(1, 4, outer[0], wspace=0.35)
    letters = iter('abcdefghijklmnopqrstuvwxyz')
    # (a-d) kernel shapes, H96
    for j, name in enumerate(['ETTh2', 'Weather', 'Electricity', 'Traffic']):
        m, _ = load_model(name, 96)
        w = m.plm.dw_conv.weight.squeeze(1).numpy(); C, k = w.shape
        ax = fig.add_subplot(top[j]); pos = np.arange(k) - k // 2
        cmap = plt.get_cmap('viridis')
        for c in range(C):
            ax.plot(pos, w[c], color=cmap(c / max(1, C - 1)), lw=0.7 if C < 30 else 0.3, alpha=0.9 if C < 30 else 0.15,
                    marker='o' if C < 30 else None, ms=1.5)
        ax.plot(pos, np.median(w, 0), color='k', ls='--', lw=1.2)
        ax.axhline(0, color='0.6', lw=0.4, zorder=0)
        ax.set_xticks(pos); ax.set_xlabel('Kernel tap offset (steps)', labelpad=1)
        if j == 0: ax.set_ylabel('Weight')
        label(ax, f'({next(letters)}) {name}, {C} kernels', x=-0.1)
        del m
    # (e) weight distributions, all datasets x horizons
    ax = fig.add_subplot(outer[1])
    pos_all, data, cols_ = [], [], []
    for i, name in enumerate(DATASETS):
        for jj, h in enumerate(HORIZONS):
            m, _ = load_model(name, h)
            data.append(m.plm.dw_conv.weight.flatten().numpy()); del m
            pos_all.append(i * 5 + jj); cols_.append(H_COLOR[h])
    vp = ax.violinplot(data, positions=pos_all, widths=0.85, showextrema=False, showmedians=False, bw_method=0.3)
    for body, c in zip(vp['bodies'], cols_):
        body.set_facecolor(c); body.set_edgecolor('k'); body.set_linewidth(0.3); body.set_alpha(1)
    for p_, d in zip(pos_all, data):
        q1, md, q3 = np.percentile(d, [25, 50, 75])
        ax.plot([p_, p_], [q1, q3], color='w', lw=1.2, solid_capstyle='butt'); ax.plot(p_, md, 'o', color='k', ms=1.6)
    ax.axhline(0, color='0.6', lw=0.4, zorder=0)
    ax.set_xticks([i * 5 + 1.5 for i in range(len(DATASETS))]); ax.set_xticklabels(DATASETS)
    ax.set_ylabel('PLM kernel weight'); ax.set_xlim(-1, len(DATASETS) * 5 - 1)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=H_COLOR[h], ec='k', lw=0.3, label=f'H={h}') for h in HORIZONS],
              ncol=4, loc='upper left', bbox_to_anchor=(0.0, 1.13))
    label(ax, f'({next(letters)})', x=-0.06, y=1.02)
    # (f) gamma heatmap
    bot = gridspec.GridSpecFromSubplotSpec(1, 2, outer[2], wspace=0.42, width_ratios=[1.1, 1])
    ax = fig.add_subplot(bot[0])
    M = np.array([[g[(g.dataset == d) & (g.horizon == h) & (g.layer == l)].gamma.item() for h in HORIZONS for l in (1, 2)]
                  for d in DATASETS])
    vmax = float(np.ceil(np.abs(M).max() * 10) / 10)
    im = ax.imshow(M, cmap='RdBu_r', norm=mcolors.TwoSlopeNorm(0, -vmax, vmax), aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.2f}' if abs(M[i, j]) >= 0.005 else f'{M[i, j]:.0e}'.replace('e-0', 'e-'),
                    ha='center', va='center', fontsize=4.6, color='w' if abs(M[i, j]) > 0.6 * vmax else 'k')
    ax.set_yticks(range(len(DATASETS))); ax.set_yticklabels(DATASETS)
    ax.set_xticks(range(8)); ax.set_xticklabels(['L1', 'L2'] * 4)
    for k_, h in enumerate(HORIZONS):
        ax.text(2 * k_ + 0.5, -0.9, f'H={h}', ha='center', va='bottom', fontsize=6)
    for x_ in (1.5, 3.5, 5.5): ax.axvline(x_, color='w', lw=1)
    ax.tick_params(length=0)
    for s_ in ax.spines.values(): s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.set_label(r'$\gamma_\ell=\tanh(a_\ell)$', fontsize=6)
    cb.ax.tick_params(labelsize=5, length=1.5); cb.outline.set_linewidth(0.4)
    label(ax, f'({next(letters)})', x=-0.25, y=1.09)
    # (g) attention reallocation (total variation) by dataset and horizon, mean over layers
    ax = fig.add_subplot(bot[1])
    width = 0.2
    for k_, h in enumerate(HORIZONS):
        vals = [bs[(bs.dataset == d) & (bs.horizon == h)].attn_tv_mean.mean() for d in DATASETS]
        ax.bar(np.arange(len(DATASETS)) + (k_ - 1.5) * width, vals, width, color=H_COLOR[h], ec='k', lw=0.3, label=f'H={h}')
    ax.set_yscale('log'); ax.set_xticks(range(len(DATASETS))); ax.set_xticklabels(DATASETS, rotation=35, ha='right')
    ax.set_ylabel('Attention reallocated by SCA\n(mean TV distance)')
    ax.legend(ncol=2, loc='upper left', fontsize=5.5)
    label(ax, f'({next(letters)})', x=-0.25, y=1.09)
    save(fig, 'fig_weights_gamma')

def figs():
    fig_plm(); fig_attention_all(); fig_weights()

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('verify', 'all'):
        verify()
    if cmd in ('stats', 'all'):
        stats()
    if cmd in ('figs', 'all'):
        figs()
    if cmd in ('plm', 'att', 'wts'):
        dict(plm=fig_plm, att=fig_attention_all, wts=fig_weights)[cmd]()
