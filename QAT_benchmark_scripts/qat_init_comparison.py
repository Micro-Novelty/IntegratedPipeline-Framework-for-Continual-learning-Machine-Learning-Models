"""
qat_init_comparison.py
======================
Compares  QAT + Geometric weight init  vs  QAT + He init  for the MLP in
AbstractIntegratedModule.py  (classification only).

Put this file next to AbstractIntegratedModule.py and run:

    python qat_init_comparison.py                 # full run (10 trials)
    python qat_init_comparison.py --quick         # smoke test (~1 min)
    python qat_init_comparison.py --bits 8 4 2 --trials 20 --per-channel

What it measures, per dataset / bit-width, over N independent trials
(different split + different init seed each trial):

    FP32        : normal float training, float eval            (reference)
    PTQ         : FP32-trained weights quantized after the fact (no QAT)
    QAT         : fake-quant in the forward pass, STE backward  (quant from epoch 0)

for BOTH inits ('he' and 'geo').  The part you care about is the mean AND the
std of QAT accuracy across trials, because the geometric init's selling point
is consistency.  A paired difference (same split, same trial) is printed too.

The QAT code is intentionally isolated in the section marked "QAT PRIMITIVES"
(QuantConfig, fake_quant_*, ActObserver, QATDense) so you can lift it straight
into your own training loop.

Design choices (change them in QuantConfig / CLI if your target differs):
  * weights : symmetric, per-tensor by default (--per-channel for per-output-channel)
              levels = [-(2^(b-1)-1), +(2^(b-1)-1)]  -> 2-bit is ternary {-1,0,+1}
  * activations : asymmetric (min/max EMA observer), a_bits=8 by default,
                  applied to every layer's INPUT (incl. the model input)
  * logits : not quantized (int32 accumulator -> dequant -> softmax)
  * biases : kept in float (standard for int8 inference: int32 bias)
  * STE : gradient passes straight through round(); activations are masked
          outside their observed range, weights are never clipped (max-abs scale)
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from dataclasses import dataclass
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The framework prints a couple of banner lines on import; keep our output clean.
with contextlib.redirect_stdout(io.StringIO()):
    from AbstractIntegratedModule import (  # noqa: E402
        MLP, Dense, GeometricWeightShaping, Loss,
    )

from sklearn.datasets import load_breast_cancer, load_digits, load_wine  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


# =============================================================================
#  QAT PRIMITIVES  (portable: lift this section into your own framework)
# =============================================================================

@dataclass
class QuantConfig:
    enabled: bool = True
    w_bits: int = 8
    a_bits: int = 8
    per_channel: bool = False      # weights: one scale per output unit
    act_momentum: float = 0.9      # EMA momentum of the activation range observer


def fake_quant_weight(W, bits, per_channel=False):
    """Symmetric uniform fake-quant. Returns the dequantized weights (float).

    Straight-through estimator: the caller uses the *unquantized* W for the
    gradient (dW is computed from the quantized forward, applied to float W).
    Because the scale is max-abs, nothing is clipped, so the STE mask is all-ones.
    """
    qmax = 2 ** (bits - 1) - 1
    axis = 0 if per_channel else None            # W is (in, out): reduce over `in`
    amax = np.max(np.abs(W), axis=axis, keepdims=per_channel)
    scale = np.maximum(amax, 1e-12) / qmax
    q = np.clip(np.round(W / scale), -qmax, qmax)
    return q * scale


class ActObserver:
    """Tracks an EMA of min/max and fake-quantizes asymmetrically to `bits`."""

    def __init__(self, bits, momentum=0.9):
        self.bits = bits
        self.momentum = momentum
        self.lo = None
        self.hi = None

    def reset(self, bits=None):
        if bits is not None:
            self.bits = bits
        self.lo = self.hi = None

    def _update(self, x):
        lo, hi = float(x.min()), float(x.max())
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            m = self.momentum
            self.lo = m * self.lo + (1 - m) * lo
            self.hi = m * self.hi + (1 - m) * hi

    def fake_quant(self, x, update):
        if update or self.lo is None:
            self._update(x)
        lo, hi = min(self.lo, 0.0), max(self.hi, 0.0)     # zero must be representable
        levels = 2 ** self.bits - 1
        scale = max(hi - lo, 1e-12) / levels
        zp = np.round(-lo / scale)
        q = np.clip(np.round(x / scale) + zp, 0, levels)
        out = (q - zp) * scale
        mask = ((x >= lo) & (x <= hi)).astype(x.dtype)     # STE clip mask
        return out, mask


class QATDense(Dense):
    """Dense with fake-quantized weights + input activations (STE backward).

    Subclasses your Dense, so MLP.backward / MLP.apply_gradients / AdamOptimizer
    work unchanged. Master weights `self.W` stay float; the optimizer updates them.
    """

    def __init__(self, *args, qcfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.qcfg = qcfg or QuantConfig(enabled=False)
        self.in_obs = ActObserver(self.qcfg.a_bits, self.qcfg.act_momentum)
        self.update_obs = True
        self._Wq = None
        self._xmask = None

    def set_qcfg(self, qcfg):
        self.qcfg = qcfg
        self.in_obs.reset(bits=qcfg.a_bits)
        self.in_obs.momentum = qcfg.act_momentum

    def forward(self, x, perf_score=1.0, mode='classification'):
        x = self._fit_features(self._prepare_input(x))
        if self.qcfg.enabled:
            x, self._xmask = self.in_obs.fake_quant(x, update=self.update_obs)
            Wq = fake_quant_weight(self.W, self.qcfg.w_bits, self.qcfg.per_channel)
        else:
            self._xmask = None
            Wq = self.W
        self._Wq = Wq
        self.x = x
        self.z = x @ Wq + self.b
        self.a = self.activation(self.z) if self.activation else self.z
        return self.a

    def backward(self, da, lr=None, perf_score=1.0, clip_value=1.0, momentum=0.9):
        eps = 1e-5
        da = np.asarray(da, dtype=np.float64)
        dz = da * self.activation_derivative(self.z) if self.activation_derivative else da
        dW = self.x.T @ dz                       # STE: grad w.r.t. quantized W -> float W
        db = dz.sum(axis=0, keepdims=True)
        dx = dz @ self._Wq.T                     # backprop through the *quantized* weights
        if self._xmask is not None:
            dx = dx * self._xmask                # STE clip mask of the input fake-quant
        total_norm = np.sqrt(np.sum(dW ** 2) + np.sum(db ** 2))
        if total_norm > clip_value:              # same global-norm clipping as Dense
            s = clip_value / (total_norm + eps)
            dW, db = dW * s, db * s
        self.grads = {'W1': dW, 'b1': db}
        return dx, self.grads


# =============================================================================
#  INITS
# =============================================================================

def he_init_weights(sizes, seed):
    """Identical to Dense._init_weights: N(0, sqrt(2/fan_in)), per-layer seed."""
    Ws = []
    for i, (fin, fout) in enumerate(zip(sizes[:-1], sizes[1:])):
        rng = np.random.default_rng(seed + i)
        Ws.append(rng.normal(0.0, np.sqrt(2.0 / fin), (fin, fout)))
    return Ws


def u01_init_weights(sizes, seed):
    """CONTROL init (not geometric): plain U(0,1), all-positive, no data dependence.
    Used with --control to check whether geometric's behaviour comes from its
    *geometry* or just from its weight distribution (non-negative, large, flat)."""
    return [np.random.default_rng(seed + i).uniform(0.0, 1.0, (fin, fout))
            for i, (fin, fout) in enumerate(zip(sizes[:-1], sizes[1:]))]


def geometric_init_weights(sizes, X, seed):
    """Calls your GeometricWeightShaping.weight_shaping layer by layer, feeding
    each layer the (float) activations of the previous one, as Dense would.

    NOTE: GeometricWeightShaping uses an *unseeded* np.random.default_rng() and
    np.random.uniform internally, so we seed both here to make trials reproducible.
    """
    np.random.seed(seed)
    real_rng = np.random.default_rng
    counter = {'n': 0}

    def seeded_rng(*a, **k):
        counter['n'] += 1
        return real_rng(seed * 1000 + counter['n'])

    Ws, h = [], X
    with mock.patch('numpy.random.default_rng', seeded_rng):
        for i, (fin, fout) in enumerate(zip(sizes[:-1], sizes[1:])):
            W = np.asarray(GeometricWeightShaping(fin, fout).weight_shaping(h), dtype=np.float64)
            if W.shape != (fin, fout) or not np.all(np.isfinite(W)):
                raise RuntimeError(f'geometric init produced invalid weights for layer {i}')
            Ws.append(W)
            if i < len(sizes) - 2:
                h = np.maximum(0.0, h @ W)               # relu, zero bias
    return Ws


# =============================================================================
#  MODEL / TRAIN / EVAL HELPERS
# =============================================================================

def build_model(sizes, init_weights, qcfg, lr):
    m = MLP()
    for i, (fin, fout) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        layer = QATDense(fin, fout, activation=None if last else 'relu', lr=lr, qcfg=qcfg)
        layer.W = np.ascontiguousarray(init_weights[i].copy(), dtype=np.float64)
        layer._init_optimizer()                  # Adam, weight_decay=1e-4 (as in Dense)
        m.add(layer)
    return m


def set_quant(model, qcfg):
    for l in model.layers:
        l.set_qcfg(qcfg)


def forward_probs(model, X, update_obs):
    out = X
    for l in model.layers:
        l.update_obs = update_obs
        out = l.forward(out)
    return model.softmax.forward(out)


def accuracy(model, X, y):
    return float(np.mean(np.argmax(forward_probs(model, X, update_obs=False), axis=1) == y))


def train(model, X, Y, epochs):
    final_loss = np.nan
    for _ in range(epochs):
        probs = forward_probs(model, X, update_obs=True)
        final_loss = Loss.categorical_crossentropy(Y, probs)
        grad = Loss.softmax_crossentropy_derivative(Y, probs)
        model.backward(grad)
        model.apply_gradients()
    return final_loss


def calibrate(model, X):
    """PTQ activation-range calibration (one pass over the training data)."""
    forward_probs(model, X, update_obs=True)


# =============================================================================
#  DATA
# =============================================================================

DATASETS = {
    # name: (loader, n_train or None for 'everything left after the test split')
    'digits':         (load_digits, None),
    'digits_scarce':  (load_digits, 150),     # ~15 samples/class: your "scarce data" regime
    'wine':           (load_wine, None),
    'breast_cancer':  (load_breast_cancer, None),
}


def make_split(name, seed):
    loader, n_train = DATASETS[name]
    X, y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    if n_train is not None and n_train < len(Xtr):
        Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=n_train, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte


# =============================================================================
#  EXPERIMENT
# =============================================================================

def run_trial(name, seed, args):
    Xtr, ytr, Xte, yte = make_split(name, seed)
    n_classes = int(max(ytr.max(), yte.max()) + 1)
    Y = np.eye(n_classes)[ytr]
    sizes = [Xtr.shape[1]] + list(args.hidden) + [n_classes]

    res = {}
    inits = ('he', 'geo') + (('u01',) if args.control else ())
    for init in inits:
        t0 = time.time()
        try:
            W0 = (he_init_weights(sizes, seed) if init == 'he'
                  else u01_init_weights(sizes, seed) if init == 'u01'
                  else geometric_init_weights(sizes, Xtr, seed))
        except Exception as e:                    # geometric init can fail on degenerate data
            print(f'    [!] {init} init failed on {name} seed={seed}: {e}')
            continue

        # ---- FP32 reference + PTQ from that same trained model --------------------
        fp = build_model(sizes, W0, QuantConfig(enabled=False), args.lr)
        train(fp, Xtr, Y, args.epochs)
        r = {'fp32': accuracy(fp, Xte, yte), 'ptq': {}, 'qat': {}}
        for b in args.bits:
            set_quant(fp, QuantConfig(True, b, args.a_bits, args.per_channel))
            calibrate(fp, Xtr)
            r['ptq'][b] = accuracy(fp, Xte, yte)

        # ---- QAT from the SAME starting weights (quant active from epoch 0) --------
        for b in args.bits:
            q = build_model(sizes, W0, QuantConfig(True, b, args.a_bits, args.per_channel), args.lr)
            train(q, Xtr, Y, args.epochs)
            r['qat'][b] = accuracy(q, Xte, yte)

        res[init] = r
        print(f'    {name:<14} seed={seed:<3} {init:<3} fp32={r["fp32"]:.3f}  '
              + '  '.join(f'q{b}={r["qat"][b]:.3f}' for b in args.bits)
              + f'   ({time.time() - t0:.1f}s)', flush=True)
    return res


def paired_p(a, b):
    try:
        from scipy.stats import wilcoxon
        d = np.asarray(a) - np.asarray(b)
        if np.allclose(d, 0):
            return 1.0
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float('nan')


def summarize(all_res, args):
    out = {}
    print('\n' + '=' * 100)
    print(f'RESULTS  (test accuracy, mean ± std over trials | hidden={args.hidden} '
          f'epochs={args.epochs} a_bits={args.a_bits} '
          f'{"per-channel" if args.per_channel else "per-tensor"} weights)')
    print('=' * 100)
    for name, trials in all_res.items():
        paired = [t for t in trials if 'he' in t and 'geo' in t]
        if not paired:
            continue
        n = len(paired)
        print(f'\n[{name}]  n={n} paired trials')
        print(f'  {"setting":<12}{"He init":>18}{"Geometric init":>20}{"geo − he":>12}{"wilcoxon p":>13}')
        out[name] = {}

        def row(label, getter):
            he = np.array([getter(t['he']) for t in paired])
            geo = np.array([getter(t['geo']) for t in paired])
            d = geo - he
            print(f'  {label:<12}{he.mean():>10.3f} ± {he.std():.3f}{geo.mean():>12.3f} ± {geo.std():.3f}'
                  f'{d.mean():>+12.3f}{paired_p(geo, he):>13.3f}')
            return {'he_mean': he.mean(), 'he_std': he.std(), 'geo_mean': geo.mean(),
                    'geo_std': geo.std(), 'diff_mean': d.mean(), 'wins_geo': int((d > 0).sum()),
                    'wins_he': int((d < 0).sum())}

        out[name]['fp32'] = row('FP32', lambda r: r['fp32'])
        for b in args.bits:
            out[name][f'ptq_w{b}'] = row(f'PTQ  w{b}', lambda r, b=b: r['ptq'][b])
        for b in args.bits:
            out[name][f'qat_w{b}'] = row(f'QAT  w{b}', lambda r, b=b: r['qat'][b])

    if args.control:
        print('\n' + '-' * 100)
        print('CONTROL  plain U(0,1) init (no geometry) -- QAT test accuracy, mean ± std')
        print('-' * 100)
        for name, trials in all_res.items():
            ctl = [t for t in trials if 'u01' in t]
            if not ctl:
                continue
            cells = []
            for b in args.bits:
                v = np.array([t['u01']['qat'][b] for t in ctl])
                cells.append(f'w{b}={v.mean():.3f} ± {v.std():.3f}')
            print(f'  {name:<14} ' + '   '.join(cells))

    # one-line verdict per bit width, pooled over datasets (mean of per-dataset diffs)
    print('\n' + '-' * 100)
    print('POOLED QAT  (geo − he, mean over datasets; and avg std across trials)')
    print('-' * 100)
    for b in args.bits:
        keys = [out[n][f'qat_w{b}'] for n in out]
        if not keys:
            continue
        d = np.mean([k['diff_mean'] for k in keys])
        s_he = np.mean([k['he_std'] for k in keys])
        s_geo = np.mean([k['geo_std'] for k in keys])
        print(f'  w{b}: mean diff {d:+.3f} | avg std he={s_he:.3f} geo={s_geo:.3f} '
              f'| geo wins {sum(k["wins_geo"] for k in keys)} / he wins {sum(k["wins_he"] for k in keys)} trials')
    print('\nCaveat: n is small, so treat p-values as indicative, not conclusive. '
          'Raise --trials for firmer conclusions.')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument('--bits', nargs='+', type=int, default=[8, 4, 3, 2], help='weight bit-widths')
    ap.add_argument('--a-bits', type=int, default=8, help='activation bit-width')
    ap.add_argument('--per-channel', action='store_true')
    ap.add_argument('--hidden', nargs='+', type=int, default=[64, 64])
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='qat_init_results.json')
    ap.add_argument('--control', action='store_true',
                    help="also run a plain U(0,1) init to separate 'geometry' from 'weight distribution'")
    ap.add_argument('--quick', action='store_true', help='3 trials, 100 epochs, bits 8/4/2')
    args = ap.parse_args()
    if args.quick:
        args.trials, args.epochs, args.bits = 3, 100, [8, 4, 2]

    all_res = {}
    t0 = time.time()
    for name in args.datasets:
        print(f'\n== {name} ==')
        all_res[name] = [run_trial(name, args.seed + t, args) for t in range(args.trials)]

    summary = summarize(all_res, args)
    with open(args.out, 'w') as f:
        json.dump({'args': vars(args), 'summary': summary}, f, indent=2, default=float)
    print(f'\nSaved {args.out}  (total {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
