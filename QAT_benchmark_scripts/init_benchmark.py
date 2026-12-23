"""
init_benchmark.py -- paired benchmark: geometric-init SKETCH vs LSUV vs He (+ controls/ablations)

Plain numpy MLP, full-batch, LINEAR output layer, 2 hidden ReLU layers (64-64), 300 epochs.
Optimizers: plain SGD lr=0.1 (your no-Adam regime) and Adam lr=0.01.
Every trial = new data split + new init seed; all inits share the SAME split within a trial (paired).

Inits
  he            N(0, sqrt(2/fan_in))
  glorot        U(+-sqrt(6/(fan_in+fan_out)))
  lsuv          orthogonal init, then scale each layer so its pre-activation variance on the training data = 1
  u01           plain U(0,1)  (stand-in for your OLD geometric init: it was U(0,1) after /= max)
  calib_g1      random signed Gaussian, calibrated to the sketch's variance target with gain 1.0      (ablation)
  calib_g138    same, gain 1.38 (the gain the sketch typically picks)                                  (ablation)
  sketch        geometric_init_sketch.geometric_init, your original AME/anisotropy signals
  sketch_spec   same, order-invariant spectral anisotropy
  sketch_g1 / sketch_spec_g1   follow-up variants: sketch with the AME gain disabled (alignment only)
Key ablation: sketch vs calib_g138 isolates the PCA-ALIGNMENT effect; calib_g138 vs calib_g1 isolates GAIN.

    python init_benchmark.py run --trials 30 --out bench.json
    python init_benchmark.py run --trials 30 --inits sketch_g1 sketch_spec_g1 --out bench2.json   # follow-up
    python init_benchmark.py report bench.json [bench2.json]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometric_init_sketch import geometric_init  # noqa: E402

from sklearn.datasets import load_digits, load_wine, make_classification  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

INITS = ['he', 'glorot', 'lsuv', 'u01', 'calib_g1', 'calib_g138', 'sketch', 'sketch_spec']
EXTRA = ['sketch_g1', 'sketch_spec_g1', 'sketch_tanh', 'sketch_spec_tanh', 'sketch_tanh_noalign', 'calib_g09', 'sketch_tanh_a50', 'sketch_tanh_a80', 'sketch_tanh_a95']          # follow-up: sketch with AME gain disabled (alignment only)
ALL_INITS = INITS + EXTRA
OPTS = {'sgd0.1': ('sgd', 0.1), 'adam0.01': ('adam', 0.01)}
MC = {  # make_classification configs
    'multi3': dict(n_samples=600, n_features=20, n_informative=10, n_classes=3, class_sep=1.0),
    'multi5_hard': dict(n_samples=600, n_features=30, n_informative=15, n_classes=5, class_sep=0.8),
    'scarce3': dict(n_samples=150, n_features=20, n_informative=10, n_classes=3, class_sep=1.0),
}
CFGS = list(MC) + ['digits_scarce', 'wine']


# ----------------------------------------------------------------------------- data
def get_data(cfg, seed):
    if cfg in MC:
        X, y = make_classification(random_state=seed, **MC[cfg])
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    else:
        X, y = (load_digits if cfg == 'digits_scarce' else load_wine)(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
        if cfg == 'digits_scarce':
            Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=150, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte


# ----------------------------------------------------------------------------- inits
def _pairs(sizes):
    return list(zip(sizes[:-1], sizes[1:]))


def init_he(sizes, X, seed):
    return [np.random.default_rng(seed + i).normal(0, np.sqrt(2 / a), (a, b)) for i, (a, b) in enumerate(_pairs(sizes))]


def init_glorot(sizes, X, seed):
    return [np.random.default_rng(seed + i).uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b)) for i, (a, b) in enumerate(_pairs(sizes))]


def init_u01(sizes, X, seed):
    return [np.random.default_rng(seed + i).uniform(0, 1, (a, b)) for i, (a, b) in enumerate(_pairs(sizes))]


def _orthogonal(rng, a, b):
    g = rng.standard_normal((max(a, b), min(a, b)))
    q, r = np.linalg.qr(g)
    q = q * np.sign(np.diag(r))
    return q if a >= b else q.T


def init_lsuv(sizes, X, seed, tol=0.05, max_iter=10):
    """Layer-sequential unit-variance init (Mishkin & Matas 2016), numpy/fully-connected version."""
    rng = np.random.default_rng(seed)
    Ws, h = [], X
    for i, (a, b) in enumerate(_pairs(sizes)):
        W = _orthogonal(rng, a, b)
        for _ in range(max_iter):
            v = (h @ W).var()
            if abs(v - 1.0) < tol:
                break
            W = W / np.sqrt(v + 1e-12)
        Ws.append(W)
        if i < len(sizes) - 2:
            h = np.maximum(0, h @ W)
    return Ws


def init_calib(sizes, X, seed, gain):
    """Random signed Gaussian + the sketch's data calibration (target mean(z^2) = 2*gain^2 hidden, gain^2 output)."""
    rng = np.random.default_rng(seed)
    Ws, h = [], X
    for i, (a, b) in enumerate(_pairs(sizes)):
        last = i == len(sizes) - 2
        W = rng.standard_normal((a, b))
        z = h @ W
        W *= np.sqrt((1.0 if last else 2.0) * gain ** 2 / (np.mean(z ** 2) + 1e-12))
        Ws.append(W)
        if not last:
            h = np.maximum(0, h @ W)
    return Ws


def make_init(kind, sizes, X, seed):
    if kind == 'he': return init_he(sizes, X, seed)
    if kind == 'glorot': return init_glorot(sizes, X, seed)
    if kind == 'lsuv': return init_lsuv(sizes, X, seed)
    if kind == 'u01': return init_u01(sizes, X, seed)
    if kind == 'calib_g1': return init_calib(sizes, X, seed, 1.0)
    if kind == 'calib_g138': return init_calib(sizes, X, seed, 1.38)
    if kind == 'sketch': return geometric_init(sizes, X, seed)[0]
    if kind == 'sketch_spec': return geometric_init(sizes, X, seed, use_original_signals=False)[0]
    if kind.startswith('sketch_tanh_a') and kind[13:].isdigit():
        return geometric_init(sizes, X, seed, gain_mode='tanh', align_strength=int(kind[13:]) / 100.0)[0]
    if kind == 'sketch_tanh_noalign': return geometric_init(sizes, X, seed, gain_mode='tanh', align=False)[0]
    if kind == 'calib_g09': return init_calib(sizes, X, seed, 0.9)
    if kind == 'sketch_tanh': return geometric_init(sizes, X, seed, gain_mode='tanh')[0]
    if kind == 'sketch_spec_tanh': return geometric_init(sizes, X, seed, use_original_signals=False, gain_mode='tanh')[0]
    if kind == 'sketch_g1': return geometric_init(sizes, X, seed, ame_gain_range=(1.0, 1.0))[0]
    if kind == 'sketch_spec_g1':
        return geometric_init(sizes, X, seed, use_original_signals=False, ame_gain_range=(1.0, 1.0))[0]
    raise ValueError(kind)


# ----------------------------------------------------------------------------- training
def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _forward(Ws, bs, X):
    acts = [X]
    for i, (W, b) in enumerate(zip(Ws, bs)):
        z = acts[-1] @ W + b
        acts.append(np.maximum(0, z) if i < len(Ws) - 1 else z)
    return acts


def train_eval(Ws0, Xtr, ytr, Xte, yte, nc, opt, lr, epochs):
    Ws = [w.copy() for w in Ws0]
    bs = [np.zeros((1, w.shape[1])) for w in Ws]
    Y, n = np.eye(nc)[ytr], len(Xtr)
    if opt == 'adam':
        m = [np.zeros_like(p) for p in Ws + bs]
        v = [np.zeros_like(p) for p in Ws + bs]
    with np.errstate(all='ignore'):
        for t in range(1, epochs + 1):
            acts = _forward(Ws, bs, Xtr)
            d = (_softmax(acts[-1]) - Y) / n
            gW, gb = [None] * len(Ws), [None] * len(Ws)
            for i in reversed(range(len(Ws))):
                gW[i], gb[i] = acts[i].T @ d, d.sum(0, keepdims=True)
                if i > 0:
                    d = (d @ Ws[i].T) * (acts[i] > 0)
            params, grads = Ws + bs, gW + gb
            if opt == 'sgd':
                for P, G in zip(params, grads):
                    P -= lr * G
            else:
                for k, (P, G) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * G
                    v[k] = 0.999 * v[k] + 0.001 * G * G
                    P -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        logits = _forward(Ws, bs, Xte)[-1]
    ok = bool(np.all(np.isfinite(logits)))
    return float(np.mean(np.argmax(np.nan_to_num(logits), 1) == yte)), ok


# ----------------------------------------------------------------------------- run / report
def run(args):
    out = {}
    for cfg in args.cfgs:
        t0 = time.time()
        res = {f'{i}|{o}': [] for i in args.inits for o in OPTS}
        bad = {k: 0 for k in res}
        for t in range(args.trials):
            Xtr, ytr, Xte, yte = get_data(cfg, t)
            nc = int(max(ytr.max(), yte.max()) + 1)
            sizes = [Xtr.shape[1], 64, 64, nc]
            for kind in args.inits:
                W0 = make_init(kind, sizes, Xtr, t)
                for o, (opt, lr) in OPTS.items():
                    a, ok = train_eval(W0, Xtr, ytr, Xte, yte, nc, opt, lr, args.epochs)
                    res[f'{kind}|{o}'].append(a)
                    bad[f'{kind}|{o}'] += (not ok)
        out[cfg] = {'acc': res, 'diverged': bad}
        print(f'[{cfg}] done in {time.time() - t0:.0f}s', flush=True)
        json.dump(out, open(args.out, 'w'))
    return out


def report(paths):
    from scipy.stats import wilcoxon
    data = {}
    for pth in paths:                                   # merge result files (same seeds -> still paired)
        for c, d in json.load(open(pth)).items():
            data.setdefault(c, {'acc': {}, 'diverged': {}})
            data[c]['acc'].update(d['acc']); data[c]['diverged'].update(d['diverged'])
    cfgs = list(data)
    INITS = [i for i in ALL_INITS if f'{i}|sgd0.1' in data[cfgs[0]]['acc']]
    n = len(next(iter(data[cfgs[0]]['acc'].values())))
    ranks = {o: {i: [] for i in INITS} for o in OPTS}
    print(f'Test accuracy, mean ± std over {n} paired trials (linear output, 64-64 ReLU, 300 epochs)\n')
    for o in OPTS:
        print(f'--- {o} ---')
        print(f'{"":<14}' + ''.join(f'{i:>14}' for i in INITS))
        for c in cfgs:
            row = f'{c:<14}'
            means = {i: np.mean(data[c]['acc'][f'{i}|{o}']) for i in INITS}
            order = sorted(INITS, key=lambda i: -means[i])
            for i in INITS:
                ranks[o][i].append(order.index(i) + 1)
                v = np.array(data[c]['acc'][f'{i}|{o}'])
                row += f'{v.mean():>8.3f}±{v.std():.3f}'.rjust(14)
            print(row)
        print(f'{"avg rank":<14}' + ''.join(f'{np.mean(ranks[o][i]):>14.2f}' for i in INITS) + '   (1 = best)\n')

    print('Paired differences (mean acc diff, wilcoxon p, #cells where A>B among cfg x optimizer; n trials each)')
    pairs = [('sketch', 'he'), ('sketch', 'lsuv'), ('sketch', 'calib_g138'), ('sketch_spec', 'calib_g138'),
             ('calib_g138', 'calib_g1'), ('lsuv', 'he'), ('sketch', 'u01'),
             ('sketch_g1', 'he'), ('sketch_g1', 'lsuv'), ('sketch_g1', 'calib_g1'), ('sketch_g1', 'sketch'),
             ('sketch_spec_g1', 'he'), ('sketch_spec_g1', 'lsuv'), ('sketch_spec_g1', 'calib_g1')]
    for A, B in pairs:
        if A not in INITS or B not in INITS:
            continue
        print(f'\n{A}  vs  {B}')
        wins = 0
        for o in OPTS:
            line = f'  {o:<9}'
            for c in cfgs:
                a, b = np.array(data[c]['acc'][f'{A}|{o}']), np.array(data[c]['acc'][f'{B}|{o}'])
                d = a - b
                p = 1.0 if np.allclose(d, 0) else wilcoxon(a, b).pvalue
                wins += d.mean() > 0
                line += f'  {c}: {d.mean():+.3f} (p={p:.2f})'
            print(line)
        print(f'  -> {A} ahead in {wins} of {len(cfgs) * len(OPTS)} cells')
    dv = {i: sum(data[c]['diverged'][f'{i}|{o}'] for c in cfgs for o in OPTS) for i in INITS}
    print('\nDiverged (non-finite) runs:', {k: v for k, v in dv.items() if v} or 'none')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('--trials', type=int, default=30); r.add_argument('--epochs', type=int, default=300)
    r.add_argument('--cfgs', nargs='+', default=CFGS, choices=CFGS); r.add_argument('--out', default='bench.json')
    r.add_argument('--inits', nargs='+', default=INITS, choices=ALL_INITS)
    p = sub.add_parser('report'); p.add_argument('paths', nargs='+')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else report(a.paths)
