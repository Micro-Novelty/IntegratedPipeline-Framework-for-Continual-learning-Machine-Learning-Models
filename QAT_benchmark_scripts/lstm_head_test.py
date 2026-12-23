"""Test the LSTM output-projection (Wy) init using the framework's own LSTMNetwork (per-sample SGD, many-to-one MSE).
Cell weights are identical across inits within a seed (LSTMCell seeds np.random); only Wy differs.
Raw (unscaled) MSE is measured here, because the framework's loss is multiplied by (1-AMR) / AMR."""
import contextlib, io, sys, time
import numpy as np
from unittest import mock
sys.path.insert(0, '/home/claude')
from geometric_init_sketch import geometric_layer      # the corrected / data-calibrated geometric init
with contextlib.redirect_stdout(io.StringIO()):
    from AbstractIntegratedModule import LSTMNetwork

F, T, H, OUT = 10, 20, 32, 1
N_TR, N_VA, EPOCHS, LR = 100, 100, 20, 5e-3

def make_data(seed, target):
    r = np.random.default_rng(1000 + seed)
    w = r.standard_normal(F); v = r.standard_normal(F)
    X = r.standard_normal((N_TR + N_VA, T, F))
    y = np.tanh(X.mean(1) @ w * 2.0) + 0.5 * np.tanh(X[:, -5:].mean(1) @ v) + 0.1 * r.standard_normal(len(X))
    y = (y - y.mean()) / y.std()                              # standardized
    if target == 'zero_mean':    pass
    elif target == 'unit_interval': y = 1 / (1 + np.exp(-y))  # in (0,1), mean ~0.5
    elif target == 'offset_5':   y = y + 5.0
    return X[:N_TR], y[:N_TR].reshape(-1, 1), X[N_TR:], y[N_TR:].reshape(-1, 1)

def make_wy(kind, net, x0, seed):
    r = np.random.default_rng(seed + 77)
    if kind == 'geo':
        real = np.random.default_rng; c = {'n': 0}
        def s(*a, **k): c['n'] += 1; return real(seed * 1000 + c['n'])
        np.random.seed(seed)
        with mock.patch('numpy.random.default_rng', s):
            return net.weight_shaper.weight_shaping(x0)       # exactly what LSTMNetwork.forward does lazily
    if kind == 'he_head':                                         # He for the head: N(0, sqrt(2/fan_in)), fan_in = H
        return r.standard_normal((OUT, H)) * np.sqrt(2.0 / H)
    if kind == 'lsuv_head':                                       # orthogonal + scale to unit pre-activation variance on real hs
        hs = np.vstack([net.cell.forward(x)[0] for x in x0])
        g = r.standard_normal((H, OUT)); q, _ = np.linalg.qr(g); W = q[:, :OUT]
        for _ in range(10):
            v = (hs @ W).var()
            if abs(v - 1.0) < 0.05: break
            W = W / np.sqrt(v + 1e-12)
        return W.T
    if kind.startswith('sketch'):
        # calibrate from the cell's ACTUAL hidden states (the head's real input), then transpose to (OUT, H)
        hs = np.vstack([net.cell.forward(x)[0] for x in x0])
        kw = {}
        if 'g1' in kind: kw['ame_gain_range'] = (1.0, 1.0)         # AME gain disabled (benchmark showed it hurts)
        if 'spec' in kind: kw['use_original_signals'] = False
        W, _ = geometric_layer(hs, OUT, np.random.default_rng(seed + 5), last=True, **kw)
        if kind.endswith('_small'):                              # rescale so initial prediction std ~ Glorot's (0.28)
            W = W * (0.28 / np.sqrt(np.mean((hs @ W) ** 2) + 1e-12))
        return W.T
    l = np.sqrt(6 / (H + OUT))
    if kind == 'glorot':     return r.uniform(-l, l, (OUT, H))
    if kind == 'abs_glorot': return np.abs(r.uniform(-l, l, (OUT, H)))          # non-negative, Glorot scale
    if kind == 'u01':        return r.uniform(0, 1, (OUT, H))                   # plain non-negative, geo-like
    if kind == 'u_signed':   return r.uniform(-1, 1, (OUT, H))                  # same E[w^2] as u01, signed
    if kind == 'cellscale':  return r.standard_normal((OUT, H)) * np.sqrt(2.0 / (F + H))   # LSTMCell's own default scale
    raise ValueError(kind)

def val_mse(net, Xv, Yv):
    e = [(net.forward(x)[0][-1] - y) ** 2 for x, y in zip(Xv, Yv)]
    return float(np.mean(e))

def run(kind, target, seed, lr=None):
    lr = LR if lr is None else lr
    if kind == 'glorot_lr3x': kind, lr = 'glorot', 3 * lr     # tuned-baseline reference
    Xtr, Ytr, Xv, Yv = make_data(seed, target)
    net = LSTMNetwork(None, F, H, OUT, seed=seed)             # cell init seeded -> identical across inits
    net.Wy = make_wy(kind, net, Xtr[:20] if (kind.startswith('sketch') or kind=='lsuv_head') else Xtr[0], seed)
    out = {'init_val': val_mse(net, Xv, Yv), 'init_pred_std': float(np.std([net.forward(x)[0][-1] for x in Xv]))}
    rng = np.random.default_rng(seed); curve = []
    for ep in range(1, EPOCHS + 1):
        tr = []
        for j in rng.permutation(N_TR):
            _, preds = net.train_step(Xtr[j], Ytr[j], lr=lr, AMR=0.9, log_grad_health=False)
            tr.append(float(np.mean((preds[-1] - Ytr[j]) ** 2)))
        if ep in (1, 5, 20): curve.append((ep, float(np.mean(tr)), val_mse(net, Xv, Yv)))
    out['curve'] = curve
    return out

if __name__ == '__main__':
    kinds = ['geo', 'sketch', 'sketch_g1', 'sketch_spec_g1', 'u_signed', 'glorot', 'glorot_lr3x']
    targets = sys.argv[1].split(',') if len(sys.argv) > 1 else ['zero_mean', 'unit_interval', 'offset_5']
    seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    for tg in targets:
        print(f'\n### target = {tg}   (val MSE, raw; mean over {len(seeds)} seeds)', flush=True)
        print(f'  {"init":<11}{"init pred std":>14}{"init val":>10}{"val@ep1":>10}{"val@ep5":>10}{"val@ep20":>10}{"  std@20":>9}', flush=True)
        for kd in kinds:
            R = [run(kd, tg, s) for s in seeds]
            v = lambda e: np.array([r['curve'][[c[0] for c in r['curve']].index(e)][2] for r in R])
            print(f'  {kd:<11}{np.mean([r["init_pred_std"] for r in R]):>14.3f}{np.mean([r["init_val"] for r in R]):>10.3f}'
                  f'{v(1).mean():>10.3f}{v(5).mean():>10.3f}{v(20).mean():>10.3f}{v(20).std():>9.3f}', flush=True)
