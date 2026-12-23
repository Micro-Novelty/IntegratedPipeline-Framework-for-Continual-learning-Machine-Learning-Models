"""
geometric_init_sketch.py
========================
A SKETCH of how to keep the geometric signal (AME, anisotropy, eigen-structure) alive in the
weights, instead of cancelling it with `/= np.max(np.abs(W))`.

Why the old version loses the signal
    W = uniform(0, f(AME, anisotropy, k, ...))      # the signal only sets the upper bound...
    W /= max(|W|)                                   # ...and this line divides the bound away -> plain U(0,1)

Principle used here
    Never normalize away the quantity you want to carry. Let the data statistics control two things
    that survive to the final weights:
      (1) DIRECTION  - how much each output unit is aligned with the data's principal directions
                       (controlled by anisotropy: more anisotropic data -> more alignment)
      (2) GAIN       - a bounded multiplier on the activation scale (controlled by AME)
    The overall scale itself is *calibrated from the data* (LSUV-style: make pre-activations hit a
    target variance), which is a legitimate use of the data, not a cancellation of the signal.

The two mappings (anisotropy -> alignment, AME -> gain) are HYPOTHESES. They are bounded so they
cannot break training, but they have NOT been benchmarked. Treat this as a starting point.
"""
import numpy as np


# --------------------------------------------------------------------------- signals
def original_signals(X):
    """Your AME / anisotropy, as computed in GeometricWeightShaping (np.gradient along rows+cols)."""
    g = np.gradient(X)
    mean_vec_mag = np.mean(np.linalg.norm(g, axis=-1))
    x_mag = np.mean(np.linalg.norm(X, axis=-1))
    ame = np.log1p(x_mag) * np.log1p(mean_vec_mag)
    val = [np.linalg.norm(v) for v in g]
    aniso = np.std(val) / (np.mean(val) + 1e-12)          # in [0, 1): |a-b|/(a+b) of the two gradient norms
    return ame, aniso


def spectral_signals(X):
    """Row-order-invariant alternatives + the eigen-structure your encoder computes but never uses."""
    Xc = X - X.mean(0, keepdims=True)
    cov = np.atleast_2d(np.cov(Xc, rowvar=False))
    ev, V = np.linalg.eigh(cov)
    ev, V = ev[::-1].clip(min=0), V[:, ::-1]               # descending
    p = ev / (ev.sum() + 1e-12)
    eff_rank = np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))          # entropy-based effective rank
    aniso = 1.0 - eff_rank / len(ev)                                  # 0 = isotropic, ->1 = one dominant axis
    k90 = int(np.searchsorted(np.cumsum(p), 0.90) + 1)                # your "k"
    return dict(V=V, k=k90, aniso=float(aniso), eff_rank=float(eff_rank))


# --------------------------------------------------------------------------- one layer
def ame_reference(X, seed=0):
    """AME of standard-Gaussian noise with X's shape: the 'structureless data' baseline for this layer."""
    return original_signals(np.random.default_rng(seed).standard_normal(X.shape))[0]


def survival_fraction(W, bits):
    """Fraction of weights that quantize to a NONZERO level (per-tensor symmetric max-abs, levels +-(2^(b-1)-1))."""
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(W).max() / qmax
    return float(np.mean(np.round(np.abs(W) / scale) >= 1))


def flatten_shape(W, tau):
    """Rank-based reshaping of the weight distribution. tau=0: standardized W unchanged; tau=1: exactly uniform
    (unit variance). Ordering/sign structure of W (hence any alignment) is preserved; only the marginal shape changes."""
    v = W.ravel()
    z = (v - v.mean()) / (v.std() + 1e-12)
    r = np.empty(len(v))
    r[np.argsort(v)] = (np.arange(len(v)) + 0.5) / len(v)
    u = np.sqrt(3.0) * (2.0 * r - 1.0)
    return ((1.0 - tau) * z + tau * u).reshape(W.shape)


def auto_tau(W, bits, target_density=0.4):
    """Smallest tau in {0, .1, ..., 1} whose reshaped weights keep >= target_density nonzero at `bits`."""
    for tau in np.linspace(0.0, 1.0, 11):
        if survival_fraction(flatten_shape(W, tau), bits) >= target_density:
            return float(tau)
    return 1.0


def geometric_layer(X, fan_out, rng, *, last=False, use_original_signals=True,
                    ame_gain_range=(1.0, 1.4), gain_mode='sigmoid', gain_slope=0.2, ame_ref=None, align=True, align_strength=None,
                    shape_tau=None, bits=None, target_density=0.4):
    """Return W of shape (X.shape[1], fan_out), signed, with the geometric signal preserved.

    X : the *actual input to this layer* (raw data for layer 1, hidden activations for later layers).
    """
    n, d = X.shape
    sp = spectral_signals(X)
    ame, aniso_orig = original_signals(X)
    aniso = aniso_orig if use_original_signals else sp['aniso']
    aniso = float(np.clip(aniso, 0.0, 0.95))
    if align_strength is not None:        # EXPERIMENT: set the aligned-component energy fraction directly (decoupled from anisotropy)
        aniso = float(np.clip(align_strength, 0.0, 0.95))
    if not align:                         # ABLATION: switch the PCA-alignment component off (pure random direction)
        aniso = 0.0

    # (1) DIRECTION: variance-preserving mix of a random component and a PC-aligned component.
    W_rand = rng.standard_normal((d, fan_out))
    k = max(1, min(sp['k'], d))
    W_align = sp['V'][:, :k] @ rng.standard_normal((k, fan_out))     # each unit = random combo of top-k PCs
    W_rand /= W_rand.std() + 1e-12                                    # (component-wise normalisation is fine:
    W_align /= W_align.std() + 1e-12                                  #  the MIX WEIGHTS below carry the signal)
    W = np.sqrt(1.0 - aniso) * W_rand + np.sqrt(aniso) * W_align

    # (1b) SHAPE (optional): reshape the marginal weight distribution; fixed shape_tau, or chosen from the target bit-width
    tau_used = 0.0
    if shape_tau is None and bits is not None:
        shape_tau = auto_tau(W, bits, target_density)
    if shape_tau:
        W = flatten_shape(W, shape_tau)
        tau_used = float(shape_tau)

    # (2) GAIN: bounded, from AME (AMR = sigmoid(AME) in [0.5, 1) because AME >= 0).
    amr = 1.0 / (1.0 + np.exp(-ame))      # NOTE: AME is usually >1.5, so sigmoid saturates -> gain sits near the top of
                                          # its range for most data. If you want AME to discriminate between datasets,
                                          # replace this with a centred map, e.g. gain = 1 + 0.2*np.tanh(ame - ame_ref).
    lo, hi = ame_gain_range
    gain = lo + (hi - lo) * (amr - 0.5) / 0.5
    if gain_mode == 'tanh':               # centred map: gain = 1 for structureless data, <1 / >1 around it
        ref = ame_reference(X) if ame_ref is None else ame_ref
        gain = 1.0 + gain_slope * np.tanh(ame - ref)

    # (3) CALIBRATE: scale so pre-activations have variance 2*gain^2 (ReLU layers) or gain^2 (linear output).
    z = X @ W
    target = (1.0 if last else 2.0) * gain ** 2
    W *= np.sqrt(target / (np.mean(z ** 2) + 1e-12))

    aligned = float(np.sum((sp['V'][:, :k].T @ W) ** 2) / (np.sum(W ** 2) + 1e-12))
    info = dict(ame=float(ame), aniso=aniso, k=k, gain=float(gain), tau=tau_used,
                aligned_energy=aligned,
                enrichment=aligned / (k / d))      # 1.0 = no better than random weights; >1 = aligned with top-k PCs
    return W, info


# --------------------------------------------------------------------------- whole network
def geometric_init(sizes, X, seed=0, **kw):
    """Layer-by-layer: each layer sees the (float, ReLU) activations of the previous one."""
    rng = np.random.default_rng(seed)               # seeded -> reproducible
    Ws, infos, h = [], [], X
    for i, fan_out in enumerate(sizes[1:]):
        last = i == len(sizes) - 2
        W, info = geometric_layer(h, fan_out, rng, last=last, **kw)
        Ws.append(W); infos.append(info)
        if not last:
            h = np.maximum(0.0, h @ W)
    return Ws, infos


# --------------------------------------------------------------------------- demo / sanity checks
if __name__ == '__main__':
    from sklearn.datasets import make_classification, load_digits
    from sklearn.preprocessing import StandardScaler

    print('=== 1. Is the signal actually reaching the weights? (it should vary with the data) ===')
    rng = np.random.default_rng(0)
    iso = rng.standard_normal((500, 10))                                         # isotropic data
    aniso_data = rng.standard_normal((500, 10)) @ np.diag([6, 3, 1, .5, .3, .2, .1, .1, .1, .1])  # one-ish dominant axes
    for name, D in [('isotropic data', iso), ('anisotropic data', aniso_data)]:
        _, inf = geometric_layer(D, 32, np.random.default_rng(1))
        print(f'  {name:<17} aniso={inf["aniso"]:.2f}  k90={inf["k"]:>2}  AME gain={inf["gain"]:.2f}  '
              f'alignment vs random={inf["enrichment"]:.2f}x (1.0 = none)')
    print('  (old code: W was U(0,1) after /= max regardless of data)')

    print('\n=== 2. Weight statistics, digits 64-64-64-10 ===')
    Xd = StandardScaler().fit_transform(load_digits().data)
    Ws, infos = geometric_init([64, 64, 64, 10], Xd, seed=0)
    he = [np.random.default_rng(i).normal(0, np.sqrt(2 / a), (a, b)) for i, (a, b) in enumerate(zip([64, 64, 64], [64, 64, 10]))]
    for i, (W, inf) in enumerate(zip(Ws, infos)):
        print(f'  layer {i+1}: std={W.std():.3f} (He {he[i].std():.3f})  min={W.min():+.2f} max={W.max():+.2f} '
              f'frac>0={np.mean(W>0):.2f}  | aniso={inf["aniso"]:.2f} k={inf["k"]} gain={inf["gain"]:.2f}')

    print('\n=== 3. Smoke test only (NOT a benchmark): plain SGD lr=0.1, 300 epochs, linear output ===')
    import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from geo_plain import train_eval, get_data, CFGS, init_weights
        for cfg in ('multi3', 'scarce3'):
            res = {'he': [], 'sketch': []}
            for s in range(8):
                Xtr, ytr, Xte, yte = get_data(cfg, s, s); nc = CFGS[cfg]['n_classes']; sz = [Xtr.shape[1], 64, 64, nc]
                res['he'].append(train_eval(init_weights('he', sz, Xtr, s), Xtr, ytr, Xte, yte, nc, 'sgd', 0.1, 300)[0])
                res['sketch'].append(train_eval(geometric_init(sz, Xtr, s)[0], Xtr, ytr, Xte, yte, nc, 'sgd', 0.1, 300)[0])
            print(f'  {cfg:<8} he {np.mean(res["he"]):.3f} ± {np.std(res["he"]):.3f}   sketch {np.mean(res["sketch"]):.3f} ± {np.std(res["sketch"]):.3f}')
    except Exception as e:
        print('  (skipped: needs geo_plain.py + AbstractIntegratedModule.py next to this file)', e)
