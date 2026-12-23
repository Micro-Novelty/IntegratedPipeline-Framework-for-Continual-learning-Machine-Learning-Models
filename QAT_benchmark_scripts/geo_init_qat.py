"""
geo_init_qat.py  --  portable geometric (tanh-gain) weight init for QAT MLP *classifiers*
=====================================================================================
Depends on numpy only. Drop it next to your framework.

    from geo_init_qat import geo_init, load_into_mlp, describe

    Ws = geo_init([in_dim, 64, 64, n_classes], X_train, seed=0)             # 3-8 bit QAT: geometric sketch-tanh
    Ws = geo_init([in_dim, 64, 64, n_classes], X_train, seed=0, bits=2)     # ternary: calibrated-uniform base (see below)
    # or, with your MLP / Dense layers already built:
    load_into_mlp(model, X_train, seed=0, bits=2)

Call it ONCE, on the float (master) weights, BEFORE QAT starts. Fake-quant is applied afterwards by your QAT layers.
X_train should be roughly standardized (zero mean, unit variance per feature), as in every test I ran.

What it does, per layer (each layer sees the ReLU activations of the previous one):
  1. DIRECTION  random Gaussian vector mixed with a random combination of the layer input's top-k principal
                directions; the mix weight is sqrt(anisotropy)   (the only genuinely "geometric" part)
  2. GAIN       1 + 0.2 * tanh(AME - AME_noise), AME_noise = AME of N(0,1) data of the same shape
                -> gain is 1 for structureless data, ~0.87-1.0 in practice for ReLU layers
  3. CALIBRATE  scale W so mean(pre-activation^2) = 2*gain^2 (hidden, ReLU) or last_layer_var*gain^2 (logits)
                (LSUV-style variance matching; this step does most of the work)

What my tests showed (small sklearn/synthetic data, 16-60 paired trials; see the conversation for details)
  * QAT 3-8 bit: statistically indistinguishable from He and LSUV (differences <= ~1 point, no robust wins)
  * PTQ 3-bit / 2-bit QAT: calibrated inits (this, LSUV) were steadier / better than He on scarce digits
  * Ablations (alignment off, constant gain 0.9): no detectable difference in plain-MLP benchmark; at most a
    faint, non-significant edge in QAT. Treat the calibration as the reliable part, the geometry as unproven.
Bit-width switch (bits=...)
  bits=None or bits>=3 -> geometric sketch-tanh, exactly as described above.
  bits<=2 (ternary)    -> CALIBRATED UNIFORM base: W ~ U(-1,1), then the same variance calibration; no alignment, no
                          AME gain. Reason: under per-tensor max-abs quantization a Gaussian base keeps only 5-10% of
                          weights non-zero at 2 bits, a uniform base keeps ~50%. In the 2-bit QAT tests this was best or
                          tied-best, and adding the geometric part on top of a flat distribution did not help:
                            scarce digits  .880 +- .016  (He .799 +- .145, sketch-tanh .828 +- .078)   16 trials
                            digits (full)  .830 +- .077  (He .743 +- .200, sketch-tanh .658 +- .184)    8 trials
                            wine .976, breast cancer .965 (all inits tie)
                          It also made 2-bit PTQ usable (scarce digits .635-.682 vs He .289). Tested only with per-tensor
                          symmetric max-abs weight scaling; per-channel or clipped scales may shrink the advantage.

NOT tested / do not use blindly for: regression heads (unit-variance logits are too large there; set
last_layer_var ~0.08), LSTM/conv layers, networks deeper than 3 layers, very wide layers, your TF-IDF data.
"""
import numpy as np

__all__ = ['geo_init', 'load_into_mlp', 'describe']


# --------------------------------------------------------------------------- geometric signals
def _ame_and_anisotropy(X):
    """AME and anisotropy exactly as in GeometricWeightShaping (np.gradient over sample and feature axes)."""
    try:
        g = np.gradient(X)
        mean_vec_mag = np.mean(np.linalg.norm(g, axis=-1))
        norms = [np.linalg.norm(v) for v in g]
        aniso = np.std(norms) / (np.mean(norms) + 1e-12)
    except ValueError:                       # axis too small for a gradient (e.g. a 1-wide layer or 1 sample)
        mean_vec_mag, aniso = 0.0, 0.0
    x_mag = np.mean(np.linalg.norm(X, axis=-1))
    ame = np.log1p(x_mag) * np.log1p(mean_vec_mag)
    return float(ame), float(aniso)


def _principal_directions(X):
    """Eigenvectors of the input covariance (descending) and k = #components covering 90% of the variance."""
    d = X.shape[1]
    if X.shape[0] < 2:
        return np.eye(d), d
    cov = np.atleast_2d(np.cov(X - X.mean(0, keepdims=True), rowvar=False))
    ev, V = np.linalg.eigh(cov)
    ev, V = ev[::-1].clip(min=0), V[:, ::-1]
    p = ev / (ev.sum() + 1e-12)
    k = int(np.searchsorted(np.cumsum(p), 0.90) + 1)
    return V, max(1, min(k, d))


# --------------------------------------------------------------------------- one layer
def _layer(X, fan_out, rng, *, last, gain_slope, last_layer_var, align):
    n, d = X.shape
    ame, aniso = _ame_and_anisotropy(X)
    aniso = float(np.clip(aniso, 0.0, 0.95))
    if not align:
        aniso = 0.0
    V, k = _principal_directions(X)

    # (1) direction: variance-preserving mix of random and PC-aligned components
    W_rand = rng.standard_normal((d, fan_out))
    W_align = V[:, :k] @ rng.standard_normal((k, fan_out))
    W_rand /= W_rand.std() + 1e-12
    W_align /= W_align.std() + 1e-12
    W = np.sqrt(1.0 - aniso) * W_rand + np.sqrt(aniso) * W_align

    # (2) gain: centred on structureless data of the same shape
    ame_ref, _ = _ame_and_anisotropy(np.random.default_rng(0).standard_normal(X.shape))
    gain = 1.0 + gain_slope * np.tanh(ame - ame_ref)

    # (3) calibrate pre-activation second moment
    z = X @ W
    target = (last_layer_var if last else 2.0) * gain ** 2
    W *= np.sqrt(target / (np.mean(z ** 2) + 1e-12))
    return W, dict(ame=ame, aniso=aniso, k=k, gain=float(gain))


def _uniform_layer(X, fan_out, rng, *, last, last_layer_var):
    """Calibrated uniform control: U(-1,1) base + the same variance calibration, no geometry."""
    W = rng.uniform(-1.0, 1.0, (X.shape[1], fan_out))
    z = X @ W
    W *= np.sqrt((last_layer_var if last else 2.0) / (np.mean(z ** 2) + 1e-12))
    return W, dict(base='uniform')


# --------------------------------------------------------------------------- network
def geo_init(sizes, X, seed=0, *, gain_slope=0.2, last_layer_var=1.0, align=True,
             max_samples=4096, return_info=False, bits=None, base='auto', flat_max_bits=2):
    """Weights for an MLP with ReLU hidden layers and a linear output layer.

    sizes   : [in_dim, h1, ..., n_out]
    X       : (n_samples, in_dim) training inputs (roughly standardized)
    seed    : makes the draw reproducible
    align   : False switches the PCA-alignment off (ablation: calibrated random weights with the tanh gain)
    bits    : weight bit-width you will quantize to. With base='auto', bits <= flat_max_bits (default 2) selects the
              calibrated-uniform base; None or larger keeps the geometric sketch-tanh.
    base    : 'auto' | 'geometric' | 'uniform'  (force one or the other regardless of bits)
    Returns : list of float64 arrays, W[i].shape == (sizes[i], sizes[i+1]); biases should start at zero.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != sizes[0]:
        raise ValueError(f'X must be (n, {sizes[0]}), got {X.shape}')
    if X.shape[0] > max_samples:                  # keep row order (AME uses np.gradient over rows)
        idx = np.sort(np.random.default_rng(seed + 12345).choice(X.shape[0], max_samples, replace=False))
        X = X[idx]
    if base not in ('auto', 'geometric', 'uniform'):
        raise ValueError("base must be 'auto', 'geometric' or 'uniform'")
    use_uniform = base == 'uniform' or (base == 'auto' and bits is not None and bits <= flat_max_bits)
    rng = np.random.default_rng(seed)
    Ws, infos, h = [], [], X
    for i, fan_out in enumerate(sizes[1:]):
        last = i == len(sizes) - 2
        if use_uniform:
            W, info = _uniform_layer(h, fan_out, rng, last=last, last_layer_var=last_layer_var)
        else:
            W, info = _layer(h, fan_out, rng, last=last, gain_slope=gain_slope,
                             last_layer_var=last_layer_var, align=align)
            info['base'] = 'geometric'
        if not np.all(np.isfinite(W)):
            raise RuntimeError(f'non-finite weights in layer {i}; check X for NaN/inf or constant columns')
        Ws.append(W)
        infos.append(info)
        if not last:
            h = np.maximum(0.0, h @ W)
    return (Ws, infos) if return_info else Ws


def load_into_mlp(model, X, seed=0, **kw):
    """Assign the init to your MLP (duck-typed for your Dense layers: .input_size, .output_size, .W, .b, ._init_optimizer).

    Verified against a Dense subclass (the QATDense used in qat_init_comparison.py). If your attribute names
    differ, just use geo_init(...) and assign the arrays yourself.
    """
    layers = model.layers
    sizes = [layers[0].input_size] + [l.output_size for l in layers]
    Ws = geo_init(sizes, X, seed, **kw)
    for l, W in zip(layers, Ws):
        l.W = np.ascontiguousarray(W, dtype=np.float64)
        if hasattr(l, 'b'):
            l.b = np.zeros((1, W.shape[1]))
        if hasattr(l, '_init_optimizer'):
            l._init_optimizer()                   # rebuild Adam state for the new weights
    return model


def describe(Ws, bits=(8, 4, 2)):
    """Per-layer sanity print: weight stats and the fraction of weights that survive quantization
    (per-tensor symmetric max-abs scaling, levels +-(2^(b-1)-1)). Very low survival at 2 bits = a near-dead start."""
    for i, W in enumerate(Ws):
        row = f'  layer {i + 1}: shape={W.shape} std={W.std():.3f} min={W.min():+.2f} max={W.max():+.2f} frac>0={np.mean(W > 0):.2f}'
        for b in bits:
            qmax = 2 ** (b - 1) - 1
            scale = np.abs(W).max() / qmax
            row += f' | nonzero@w{b}={np.mean(np.round(np.abs(W) / scale) >= 1):.2f}'
        print(row)


# --------------------------------------------------------------------------- self-check (numpy only)
if __name__ == '__main__':
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20))
    X = rng.standard_normal((400, 20)) @ A
    X = (X - X.mean(0)) / X.std(0)                              # correlated, standardized features
    sizes = [20, 64, 64, 3]

    Ws, info = geo_init(sizes, X, seed=0, return_info=True)
    again = geo_init(sizes, X, seed=0)
    other = geo_init(sizes, X, seed=1)
    print('shapes        :', [w.shape for w in Ws])
    print('deterministic :', all(np.array_equal(a, b) for a, b in zip(Ws, again)),
          '| different seed differs:', not np.array_equal(Ws[0], other[0]))
    print('per-layer info:', [{k: (v if isinstance(v, str) else round(v, 3)) for k, v in i.items()} for i in info])
    describe(Ws)
    h = X
    for i, W in enumerate(Ws):
        z = h @ W
        print(f'  layer {i + 1} pre-activation mean(z^2) = {np.mean(z ** 2):.2f}')
        h = np.maximum(0, z)

    print('\n--- bits=2 -> calibrated-uniform base ---')
    Wu, iu = geo_init(sizes, X, seed=0, bits=2, return_info=True)
    print('bases used    :', [i['base'] for i in iu], '| bits=4 uses:', [i['base'] for i in geo_init(sizes, X, 0, bits=4, return_info=True)[1]])
    print('deterministic :', all(np.array_equal(a, b) for a, b in zip(Wu, geo_init(sizes, X, seed=0, bits=2))))
    describe(Wu)
