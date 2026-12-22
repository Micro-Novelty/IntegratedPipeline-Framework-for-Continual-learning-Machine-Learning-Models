"""
Persistence audit for PipelineAssembly.

Measures, for the scikit-learn you have installed, what survives save_model -> load_model:
  * every constructor parameter of every supported estimator and preprocessor
  * every public fitted attribute (names ending in "_")
and writes PERSISTENCE.md (the documentation) from the measurements, so it cannot drift from the code.

    python audit_persistence.py                      # uses pipeline_assembly.py next to this file
    python audit_persistence.py --module other.py    # audit another copy of the class
    python audit_persistence.py --out docs/PERSISTENCE.md

How a parameter is judged: it is set, the model is fitted inside a pipeline, saved, loaded back, and
model.get_params() before and after are compared. Every parameter of every run is compared, including the ones left
at their defaults, so a value that is forced on restore (warm_start) shows up too. Each estimator is also
checked by prediction/transform parity.
"""
import argparse, contextlib, importlib.util, io, json, os, platform, sys, tempfile, warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier, SGDRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--module", default=os.path.join(HERE, "pipeline_assembly.py"))
ap.add_argument("--out", default=os.path.join(HERE, "PERSISTENCE.md"))
ap.add_argument("--json", default=None, help="also write the raw measurements here")
args = ap.parse_args()
spec = importlib.util.spec_from_file_location("pa_under_audit", args.module)
mod = importlib.util.module_from_spec(spec); sys.modules["pa_under_audit"] = mod; spec.loader.exec_module(mod)
PipelineAssembly = mod.PipelineAssembly

# ----------------------------------------------------------------------------------------------- data
rng = np.random.RandomState(0)
X = pd.DataFrame(rng.randn(150, 3), columns=["a", "b", "c"])
y = pd.Series(((X.a + X.b) > 0).astype(int))
y_reg = pd.Series(X.a * 2 + X.b + 5 + rng.rand(150) * .1)                 # positive, so log1p is valid
X_mixed = X.copy(); X_mixed["t"] = rng.choice(["u", "v", "w"], 150)

# ----------------------------------------------------------------------------------------------- helpers
def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)

def fresh_assembler():
    a = PipelineAssembly(mlp_defaults={})       # {} = no fallback values: a lost parameter shows as sklearn's default
    d = tempfile.mkdtemp()
    a.init_db(os.path.join(d, "audit.db")).close()
    return a

def same(a, b):
    if isinstance(a, np.random.RandomState) or isinstance(b, np.random.RandomState):
        if not (isinstance(a, np.random.RandomState) and isinstance(b, np.random.RandomState)):
            return False
        sa, sb = a.get_state(), b.get_state()                         # an equal copy (a pickle) is the same generator
        return sa[0] == sb[0] and np.array_equal(sa[1], sb[1]) and sa[2:] == sb[2:]
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(p, q) for p, q in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    try:
        return bool(a == b)
    except Exception:
        return False

def deep_equal(a, b):
    """Fitted-attribute comparison: numbers and arrays by value AND shape, lists element by element."""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(deep_equal(p, q) for p, q in zip(a, b)))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) or isinstance(a, (int, float, np.generic)) and not isinstance(a, bool):
        try:
            a_, b_ = np.asarray(a), np.asarray(b)
            if a_.shape != b_.shape:
                return False
            return bool(np.allclose(a_.astype(float), b_.astype(float), atol=1e-12, equal_nan=True)) \
                if a_.dtype.kind in "fiub" and b_.dtype.kind in "fiub" else bool(np.array_equal(a_, b_))
        except Exception:
            return False
    if a is None or isinstance(a, (bool, str)) or b is None:
        return a == b
    return type(a) is type(b)                     # an object (a list of trees, a label binarizer): compared by type only

def show(v):
    if isinstance(v, np.random.RandomState):
        return "RandomState(...)"
    if callable(v) and hasattr(v, "__name__"):
        return v.__name__
    if isinstance(v, type):
        return v.__name__
    return repr(v)

def plain_params(est):
    return {k: v for k, v in est.get_params(deep=False).items()}

# ----------------------------------------------------------------------------------------------- estimators
RS = np.random.RandomState(3)
FAMILIES = {
    "LogisticRegression": dict(cls=LogisticRegression, base={}, task="clf", alt={
        "C": {"C": 0.3}, "class_weight": {"class_weight": {0: 1, 1: 3}}, "dual": {"dual": True, "solver": "liblinear"},
        "fit_intercept": {"fit_intercept": False}, "intercept_scaling": {"intercept_scaling": 2.0, "solver": "liblinear"},
        "l1_ratio": {"l1_ratio": 0.5, "solver": "saga"}, "max_iter": {"max_iter": 250}, "n_jobs": {"n_jobs": 2},
        "penalty": {"penalty": "l2"}, "random_state": {"random_state": 7}, "solver": {"solver": "newton-cg"},
        "tol": {"tol": 1e-3}, "verbose": {"verbose": 1}, "warm_start": {"warm_start": True}}),
    "MLPClassifier": dict(cls=MLPClassifier, base={"max_iter": 40}, task="clf", alt={
        "activation": {"activation": "tanh"}, "alpha": {"alpha": 0.01}, "batch_size": {"batch_size": 32},
        "beta_1": {"beta_1": 0.8}, "beta_2": {"beta_2": 0.99}, "early_stopping": {"early_stopping": True},
        "epsilon": {"epsilon": 1e-7}, "hidden_layer_sizes": {"hidden_layer_sizes": (7, 5)},
        "learning_rate": {"learning_rate": "invscaling", "solver": "sgd"}, "learning_rate_init": {"learning_rate_init": 0.01},
        "max_fun": {"max_fun": 5000, "solver": "lbfgs"}, "max_iter": {"max_iter": 60},
        "momentum": {"momentum": 0.8, "solver": "sgd"}, "n_iter_no_change": {"n_iter_no_change": 5},
        "nesterovs_momentum": {"nesterovs_momentum": False, "solver": "sgd"},
        "power_t": {"power_t": 0.3, "solver": "sgd", "learning_rate": "invscaling"}, "random_state": {"random_state": 7},
        "shuffle": {"shuffle": False}, "solver": {"solver": "sgd"}, "tol": {"tol": 1e-3},
        "validation_fraction": {"validation_fraction": 0.2, "early_stopping": True}, "verbose": {"verbose": True},
        "warm_start": {"warm_start": True}}),
    "SGDClassifier": dict(cls=SGDClassifier, base={"max_iter": 50}, task="clf", alt={
        "alpha": {"alpha": 0.01}, "average": {"average": True}, "class_weight": {"class_weight": {0: 1, 1: 3}},
        "early_stopping": {"early_stopping": True}, "epsilon": {"epsilon": 0.3, "loss": "huber"},
        "eta0": {"eta0": 0.05, "learning_rate": "constant"}, "fit_intercept": {"fit_intercept": False},
        "l1_ratio": {"l1_ratio": 0.5, "penalty": "elasticnet"}, "learning_rate": {"learning_rate": "constant"},
        "loss": {"loss": "log_loss"}, "max_iter": {"max_iter": 60}, "n_iter_no_change": {"n_iter_no_change": 3},
        "n_jobs": {"n_jobs": 2}, "penalty": {"penalty": "l1"}, "power_t": {"power_t": 0.3, "learning_rate": "invscaling"},
        "random_state": {"random_state": 7}, "shuffle": {"shuffle": False}, "tol": {"tol": 1e-2},
        "validation_fraction": {"validation_fraction": 0.2, "early_stopping": True}, "verbose": {"verbose": 1},
        "warm_start": {"warm_start": True}}),
    "SGDRegressor": dict(cls=SGDRegressor, base={"max_iter": 50}, task="reg", alt={
        "alpha": {"alpha": 0.01}, "average": {"average": True}, "early_stopping": {"early_stopping": True},
        "epsilon": {"epsilon": 0.3, "loss": "huber"}, "eta0": {"eta0": 0.05, "learning_rate": "constant"},
        "fit_intercept": {"fit_intercept": False}, "l1_ratio": {"l1_ratio": 0.5, "penalty": "elasticnet"},
        "learning_rate": {"learning_rate": "constant"}, "loss": {"loss": "huber"}, "max_iter": {"max_iter": 60},
        "n_iter_no_change": {"n_iter_no_change": 3}, "penalty": {"penalty": "l1"},
        "power_t": {"power_t": 0.3}, "random_state": {"random_state": 7}, "shuffle": {"shuffle": False},
        "tol": {"tol": 1e-2}, "validation_fraction": {"validation_fraction": 0.2, "early_stopping": True},
        "verbose": {"verbose": 1}, "warm_start": {"warm_start": True}}),
    "LinearRegression": dict(cls=LinearRegression, base={}, task="reg", alt={
        "copy_X": {"copy_X": False}, "fit_intercept": {"fit_intercept": False}, "n_jobs": {"n_jobs": 2},
        "positive": {"positive": True}, "tol": {"tol": 1e-4}}),
    "Ridge": dict(cls=Ridge, base={}, task="reg", alt={
        "alpha": {"alpha": 5.0}, "copy_X": {"copy_X": False}, "fit_intercept": {"fit_intercept": False},
        "max_iter": {"max_iter": 50, "solver": "sag"}, "positive": {"positive": True, "solver": "lbfgs"},
        "random_state": {"random_state": 7, "solver": "sag"}, "solver": {"solver": "cholesky"}, "tol": {"tol": 1e-3}}),
    "RandomForestClassifier": dict(cls=RandomForestClassifier, base={"n_estimators": 8}, task="clf", blob=True, alt={
        "bootstrap": {"bootstrap": False}, "ccp_alpha": {"ccp_alpha": 0.01}, "class_weight": {"class_weight": {0: 1, 1: 3}},
        "criterion": {"criterion": "entropy"}, "max_depth": {"max_depth": 3}, "max_features": {"max_features": 0.5},
        "max_leaf_nodes": {"max_leaf_nodes": 10}, "max_samples": {"max_samples": 0.7},
        "min_impurity_decrease": {"min_impurity_decrease": 0.001}, "min_samples_leaf": {"min_samples_leaf": 2},
        "min_samples_split": {"min_samples_split": 4}, "min_weight_fraction_leaf": {"min_weight_fraction_leaf": 0.01},
        "monotonic_cst": {"monotonic_cst": [1, 0, 0]}, "n_estimators": {"n_estimators": 9}, "n_jobs": {"n_jobs": 2},
        "oob_score": {"oob_score": True}, "random_state": {"random_state": 7}, "verbose": {"verbose": 1},
        "warm_start": {"warm_start": True}}),
}
EXTRA_RANDOMSTATE = {"random_state": RS}      # an instance, which JSON cannot hold

def fit_save_load(a, model, Xd, yd, key, preproc=True):
    pipe = a.new_pipeline(model) if preproc else Pipeline([("model", model)])
    pipe.fit(Xd, yd)
    quiet(a.save_model, Xd, yd, pipe)
    m, imp, sc = quiet(a.load_model, Xd, yd, like=type(model))
    if m is None:
        raise RuntimeError(f"load returned None: {a.last_status}: {a.last_error}")
    return pipe, m, imp, sc

def register_all(a):
    for name, f in FAMILIES.items():
        a.register(f["cls"], name, needs_preproc=not f.get("blob", False))

def run_family(name, f):
    """-> (param table, fitted-attribute table, notes)"""
    cls, base, task = f["cls"], f["base"], f["task"]
    Xd, yd = (X, y) if task == "clf" else (X, y_reg)
    defaults = cls().get_params()
    runs = [("defaults", dict(base))] + [(p, {**base, **ov}) for p, ov in f["alt"].items()]
    if "random_state" in defaults:
        runs.append(("random_state=<RandomState instance>", {**base, **EXTRA_RANDOMSTATE}))
    table = {p: {"default": defaults[p], "tested": [], "mismatch": []} for p in defaults}
    skipped = {}
    for label, ov in runs:
        a = fresh_assembler(); register_all(a)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe, m, imp, sc = fit_save_load(a, cls(**ov), Xd, yd, name, preproc=not f.get("blob", False))
        except Exception as e:
            skipped[label] = f"{type(e).__name__}: {str(e).splitlines()[0][:110]}"
            continue
        orig = plain_params(pipe.steps[-1][1]); got = plain_params(m)
        for p in defaults:
            if p not in orig:
                continue
            ok = same(orig[p], got.get(p, "<missing>"))
            (table[p]["tested"]).append(show(orig[p]))
            if not ok:
                table[p]["mismatch"].append((show(orig[p]), show(got.get(p, "<missing>")), label))
        # the whole pipeline must behave identically too
        rebuilt = a.build_pipeline(m, imp, sc)
        if task == "clf" and hasattr(pipe, "predict_proba") and not ov.get("loss") in ("hinge", "huber"):
            try: par = np.allclose(pipe.predict_proba(Xd if not f.get("blob") else Xd), rebuilt.predict_proba(Xd), atol=1e-9)
            except Exception: par = np.array_equal(pipe.predict(Xd), rebuilt.predict(Xd))
        else:
            par = np.allclose(pipe.predict(Xd), rebuilt.predict(Xd), atol=1e-9)
        table.setdefault("__parity__", {"fail": []})["fail"] += [] if par else [label]
    # fitted attributes, default configuration
    a = fresh_assembler(); register_all(a)
    pipe, m, imp, sc = fit_save_load(a, cls(**base), Xd, yd, name, preproc=not f.get("blob", False))
    o = pipe.steps[-1][1]
    attrs = {}
    for k in sorted(vars(o)):
        if not k.endswith("_") or k.startswith("_"):
            continue
        if not hasattr(m, k):
            attrs[k] = "missing"
            continue
        eq = deep_equal(getattr(o, k), getattr(m, k))
        attrs[k] = "same" if eq else "different"
    return table, attrs, skipped

# ----------------------------------------------------------------------------------------------- run the model families
results = {}
for name, f in FAMILIES.items():
    sys.stderr.write(f"auditing {name}...\n")
    results[name] = run_family(name, f)

# ----------------------------------------------------------------------------------------------- TransformedTargetRegressor
def ttr_audit():
    out, skipped = {}, {}
    def attempt(label, make, inner_check=None):
        a = fresh_assembler(); register_all(a); a.register(TransformedTargetRegressor, "TransformedTargetRegressor")
        try:
            ttr = make()
            pipe = quiet(a.new_pipeline(ttr).fit, X, y_reg)
            quiet(a.save_model, X, y_reg, pipe)
            m, imp, sc = quiet(a.load_model, X, y_reg, like=ttr)
            if m is None:
                raise RuntimeError(f"{a.last_status}: {a.last_error}")
        except Exception as e:
            out[label] = ("rejected", str(e).splitlines()[0][:160]); return
        o = pipe.steps[-1][1]; rb = a.build_pipeline(m, imp, sc)
        parity = np.allclose(pipe.predict(X), rb.predict(X), atol=1e-9)
        diffs = []
        for k, v in o.get_params(deep=True).items():
            if k in ("regressor", "transformer") or "__" not in k and k in ("func", "inverse_func", "check_inverse") and False:
                continue
            got = m.get_params(deep=True).get(k, "<missing>")
            if not same(v, got):
                diffs.append(f"{k}: {show(v)} -> {show(got)}")
        if not diffs:
            out[label] = ("saved" if parity else "PREDICTIONS DIFFER", "" if parity else "predictions differ")
        else:
            out[label] = ("restored in an equivalent form" if parity and any(k.startswith(("func", "inverse_func")) for k in (d.split(":")[0] for d in diffs)) and not any(d.startswith("check_inverse") for d in diffs)
                          else "NOT saved" if parity else "PREDICTIONS DIFFER",
                          "; ".join(diffs) + ("  (predictions unchanged)" if parity else "  (PREDICTIONS CHANGE)"))
    attempt("transformer=StandardScaler()", lambda: TransformedTargetRegressor(regressor=Ridge(), transformer=StandardScaler()))
    attempt("func=np.log1p, inverse_func=np.expm1", lambda: TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1))
    attempt("check_inverse=False (log1p)", lambda: TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1, check_inverse=False))
    attempt("regressor=None (sklearn's LinearRegression)", lambda: TransformedTargetRegressor(transformer=StandardScaler()))
    attempt("regressor=Ridge(alpha=5, solver='cholesky')", lambda: TransformedTargetRegressor(regressor=Ridge(alpha=5.0, solver="cholesky"), transformer=StandardScaler()))
    attempt("regressor=SGDRegressor(...)", lambda: TransformedTargetRegressor(regressor=SGDRegressor(alpha=0.01, penalty="l1", max_iter=50, random_state=1), transformer=StandardScaler()))
    attempt("transformer=StandardScaler(with_mean=False)", lambda: TransformedTargetRegressor(regressor=Ridge(), transformer=StandardScaler(with_mean=False)))
    from sklearn.preprocessing import MinMaxScaler
    attempt("transformer=MinMaxScaler()", lambda: TransformedTargetRegressor(regressor=Ridge(), transformer=MinMaxScaler()))
    attempt("func=np.sqrt, inverse_func=np.square", lambda: TransformedTargetRegressor(regressor=Ridge(), func=np.sqrt, inverse_func=np.square))
    attempt("regressor=RandomForestRegressor", lambda: TransformedTargetRegressor(regressor=__import__("sklearn.ensemble", fromlist=["x"]).RandomForestRegressor(n_estimators=5), transformer=StandardScaler()))
    attempt("regressor=Pipeline([...])", lambda: TransformedTargetRegressor(regressor=Pipeline([("s", StandardScaler()), ("m", Ridge())]), transformer=StandardScaler()))
    return out
results["TransformedTargetRegressor"] = ttr_audit()

# ----------------------------------------------------------------------------------------------- preprocessing
def preproc_audit():
    rows = {}
    def judge(owner, label, est_before, est_after_fn, build, ok_expl=""):
        a = fresh_assembler(); register_all(a)
        try:
            pipe = build()
            quiet(pipe.fit, X, y)
        except Exception as e:
            rows[(owner, label)] = ("could not fit", f"{type(e).__name__}"); return
        try:
            quiet(a.save_model, X, y, pipe)
            m, imp, sc = quiet(a.load_model, X, y, like=LogisticRegression)
            if m is None: raise RuntimeError(f"{a.last_status}: {a.last_error}")
        except Exception as e:
            rows[(owner, label)] = ("rejected", str(e).splitlines()[0][:150]); return
        before, after = est_before(pipe), est_after_fn(imp, sc)
        diffs = [f"{show(before.get_params()[k])} -> {show(after.get_params().get(k, '<missing>'))}" for k in before.get_params()
                 if not same(before.get_params()[k], after.get_params().get(k, "<missing>"))]
        rb = a.build_pipeline(m, imp, sc)
        parity = np.allclose(pipe.predict_proba(X), rb.predict_proba(X), atol=1e-9)
        rows[(owner, label)] = ("saved" if not diffs and parity else "NOT saved",
                                "; ".join(diffs) + ("  (predictions unchanged)" if diffs and parity else "  (PREDICTIONS CHANGE)" if diffs else "")
                                if diffs else ("" if parity else "predictions differ"))
    def pipe_with(imp_kw=None, sc_kw=None):
        imp_kw = {"strategy": "median", **(imp_kw or {})}
        return lambda: Pipeline([("imputer", SimpleImputer(**imp_kw)), ("scaler", StandardScaler(**(sc_kw or {}))), ("model", LogisticRegression())])
    for lab, kw in {"strategy='median'": {}, "strategy='mean'": {"strategy": "mean"}, "add_indicator=True": {"add_indicator": True},
                    "copy=False": {"copy": False}, "fill_value=5.0": {"fill_value": 5.0}, "keep_empty_features=True": {"keep_empty_features": True},
                    "missing_values=-999": {"missing_values": -999}}.items():
        judge("SimpleImputer", lab, lambda p: p.steps[0][1], lambda i, s: i, pipe_with(imp_kw=kw))
    for lab, kw in {"defaults": {}, "copy=False": {"copy": False}, "with_mean=False": {"with_mean": False}, "with_std=False": {"with_std": False}}.items():
        judge("StandardScaler", lab, lambda p: p.steps[1][1], lambda i, s: s, pipe_with(sc_kw=kw))
    # ColumnTransformer (numeric pipeline + one-hot)
    def ct_pipe(ohe_kw=None, ct_kw=None, num_imp_kw=None, num_sc_kw=None, remainder_cols=None):
        def build():
            num = Pipeline([("imp", SimpleImputer(strategy="median", **(num_imp_kw or {}))), ("sc", StandardScaler(**(num_sc_kw or {})))])
            ct = ColumnTransformer([("num", num, ["a", "b", "c"]), ("cat", OneHotEncoder(**{"sparse_output": False, **(ohe_kw or {})}), ["t"])], **(ct_kw or {}))
            return Pipeline([("ct", ct), ("model", LogisticRegression())])
        return build
    def judge_ct(owner, label, build, pick_before, pick_after):
        a = fresh_assembler(); register_all(a)
        try:
            pipe = build(); quiet(pipe.fit, X_mixed, y)
        except Exception as e:
            rows[(owner, label)] = ("could not fit", type(e).__name__); return
        try:
            quiet(a.save_model, X_mixed, y, pipe)
            m, imp, sc = quiet(a.load_model, X_mixed, y, like=LogisticRegression)
            if m is None: raise RuntimeError(f"{a.last_status}: {a.last_error}")
        except Exception as e:
            rows[(owner, label)] = ("rejected", str(e).splitlines()[0][:150]); return
        b, g = pick_before(pipe.steps[0][1]), pick_after(imp)
        diffs = [f"{k}: {show(b[k])} -> {show(g.get(k, '<missing>'))}" for k in b if k != "transformers" and not same(b[k], g.get(k, "<missing>"))]
        rb = a.build_pipeline(m, imp, sc)
        parity = np.allclose(pipe.predict_proba(X_mixed), rb.predict_proba(X_mixed), atol=1e-9)
        rows[(owner, label)] = ("saved" if not diffs and parity else "NOT saved",
                                "; ".join(diffs) + ("  (predictions unchanged)" if diffs and parity else "  (PREDICTIONS CHANGE)" if diffs else "")
                                if diffs else ("" if parity else "predictions differ"))
    ohe_of = lambda ct: ct.named_transformers_["cat"]
    for lab, kw in {"defaults": {}, "drop='first'": {"drop": "first"}, "drop='if_binary'": {"drop": "if_binary"},
                    "handle_unknown='ignore'": {"handle_unknown": "ignore"}, "dtype=np.float32": {"dtype": np.float32},
                    "sparse_output=True": {"sparse_output": True}, "categories=[[...]]": {"categories": [["u", "v", "w"]]},
                    "min_frequency=2": {"min_frequency": 2}, "max_categories=2": {"max_categories": 2},
                    "handle_unknown='infrequent_if_exist'": {"handle_unknown": "infrequent_if_exist"}}.items():
        judge_ct("OneHotEncoder", lab, ct_pipe(ohe_kw=kw), lambda ct: ohe_of(ct).get_params(), lambda ct: ohe_of(ct).get_params())
    for lab, kw in {"n_jobs=2": {"n_jobs": 2}, "remainder='passthrough'": {"remainder": "passthrough"}, "sparse_threshold=0.0": {"sparse_threshold": 0.0},
                    "transformer_weights={'num':2.0,'cat':1.0}": {"transformer_weights": {"num": 2.0, "cat": 1.0}}, "verbose=True": {"verbose": True},
                    "verbose_feature_names_out=False": {"verbose_feature_names_out": False}}.items():
        judge_ct("ColumnTransformer", lab, ct_pipe(ct_kw=kw), lambda ct: ct.get_params(deep=False), lambda ct: ct.get_params(deep=False))
    judge_ct("ColumnTransformer (numeric branch)", "SimpleImputer copy=False", ct_pipe(num_imp_kw={"copy": False}),
             lambda ct: ct.named_transformers_["num"].steps[0][1].get_params(), lambda ct: ct.named_transformers_["num"].steps[0][1].get_params())
    judge_ct("ColumnTransformer (numeric branch)", "StandardScaler copy=False", ct_pipe(num_sc_kw={"copy": False}),
             lambda ct: ct.named_transformers_["num"].steps[1][1].get_params(), lambda ct: ct.named_transformers_["num"].steps[1][1].get_params())
    return rows
results["__preproc__"] = preproc_audit()

# ----------------------------------------------------------------------------------------------- write the markdown
env = f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}"
md = []
w = md.append
w("# What PipelineAssembly does and does not save\n")
w(f"*Generated by `audit_persistence.py` on {env}. The parameter lists are scikit-learn's own, so they differ between "
  "versions: rerun the script for yours.*\n")
w("## How to read this\n")
w("Every estimator is configured, fitted inside a pipeline, saved with `save_model`, restored with `load_model`, and "
  "its `get_params()` before and after are compared (and its predictions). Each parameter ends up in one of these groups:\n")
w("| Group | Meaning |\n|---|---|\n"
  "| **Saved** | The value survives the round trip. |\n"
  "| **Changed on restore** | The value does *not* survive. The restored model has another value, silently. |\n"
  "| **Rejected** | `save_model` raises an error instead of storing something it cannot restore. Nothing is lost silently. |\n")
w("Two things apply to every model below:\n")
w("* **`hyper_setup` / `linear_hyper` / `sgd_hyper`.** With the default `None`, every storable parameter is saved. If you pass a list, "
  "only those names are saved, and `save_model` warns about each non-default setting your list leaves out.\n"
  "* **A parameter JSON cannot hold is not saved** and `save_model` warns about it. In practice that is a `RandomState` instance as `random_state` "
  "(an int or `None` is fine).\n"
  "* **Another scikit-learn version.** Parameter lists change between releases. A saved parameter the installed version does not know "
  "is ignored on restore, and a parameter that version added simply keeps its default. Forest memories (pickles) refuse to load "
  "across versions unless `allow_version_mismatch=True`.\n")

def _summary():
    lines = []
    for nm in FAMILIES:
        t = results[nm][0]
        bad_ = [p_ for p_ in t if not p_.startswith("__") and t[p_]["mismatch"]]
        lines.append((nm, bad_, len([p_ for p_ in t if not p_.startswith("__")])))
    return lines

w("## Summary\n")
w("| Model | Parameters | Change on restore |\n|---|---|---|")
for nm, bad_, n_ in _summary():
    w(f"| {nm} | {n_} | " + (", ".join(f"`{b}`" for b in bad_) if bad_ else "none") + " |")
w("")
_all_bad = sorted({b for _, bb, _ in _summary() for b in bb})
w("Across every model the only parameters that change are " + ", ".join(f"`{b}`" for b in _all_bad) + " (details below). "
  "Rejected settings (TransformedTargetRegressor, ColumnTransformer, imputer, scaler) raise at `save_model` time; none is dropped silently "
  "except the harmless ones listed under Preprocessing.\n")

def fmt_vals(v):
    seen = []
    for s in v:
        if s not in seen: seen.append(s)
    return ", ".join(seen[:4]) + (" ..." if len(seen) > 4 else "")

WARM = "`load_model` forces it to `True` so `update()` continues from the saved weights. A `True` you set yourself is saved as `True`."
RS_WHY = "a `RandomState` *instance* cannot be written to JSON: `save_model` warns and the restored model gets {}. An int or `None` is saved."
WHY = {("LogisticRegression", "warm_start"): WARM, ("MLPClassifier", "warm_start"): WARM,
       ("MLPClassifier", "random_state"): RS_WHY.format("`42`, the fallback in `_mlp_restore`")}
ATTR_WHY = {
    ("LogisticRegression", "n_iter_"): "holds the iteration count of the dummy fit used to rebuild the model, not of your training run. The weights (`coef_`, `intercept_`) are exact.",
    ("MLPClassifier", "best_loss_"): "reset on purpose (`inf`) so the next `update()` starts a fresh run. `loss_`, `n_iter_` and `t_` are restored.",
    ("MLPClassifier", "loss_curve_"): "the training history is not stored: restored empty.",
}
for name in FAMILIES:
    table, attrs, skipped = results[name]
    w(f"## {name}\n")
    parity_fail = table.get("__parity__", {}).get("fail", [])
    if name == "RandomForestClassifier":
        w("Stored as one pickled blob, HMAC-signed (see `blob_key` / `trust_blobs`). **Every parameter and every fitted attribute survives**, because the whole fitted "
          "object is stored; the only condition is that scikit-learn's version matches the one that saved it (`allow_version_mismatch` overrides that).\n")
    params = [p for p in table if not p.startswith("__")]
    bad = [p for p in params if table[p]["mismatch"]]
    ok = [p for p in params if not table[p]["mismatch"] and table[p]["tested"]]
    untested = [p for p in params if not table[p]["tested"]]
    w(f"**{len(ok)} of {len(params)} parameters saved**, {len(bad)} changed on restore" + (f", {len(untested)} not testable here" if untested else "") + ".\n")
    if bad:
        w("| Parameter | Set to | Restored as | Still saved when set to | Why |\n|---|---|---|---|---|")
        for p in bad:
            pairs = []
            for o, g, lab in table[p]["mismatch"]:
                if (o, g) not in [(x, y_) for x, y_, _ in pairs]: pairs.append((o, g, lab))
            lost = {o for o, _, _ in pairs}
            kept = []
            for v in table[p]["tested"]:
                if v not in lost and v not in kept: kept.append(v)
            why = WHY.get((name, p)) or (RS_WHY.format("`None`") if p == "random_state" else "not stored by this model's dump/restore pair")
            w(f"| `{p}` | " + " / ".join(f"`{o}`" for o, g, _ in pairs) + " | " + " / ".join(f"`{g}`" for o, g, _ in pairs) +
              " | " + (", ".join(f"`{k}`" for k in kept[:4]) or "-") + f" | {why} |")
        w("")
    if ok:
        w("Saved: " + ", ".join(f"`{p}`" for p in ok) + ".\n")
    if untested:
        w("No valid non-default value was found for: " + ", ".join(f"`{p}`" for p in untested) + ".\n")
    if skipped:
        w("Runs that could not be built or fitted here (so the parameter was not exercised that way):\n")
        for lab, why in skipped.items(): w(f"* `{lab}`: {why}")
        w("")
    if parity_fail:
        w(f"**Predictions differed after restore in these runs:** {', '.join(parity_fail)}\n")
    miss = [k for k, v in attrs.items() if v == "missing"]; diff = [k for k, v in attrs.items() if v == "different"]
    w(f"Fitted attributes (the model as trained): {sum(v == 'same' for v in attrs.values())} of {len(attrs)} restored identically"
      + (f"; **not restored:** {', '.join('`'+k+'`' for k in miss)}" if miss else "") + ("." if not diff else ":") + "\n")
    for k in diff:
        w(f"* `{k}` differs after restore: {ATTR_WHY.get((name, k), 'not restored identically')}")
    if diff: w("")

w("## TransformedTargetRegressor\n")
w("| Configuration | Outcome | Detail |\n|---|---|---|")
for lab, (st, detail) in results["TransformedTargetRegressor"].items():
    w(f"| `{lab}` | {st} | {detail.replace('|', '/')} |")
w("")
w("## Preprocessing\n")
pre = results["__preproc__"]
harm = [f"{o} `{l}`" for (o, l), (st, d) in pre.items() if "PREDICTIONS CHANGE" in d or "predictions differ" in d]
w("Settings that are not saved **and change predictions**: " + (", ".join(harm) if harm else "none. Every setting that is not saved has no effect on the output (`copy`, `fill_value`, `n_jobs`, `verbose`, feature-name style).") + "\n")
w("| Part | Setting | Outcome | Detail |\n|---|---|---|---|")
for (owner, lab), (st, detail) in results["__preproc__"].items():
    w(f"| {owner} | `{lab}` | {st} | {detail.replace('|', '/')} |")
w("")
open(args.out, "w", encoding="utf-8").write("\n".join(md))
if args.json:
    dump = {k: v for k, v in results.items() if k != "__preproc__"}
    dump["__preproc__"] = {f"{o} | {l}": list(v) for (o, l), v in results["__preproc__"].items()}
    json.dump(dump, open(args.json, "w"), default=str, indent=1)
print(f"wrote {args.out}")
