"""ML modeling pipeline with MLflow tracking (TZ #2, tasks 4.1, 4.3, 4.4, 4.5).

The pipeline is split into resumable stages, each short enough for a laptop / CI step.
Every decision (family, hyper-parameters, calibration, thresholds) is taken on
Val 2022-2023 only. Test 2024-2025 is read exactly once, by the `test` stage, which
refuses to run twice (lock file artifacts/.test_opened) unless --force is given.

  python scripts/train_mlflow.py compare --family lgbm|catboost|xgboost   (task 4.3)
  python scripts/train_mlflow.py tune --budget 200                        (Optuna, resumable)
  python scripts/train_mlflow.py fit                                      (full-train final model, resumable)
  python scripts/train_mlflow.py calibrate                                (task 4.4: calibration + thresholds)
  python scripts/train_mlflow.py spatial                                  (task 4.3: spatial block validation)
  python scripts/train_mlflow.py test                                     (task 4.5: opens Test ONCE)
  python scripts/train_mlflow.py explain                                  (SHAP + figures)
  python scripts/train_mlflow.py register                                 (final MLflow run + Model Registry)

Tracking: MLflow experiment `wildfire-risk-kz`, URI file:./mlruns (override with MLFLOW_TRACKING_URI).
"""
import os

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow>=3.7 puts ./mlruns in maintenance mode
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import argparse
import json
import pathlib
import sys
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from wildfire import model_utils as mu
from wildfire.config import load_config

EXPERIMENT = "wildfire-risk-kz"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
ART = ROOT / "artifacts"            # local cache of intermediate arrays/models (git-ignored)
FIG = ROOT / "reports" / "figures"
DATASET = ROOT / "data" / "dataset.parquet"
FEATURES, TARGET = mu.FEATURES, mu.TARGET
SEED = 42
BASE_LGBM = dict(learning_rate=0.05, num_leaves=63, min_child_samples=100)   # lightgbm_v2_no_coords config
BASELINE_VAL = {"pr_auc": 0.3918, "roc_auc": 0.8798, "brier": 0.0409}

ART.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
mu.assert_no_leakage(FEATURES)


# ----------------------------------------------------------------------------- helpers
def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "f1_opt": float(f1[i]), "thr_f1_opt": float(th[i])}


def rnd(d, n=4):
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


def load_split(split, cfg, extra=(), frac=None, seed=SEED):
    df = mu.load_dataset(columns=FEATURES + ["cell_id", TARGET] + list(extra), years=cfg["years"][split])
    if frac is not None:
        df = df.sample(frac=frac, random_state=seed)
    return df.reset_index(drop=True)


def xy(df):
    return df[FEATURES].to_numpy(np.float32), df[TARGET].to_numpy(np.int8)


_SHA = None


def sha():
    global _SHA
    _SHA = _SHA or mu.file_sha256(DATASET)
    return _SHA


def mlflow_run(name, stage, tags=None):
    import mlflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    run = mlflow.start_run(run_name=name)
    mlflow.set_tags({"dataset_sha256": sha(), "stage": stage, "feature_set": "weather+static (no lat/lon)",
                     "n_features": len(FEATURES), **(tags or {})})
    return mlflow, run


def pr_png(y, p, title, path):
    pr, rc, _ = precision_recall_curve(y, p)
    plt.figure(figsize=(5, 4))
    plt.plot(rc, pr, lw=2)
    plt.axhline(np.mean(y), ls="--", c="gray", label=f"prevalence {np.mean(y):.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def log_eval(name, stage, family, params, y_va, p_va, fit_s, log_model=None, extra_metrics=None, tags=None):
    """One MLflow run: tags + params + Val metrics + PR plot (+ model)."""
    m = metrics(y_va, p_va)
    mlflow, run = mlflow_run(name, stage, {"family": family, **(tags or {})})
    mlflow.log_params({k: str(v) for k, v in params.items()})
    mlflow.log_metrics({"val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"], "val_brier": m["brier"],
                        "val_f1_opt": m["f1_opt"], "fit_seconds": fit_s, **(extra_metrics or {})})
    png = ART / f"pr_{name}.png"
    pr_png(y_va, p_va, f"{name} (Val 2022-2023) PR-AUC={m['pr_auc']:.4f}", png)
    mlflow.log_artifact(str(png), "plots")
    if log_model is not None:
        log_model(mlflow)
    mlflow.end_run()
    return m


# ----------------------------------------------------------------------------- 4.3 compare
def fit_lgbm(Xtr, ytr, Xva, yva, params, rounds=300, es=30):
    p = {"objective": "binary", "metric": "average_precision", "num_threads": 1, "verbose": -1,
         "max_bin": 127, "seed": SEED, **params}
    dtr = lgb.Dataset(Xtr, ytr, feature_name=FEATURES, params={"max_bin": 127, "verbose": -1})
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(p, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])


def stage_compare(a, cfg):
    tr = load_split("train", cfg, frac=a.frac)
    va = load_split("val", cfg)
    Xtr, ytr = xy(tr); Xva, yva = xy(va)
    print(f"compare[{a.family}] train(sub {a.frac:.0%})={len(tr):,} val={len(va):,}")
    t0 = time.time()
    if a.family == "lgbm":
        params = dict(learning_rate=0.1, num_leaves=63, min_child_samples=100)
        b = fit_lgbm(Xtr, ytr, Xva, yva, params)
        p = b.predict(Xva, num_iteration=b.best_iteration)
        extra = {"best_iteration": b.best_iteration}
        log_model = lambda ml: ml.lightgbm.log_model(b, name="model")
    elif a.family == "catboost":
        from catboost import CatBoostClassifier
        params = dict(iterations=300, learning_rate=0.1, depth=8, eval_metric="PRAUC",
                      early_stopping_rounds=30)
        m = CatBoostClassifier(**params, thread_count=1, random_seed=SEED, verbose=0, use_best_model=True)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
        p = m.predict_proba(Xva)[:, 1]
        extra = {"best_iteration": m.get_best_iteration()}
        log_model = lambda ml: ml.catboost.log_model(m, name="model")
    elif a.family == "xgboost":
        import xgboost as xgb
        params = dict(n_estimators=300, learning_rate=0.1, max_depth=0, max_leaves=63, grow_policy="lossguide",
                      min_child_weight=5, eval_metric="aucpr", early_stopping_rounds=30)
        m = xgb.XGBClassifier(**params, tree_method="hist", max_bin=127, n_jobs=1, random_state=SEED)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        p = m.predict_proba(Xva)[:, 1]
        extra = {"best_iteration": int(m.best_iteration)}
        log_model = lambda ml: ml.xgboost.log_model(m, name="model")
    else:
        raise SystemExit("family must be lgbm|catboost|xgboost")
    fit_s = time.time() - t0
    res = log_eval(f"compare_{a.family}", "compare", a.family, {**params, "train_frac": a.frac}, yva, p, fit_s,
                   log_model, {k: float(v) for k, v in extra.items()})
    f = ART / "compare.json"
    allr = json.loads(f.read_text()) if f.exists() else {}
    allr[a.family] = {**rnd(res), **extra, "fit_seconds": round(fit_s, 1), "train_rows": len(tr)}
    f.write_text(json.dumps(allr, indent=2))
    np.save(ART / f"val_pred_{a.family}.npy", p.astype(np.float32))
    print(json.dumps(allr[a.family]))
    if len(allr) == 3:
        lead = max(allr, key=lambda k: allr[k]["pr_auc"])
        print("LEADER by val_pr_auc:", lead)


# ----------------------------------------------------------------------------- 4.3 tune (Optuna)
def stage_tune(a, cfg):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr = load_split("train", cfg, frac=a.frac)
    va = load_split("val", cfg)
    Xtr, ytr = xy(tr); Xva, yva = xy(va)
    study = optuna.create_study(study_name="lgbm_val_pr_auc_v2" if a.v2 else "lgbm_val_pr_auc", direction="maximize",
                                storage=f"sqlite:///{ART / 'optuna.db'}", load_if_exists=True)
    # re-seed on every resume, otherwise a restarted sampler re-proposes the same random start-up points
    study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))
    if len(study.trials) == 0:   # trial 0 = the baseline hyper-parameters (reference point)
        first = {"num_leaves": 63, "min_child_samples": 100, "subsample": 1.0,
                 "colsample_bytree": 1.0, "reg_alpha": 0.001, "reg_lambda": 0.001, "scale_pos_weight": 1}
        if a.v2:
            first.update({"learning_rate": 0.1, "max_depth": -1})
        study.enqueue_trial(first)

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.05, 0.2, log=True) if a.v2 else 0.1,
            max_depth=trial.suggest_categorical("max_depth", [-1, 6, 8, 10, 12]) if a.v2 else -1,
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 2000, log=True),
            bagging_fraction=trial.suggest_float("subsample", 0.5, 1.0), bagging_freq=1,
            feature_fraction=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            lambda_l1=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            lambda_l2=trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            scale_pos_weight=trial.suggest_categorical("scale_pos_weight", [1, 2, 4]),
        )
        t0 = time.time()
        b = fit_lgbm(Xtr, ytr, Xva, yva, params, rounds=400 if a.v2 else 250, es=25)
        p = b.predict(Xva, num_iteration=b.best_iteration)
        tag = "tune_v2" if a.v2 else "tune"
        m = log_eval(f"{tag}_trial_{trial.number:03d}", tag, "lgbm", {**params, "train_frac": a.frac}, yva, p,
                     time.time() - t0, lambda ml: ml.lightgbm.log_model(b, name="model"),
                     {"best_iteration": float(b.best_iteration)}, {"optuna_trial": str(trial.number)})
        trial.set_user_attr("roc_auc", m["roc_auc"]); trial.set_user_attr("brier", m["brier"])
        trial.set_user_attr("best_iteration", int(b.best_iteration))
        print(f"trial {trial.number:3d} PR-AUC={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
              f"leaves={params['num_leaves']} mcs={params['min_child_samples']} iters={b.best_iteration} "
              f"{time.time() - t0:.0f}s", flush=True)
        return m["pr_auc"]

    t_end = time.time() + a.budget
    last = 0
    while time.time() + last < t_end - 10 and len(study.trials) < a.max_trials:
        t0 = time.time()
        study.optimize(objective, n_trials=1)
        last = time.time() - t0
    best = study.best_trial
    print(f"trials={len(study.trials)} best #{best.number} PR-AUC={best.value:.4f} params={best.params}")
    (ART / ("best_params_v2.json" if a.v2 else "best_params.json")).write_text(json.dumps({"value": best.value, "trial": best.number,
                                                      "params": best.params}, indent=2))


# ----------------------------------------------------------------------------- 4.3 tune the nominal leader (CatBoost)
def stage_tune_catboost(a, cfg):
    import optuna
    from catboost import CatBoostClassifier
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr = load_split("train", cfg, frac=a.frac)
    va = load_split("val", cfg)
    Xtr, ytr = xy(tr)
    Xva, yva = xy(va)
    study = optuna.create_study(study_name="catboost_val_pr_auc_v2" if a.v2 else "catboost_val_pr_auc", direction="maximize",
                                storage=f"sqlite:///{ART / 'optuna.db'}", load_if_exists=True)
    study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))
    if len(study.trials) == 0:
        first = {"depth": 8, "l2_leaf_reg": 3.0, "random_strength": 1.0, "bagging_temperature": 1.0,
                 "min_data_in_leaf": 1}
        if a.v2:
            first["learning_rate"] = 0.12
        study.enqueue_trial(first)

    def objective(trial):
        params = {"iterations": 300 if a.v2 else 200,
                  "learning_rate": trial.suggest_float("learning_rate", 0.06, 0.2, log=True) if a.v2 else 0.12,
                  "eval_metric": "PRAUC", "early_stopping_rounds": 25,
                  "depth": trial.suggest_int("depth", 5, 10),
                  "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                  "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
                  "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 3.0),
                  "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 200, log=True),
                  "grow_policy": "Depthwise"}
        t0 = time.time()
        m = CatBoostClassifier(**params, thread_count=1, random_seed=SEED, verbose=0, use_best_model=True)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
        p = m.predict_proba(Xva)[:, 1]
        tag = "tune_catboost_v2" if a.v2 else "tune_catboost"
        r = log_eval(f"{tag}_trial_{trial.number:03d}", tag, "catboost", {**params, "train_frac": a.frac},
                     yva, p, time.time() - t0, lambda ml: ml.catboost.log_model(m, name="model"),
                     {"best_iteration": float(m.get_best_iteration())}, {"optuna_trial": str(trial.number)})
        print(f"cb trial {trial.number:3d} PR-AUC={r['pr_auc']:.4f} ROC={r['roc_auc']:.4f} depth={params['depth']} "
              f"iters={m.get_best_iteration()} {time.time() - t0:.0f}s", flush=True)
        return r["pr_auc"]

    t_end = time.time() + a.budget
    last = 0
    while time.time() + last < t_end - 15 and len(study.trials) < a.max_trials:
        t0 = time.time()
        study.optimize(objective, n_trials=1)
        last = time.time() - t0
    b = study.best_trial
    print(f"catboost trials={len(study.trials)} best #{b.number} PR-AUC={b.value:.4f} params={b.params}")
    (ART / ("best_params_catboost_v2.json" if a.v2 else "best_params_catboost.json")).write_text(json.dumps({"value": b.value, "trial": b.number, "params": b.params}, indent=2))


def tuned_params():
    f = ART / "best_params.json"
    q = json.loads(f.read_text())["params"] if f.exists() else {}
    return dict(
        num_leaves=q.get("num_leaves", 63), min_child_samples=q.get("min_child_samples", 100),
        bagging_fraction=q.get("subsample", 1.0), bagging_freq=1 if q.get("subsample", 1.0) < 1 else 0,
        feature_fraction=q.get("colsample_bytree", 1.0), lambda_l1=q.get("reg_alpha", 0.0),
        lambda_l2=q.get("reg_lambda", 0.0), scale_pos_weight=q.get("scale_pos_weight", 1))


# ----------------------------------------------------------------------------- final fit (full train)
def stage_fit(a, cfg):
    t_start = time.time()
    tr = load_split("train", cfg); va = load_split("val", cfg)
    Xtr, ytr = xy(tr); Xva, yva = xy(va)
    del tr
    params = {"objective": "binary", "metric": "None", "num_threads": 1, "verbose": -1, "max_bin": 127,
              "seed": SEED, "learning_rate": a.lr, **tuned_params()}
    state_f, part_f = ART / "fit_state.json", ART / "final_partial.txt"
    state = json.loads(state_f.read_text()) if state_f.exists() and not a.restart else {"curve": [], "done": False}
    if state["done"]:
        print("already finished; use --restart to retrain"); return
    prev = len(state["curve"])
    counter = {"i": prev, "last": 0.0}

    def feval(preds, data):  # PR-AUC on Val, recomputed every 20 iterations (cached otherwise)
        counter["i"] += 1
        if counter["i"] % 20 == 1 or counter["last"] == 0.0:
            counter["last"] = float(average_precision_score(yva, preds))
        return "pr_auc", counter["last"], True

    def guard(env):
        v = env.evaluation_result_list[0][2]
        state["curve"].append(v)
        c = np.array(state["curve"])
        best_i = int(np.argmax(c))
        stop_reason = None
        if len(c) - 1 - best_i >= a.patience:
            stop_reason = "converged"
        elif len(c) >= a.max_rounds:
            stop_reason = "max_rounds"
        elif time.time() - t_start > a.budget:
            stop_reason = "time"
        if stop_reason:
            state["stop_reason"] = stop_reason
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

    dtr = lgb.Dataset(Xtr, ytr, feature_name=FEATURES, params={"max_bin": 127, "verbose": -1})
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    init = str(part_f) if prev and part_f.exists() else None
    print(f"fit: resume from {prev} iterations" if init else "fit: start", "params:", params)
    b = lgb.train(params, dtr, a.max_rounds - prev, valid_sets=[dva], feval=feval,
                  init_model=init, callbacks=[guard], keep_training_booster=True)
    b.save_model(str(part_f), num_iteration=b.current_iteration())
    c = np.array(state["curve"]); best_iter = int(np.argmax(c)) + 1
    state.update(best_iter=best_iter, best_val_pr_auc=float(c.max()), n_iter=len(c), params=params)
    if state.get("stop_reason") in ("converged", "max_rounds"):
        state["done"] = True
        b.save_model(str(ART / "final_lgbm.txt"), num_iteration=best_iter)
    state_f.write_text(json.dumps(state))
    print(f"iters={len(c)} best_iter={best_iter} best_val_pr_auc={c.max():.4f} stop={state.get('stop_reason')}"
          f" done={state['done']}  ({time.time() - t_start:.0f}s)")


def load_booster():
    return lgb.Booster(model_file=str(ART / "final_lgbm.txt"))


# ----------------------------------------------------------------------------- 4.4 calibration + thresholds
def _logit(p):
    return mu._logit(p).reshape(-1, 1)


def make_calibrator(method, p, y):
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)   # Platt scaling


def apply_cal(method, cal, p):
    if method == "isotonic":
        return cal.predict(p)
    return cal.predict_proba(_logit(p))[:, 1]


def derive_thresholds(y, p, recall_low=0.90, precision_high=0.50):
    """Operational rules on calibrated Val probabilities.
      low_max      : largest cut such that {p > cut} still catches >= `recall_low` of all fires
      moderate_max : F1-optimal cut (balanced precision / recall)
      high_max     : smallest cut above moderate_max with precision of {p > cut} >= `precision_high`
    """
    pr, rc, th = precision_recall_curve(y, p)
    pr, rc = pr[:-1], rc[:-1]
    low = float(th[np.where(rc >= recall_low)[0].max()])
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    mod = float(th[int(np.argmax(f1))])
    ok = np.where((pr >= precision_high) & (th > mod))[0]
    high = float(th[ok.min()]) if len(ok) else float(np.quantile(p[p > mod], 0.75))
    mod = max(mod, low * 1.5)
    high = max(high, mod * 1.5)
    return {"low_max": round(low, 4), "moderate_max": round(mod, 4), "high_max": round(high, 4)}


def level_stats(y, p, t):
    lv = mu.risk_level(p, t)
    out = {}
    for name in mu.RISK_LEVELS:
        m = lv == name
        out[name] = {"share_of_cell_days": round(float(m.mean()), 4), "fire_rate": round(float(y[m].mean()), 4) if m.any() else None,
                     "share_of_fires": round(float(y[m].sum() / max(y.sum(), 1)), 4)}
    return out


def stage_calibrate(a, cfg):
    va = load_split("val", cfg, extra=["lat", "lon"])
    Xva, yva = xy(va)
    year = va["date"].dt.year.to_numpy()
    b = load_booster()
    p_raw = b.predict(Xva)
    np.save(ART / "val_raw.npy", p_raw.astype(np.float32))
    res = {"none": metrics(yva, p_raw)}
    oof = {}
    # out-of-fold evaluation: calibrator fitted on one val year, scored on the other year
    for method in ("isotonic", "sigmoid"):
        o = np.zeros_like(p_raw)
        for yr in np.unique(year):
            fit_m, ev_m = year != yr, year == yr
            o[ev_m] = apply_cal(method, make_calibrator(method, p_raw[fit_m], yva[fit_m]), p_raw[ev_m])
        oof[method] = o
        res[method] = metrics(yva, o)
    print("cross-fitted (year-wise) Val metrics:")
    for k, v in res.items():
        print(f"  {k:9s} {rnd(v)}")
    method = min(("isotonic", "sigmoid"), key=lambda k: res[k]["brier"])
    cal = make_calibrator(method, p_raw, yva)
    p_cal = apply_cal(method, cal, p_raw)
    m_cal_in = metrics(yva, p_cal)
    thr = derive_thresholds(yva, p_cal)
    ls = level_stats(yva, p_cal, thr)
    print(f"chosen method={method}  in-sample Val {rnd(m_cal_in)}\nthresholds={thr}\nlevel stats={json.dumps(ls)}")
    joblib.dump({"method": method, "calibrator": cal}, ART / "calibrator.joblib")
    np.save(ART / "val_cal.npy", p_cal.astype(np.float32))
    np.save(ART / "val_oof_cal.npy", oof[method].astype(np.float32))
    st = json.loads((ART / "fit_state.json").read_text())
    out = {
        "model_name": mu.MODEL_NAME, "thresholds": thr,
        "metrics_val": rnd({k: m_cal_in[k] for k in ("pr_auc", "roc_auc", "brier")}),
        "metrics_test": {"pr_auc": None, "roc_auc": None, "brier": None},
        "metrics_val_raw": rnd({k: res["none"][k] for k in ("pr_auc", "roc_auc", "brier")}),
        "metrics_val_crossfit": rnd({k: res[method][k] for k in ("pr_auc", "roc_auc", "brier")}),
        "calibration": {"method": method, "fit_on": "Val 2022-2023", "best_iteration": st["best_iter"],
                        "crossfit_brier": {k: round(v["brier"], 5) for k, v in res.items()},
                        "rules": {"low_max": "largest cut with recall(p>cut) >= 0.90",
                                  "moderate_max": "F1-optimal cut", "high_max": "smallest cut > moderate_max with precision(p>cut) >= 0.50"}},
        "level_stats_val": ls,
        "levels": {"Low": "p <= low_max", "Moderate": "low_max < p <= moderate_max",
                   "High": "moderate_max < p <= high_max", "Extreme": "p > high_max"},
    }
    (ROOT / "models" / "risk_thresholds.json").write_text(json.dumps(out, indent=2))
    (ART / "calibration_val.json").write_text(json.dumps({k: rnd(v) for k, v in res.items()}, indent=2))


# ----------------------------------------------------------------------------- 4.3 spatial block validation
def stage_spatial(a, cfg):
    from sklearn.cluster import KMeans
    tr = load_split("train", cfg, extra=["lat", "lon"], frac=a.frac)
    va = load_split("val", cfg, extra=["lat", "lon"])
    cells = va[["cell_id", "lat", "lon"]].drop_duplicates("cell_id").reset_index(drop=True)
    km = KMeans(a.blocks, n_init=10, random_state=SEED).fit(cells[["lat", "lon"]])
    cells["block"] = km.labels_
    names = {}
    for k, (la, lo) in enumerate(km.cluster_centers_):
        names[k] = f"B{k}(lat{la:.1f},lon{lo:.1f})"
    cells["block"] = cells["block"].map(lambda k: names[k])
    cmap = dict(zip(cells.cell_id, cells.block))
    tr["block"], va["block"] = tr.cell_id.map(cmap), va.cell_id.map(cmap)
    tr = tr.dropna(subset=["block"]); va = va.dropna(subset=["block"])
    params = {"objective": "binary", "num_threads": 1, "verbose": -1, "max_bin": 127, "seed": SEED,
              "learning_rate": 0.1, **tuned_params()}
    rounds = a.rounds

    def train(df):
        X, y = xy(df)
        return lgb.train(params, lgb.Dataset(X, y, feature_name=FEATURES, params={"max_bin": 127, "verbose": -1}), rounds)

    t0 = time.time()
    part_f, ref_f = ART / "spatial_partial.json", ART / "spatial_ref.txt"
    cache = json.loads(part_f.read_text()) if part_f.exists() and not a.restart else {}
    if cache and cache.get("cfg") != [a.blocks, a.frac, a.rounds]:
        cache = {}
    cache.setdefault("cfg", [a.blocks, a.frac, a.rounds]); cache.setdefault("rows", {})
    if ref_f.exists() and cache["rows"]:
        ref = lgb.Booster(model_file=str(ref_f))
    else:
        ref = train(tr)                               # sees every cell (random-in-space reference)
        ref.save_model(str(ref_f))
    rows, pooled_p, pooled_y = [], [], []
    for blk in sorted(cells.block.unique()):
        vb = va[va.block == blk]
        Xb, yb = xy(vb)
        if blk in cache["rows"]:
            rows.append(cache["rows"][blk]["row"])
            pooled_p.append(np.array(cache["rows"][blk]["p"], dtype=np.float32)); pooled_y.append(yb)
            continue
        if time.time() - t0 > a.budget:
            part_f.write_text(json.dumps(cache))
            raise SystemExit(f"time budget reached; rerun the same command to resume ({len(cache['rows'])} blocks done)")
        p_seen = ref.predict(Xb)
        held = train(tr[tr.block != blk])             # never saw this block's cells
        p_unseen = held.predict(Xb)
        pooled_p.append(p_unseen); pooled_y.append(yb)
        rows.append({"block": blk, "n_cells": int((cells.block == blk).sum()), "val_rows": len(vb),
                     "prevalence": round(float(yb.mean()), 4),
                     "pr_auc_seen_cells": round(float(average_precision_score(yb, p_seen)), 4),
                     "pr_auc_unseen_block": round(float(average_precision_score(yb, p_unseen)), 4),
                     "roc_auc_seen_cells": round(float(roc_auc_score(yb, p_seen)), 4),
                     "roc_auc_unseen_block": round(float(roc_auc_score(yb, p_unseen)), 4)})
        cache["rows"][blk] = {"row": rows[-1], "p": [round(float(x), 5) for x in p_unseen]}
        part_f.write_text(json.dumps(cache))
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    py, pp = np.concatenate(pooled_y), np.concatenate(pooled_p)
    df = pd.DataFrame(rows)
    summ = {"blocks": rows, "n_blocks": a.blocks, "train_frac": a.frac, "rounds": rounds,
            "pooled_unseen_pr_auc": round(float(average_precision_score(py, pp)), 4),
            "pooled_unseen_roc_auc": round(float(roc_auc_score(py, pp)), 4),
            "mean_block_pr_auc_seen": round(float(df.pr_auc_seen_cells.mean()), 4),
            "mean_block_pr_auc_unseen": round(float(df.pr_auc_unseen_block.mean()), 4),
            "min_block_pr_auc_unseen": round(float(df.pr_auc_unseen_block.min()), 4)}
    print(json.dumps({k: v for k, v in summ.items() if k != "blocks"}))
    (ART / "spatial_cv.json").write_text(json.dumps(summ, indent=2))
    mlflow, _run = mlflow_run("spatial_block_validation", "spatial_cv", {"family": "lgbm"})
    mlflow.log_params({"n_blocks": a.blocks, "train_frac": a.frac, "rounds": rounds,
                       "scheme": "leave-one-geographic-block-out (KMeans on cell centres)"})
    mlflow.log_metrics({"val_pr_auc_pooled_unseen": summ["pooled_unseen_pr_auc"],
                        "val_roc_auc_pooled_unseen": summ["pooled_unseen_roc_auc"],
                        "val_pr_auc_mean_block_seen": summ["mean_block_pr_auc_seen"],
                        "val_pr_auc_mean_block_unseen": summ["mean_block_pr_auc_unseen"]})
    mlflow.log_artifact(str(ART / "spatial_cv.json"))
    mlflow.end_run()


# ----------------------------------------------------------------------------- 4.5 test (opened ONCE)
def build_bundle():
    cal = joblib.load(ART / "calibrator.joblib")
    thr = json.loads((ROOT / "models" / "risk_thresholds.json").read_text())["thresholds"]
    return mu.WildfireModel(model=load_booster(), calibrator=cal["calibrator"], calibration_method=cal["method"],
                            features=list(FEATURES), thresholds=thr)


def climatology(train_df, df):
    clim = train_df.groupby(["cell_id", "month"])[TARGET].mean().rename("p")
    m = df.assign(month=df["date"].dt.month).merge(clim, on=["cell_id", "month"], how="left")
    return m["p"].fillna(train_df[TARGET].mean()).to_numpy()


def stage_test(a, cfg):
    lock = ART / ".test_opened"
    if lock.exists() and not a.force:
        raise SystemExit("Test 2024-2025 was already evaluated once (artifacts/.test_opened). Refusing to re-open it.")
    bundle = build_bundle()
    joblib.dump(bundle, ART / "wildfire_bundle.joblib")
    joblib.dump(bundle, ROOT / "models" / "wildfire_bundle.joblib")
    fwi = pd.read_parquet(ROOT / "data" / "fwi_scores.parquet", columns=["cell_id", "date", "fwi"])
    trn = mu.load_dataset(columns=["cell_id", "month", TARGET], years=cfg["years"]["train"])
    out = {}
    for split in ("val", "test"):
        df = mu.load_dataset(columns=FEATURES + ["cell_id", TARGET], years=cfg["years"][split]).reset_index(drop=True)
        y = df[TARGET].to_numpy()
        raw = bundle._raw(df); cal = bundle.apply_calibration(raw)
        clim = climatology(trn, df); fw = df[["cell_id", "date"]].merge(fwi, on=["cell_id", "date"], how="left")["fwi"].to_numpy()
        meta = pd.DataFrame({"cell_id": df.cell_id, "date": df.date, "y": y, "raw": raw, "cal": cal, "clim": clim, "fwi": fw})
        meta.to_parquet(ART / f"{split}_meta.parquet")
        out[split] = {
            "lightgbm_raw": rnd(metrics(y, raw)), "lightgbm_calibrated": rnd(metrics(y, cal)),
            "climatology": rnd({k: metrics(y, clim)[k] for k in ("pr_auc", "roc_auc", "brier")}),
            "fwi": rnd({"pr_auc": float(average_precision_score(y, np.nan_to_num(fw))),
                        "roc_auc": float(roc_auc_score(y, np.nan_to_num(fw)))}),
            "prevalence": round(float(y.mean()), 4), "rows": len(y),
            "risk_levels": level_stats(y, cal, bundle.thresholds)}
        if split == "test":
            print("TEST", json.dumps({k: v for k, v in out[split].items() if k != "risk_levels"}))
    base = json.loads((ROOT / "reports" / "baseline_metrics.json").read_text())
    st = json.loads((ART / "fit_state.json").read_text())
    final = {"model_name": mu.MODEL_NAME, "dataset_sha256": sha(), "features": FEATURES, "n_features": len(FEATURES),
             "calibration_method": bundle.calibration_method, "thresholds": bundle.thresholds,
             "lightgbm_params": st["params"], "best_iteration": st["best_iter"],
             "baseline_lightgbm_v2_no_coords_val": base["lightgbm_v2_no_coords"],
             "val_2022_2023": out["val"], "test_2024_2025": out["test"],
             "spatial_block_validation_val": json.loads((ART / "spatial_cv.json").read_text())}
    (ROOT / "reports" / "final_metrics.json").write_text(json.dumps(final, indent=2))
    rt = ROOT / "models" / "risk_thresholds.json"
    j = json.loads(rt.read_text())
    j["metrics_test"] = {k: out["test"]["lightgbm_calibrated"][k] for k in ("pr_auc", "roc_auc", "brier")}
    j["level_stats_test"] = out["test"]["risk_levels"]
    rt.write_text(json.dumps(j, indent=2))
    lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- SHAP + figures
def stage_explain(a, cfg):
    import shap
    from sklearn.calibration import calibration_curve
    meta = {s: pd.read_parquet(ART / f"{s}_meta.parquet") for s in ("val", "test")}
    # PR curves: Climatology vs FWI vs LightGBM
    for split, fname in (("test", "pr_curve_comparison.png"), ("val", "pr_curve_comparison_val.png")):
        m = meta[split]
        plt.figure(figsize=(7, 5.2))
        for col, lab, st in (("clim", "Climatology (cell x month)", "-"), ("fwi", "Canadian FWI", "-"), ("cal", "LightGBM (calibrated)", "-")):
            pr, rc, _ = precision_recall_curve(m.y, np.nan_to_num(m[col]))
            plt.plot(rc, pr, st, lw=2.2, label=f"{lab}  AP={average_precision_score(m.y, np.nan_to_num(m[col])):.3f}")
        plt.axhline(m.y.mean(), ls="--", c="gray", label=f"Random (prevalence {m.y.mean():.3f})")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.grid(alpha=.3); plt.legend(loc="upper right")
        plt.title(f"Precision-Recall, {'Test 2024-2025' if split == 'test' else 'Val 2022-2023'}, fire_next_3d")
        plt.tight_layout(); plt.savefig(FIG / fname, dpi=150); plt.close()
    # Calibration
    _fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for k, split in enumerate(("val", "test")):
        m = meta[split]
        ax[k].plot([0, 0.8], [0, 0.8], "k--", label="Perfect")
        for col, lab in (("raw", "Before calibration"), ("cal", "After (Platt)")):
            fr, mp = calibration_curve(m.y, m[col], n_bins=12, strategy="quantile")
            ax[k].plot(mp, fr, "o-", label=f"{lab}  Brier={brier_score_loss(m.y, m[col]):.4f}")
        ax[k].set_xlabel("Predicted probability"); ax[k].set_ylabel("Observed fire frequency"); ax[k].grid(alpha=.3)
        ax[k].set_title(f"Reliability curve, {'Val 2022-2023 (calibrator fitted here)' if split == 'val' else 'Test 2024-2025 (held-out)'}", fontsize=10)
        ax[k].legend()
    plt.tight_layout(); plt.savefig(FIG / "calibration_curve.png", dpi=150); plt.close()
    # SHAP on a random Val sample (Test is not used for interpretation)
    va = mu.load_dataset(columns=FEATURES + [TARGET], years=cfg["years"]["val"]).sample(8000, random_state=SEED)
    X = va[FEATURES]
    sv = shap.TreeExplainer(load_booster()).shap_values(X)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    plt.figure(); shap.summary_plot(sv, X, max_display=15, show=False)
    plt.title("SHAP summary: top-15 features (log-odds of fire in next 3 days)", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
    plt.figure(); shap.summary_plot(sv, X, plot_type="bar", max_display=15, show=False)
    plt.tight_layout(); plt.savefig(FIG / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    (ART / "shap_importance.json").write_text(json.dumps({k: round(float(v), 4) for k, v in imp.items()}, indent=2))
    print(imp.head(15).round(3).to_string())


# ----------------------------------------------------------------------------- MLflow final run + registry
def stage_register(a, cfg):
    from mlflow import MlflowClient

    from wildfire.mlflow_model import WildfirePyfunc
    fm = json.loads((ROOT / "reports" / "final_metrics.json").read_text())
    st = json.loads((ART / "fit_state.json").read_text())
    sp = json.loads((ART / "spatial_cv.json").read_text())
    mlflow, _run = mlflow_run("final_lgbm_calibrated", "final", {"family": "lgbm", "calibration": fm["calibration_method"]})
    mlflow.log_params({**{k: str(v) for k, v in st["params"].items()}, "best_iteration": st["best_iter"],
                       "train_years": "2012-2021", "val_years": "2022-2023", "test_years": "2024-2025"})
    v, t = fm["val_2022_2023"], fm["test_2024_2025"]
    mlflow.log_metrics({
        "val_pr_auc": v["lightgbm_calibrated"]["pr_auc"], "val_roc_auc": v["lightgbm_calibrated"]["roc_auc"],
        "val_brier": v["lightgbm_calibrated"]["brier"], "val_f1_opt": v["lightgbm_calibrated"]["f1_opt"],
        "val_brier_uncalibrated": v["lightgbm_raw"]["brier"], "val_pr_auc_fwi": v["fwi"]["pr_auc"],
        "val_pr_auc_climatology": v["climatology"]["pr_auc"],
        "test_pr_auc": t["lightgbm_calibrated"]["pr_auc"], "test_roc_auc": t["lightgbm_calibrated"]["roc_auc"],
        "test_brier": t["lightgbm_calibrated"]["brier"], "test_f1_opt": t["lightgbm_calibrated"]["f1_opt"],
        "test_brier_uncalibrated": t["lightgbm_raw"]["brier"], "test_pr_auc_fwi": t["fwi"]["pr_auc"],
        "test_pr_auc_climatology": t["climatology"]["pr_auc"],
        "spatial_pr_auc_pooled_unseen": sp["pooled_unseen_pr_auc"]})
    for f in sorted(FIG.glob("*.png")):
        mlflow.log_artifact(str(f), "figures")
    for f in (ROOT / "reports" / "final_metrics.json", ROOT / "models" / "risk_thresholds.json",
              ART / "shap_importance.json", ART / "compare.json", ART / "best_params.json"):
        mlflow.log_artifact(str(f), "reports")
    mlflow.lightgbm.log_model(load_booster(), name="lightgbm_booster")
    va = mu.load_dataset(columns=FEATURES, years=cfg["years"]["val"]).head(5)[FEATURES]
    info = mlflow.pyfunc.log_model(
        name="model", python_model=WildfirePyfunc(), artifacts={"bundle": str(ART / "wildfire_bundle.joblib")},
        code_paths=[str(ROOT / "src" / "wildfire")], input_example=va, signature=False,  # no strict dtype enforcement (API sends ints/floats)
        pip_requirements=["lightgbm", "scikit-learn", "pandas", "numpy", "joblib", "mlflow"],
        registered_model_name=mu.MODEL_NAME)
    mlflow.end_run()
    c = MlflowClient()
    ver = max(c.search_model_versions(f"name='{mu.MODEL_NAME}'"), key=lambda m: int(m.version)).version
    c.set_registered_model_alias(mu.MODEL_NAME, "candidate", ver)
    c.set_model_version_tag(mu.MODEL_NAME, ver, "dataset_sha256", sha())
    c.set_model_version_tag(mu.MODEL_NAME, ver, "val_pr_auc", str(v["lightgbm_calibrated"]["pr_auc"]))
    print(f"registered {mu.MODEL_NAME} v{ver} alias @candidate  uri={info.model_uri}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("compare"); s.add_argument("--family", required=True); s.add_argument("--frac", type=float, default=0.25)
    s = sub.add_parser("tune"); s.add_argument("--budget", type=int, default=200); s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--max-trials", type=int, default=40); s.add_argument("--v2", action="store_true")
    s = sub.add_parser("tune-catboost"); s.add_argument("--budget", type=int, default=240); s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--max-trials", type=int, default=14); s.add_argument("--v2", action="store_true")
    s = sub.add_parser("fit"); s.add_argument("--lr", type=float, default=0.05); s.add_argument("--budget", type=int, default=215)
    s.add_argument("--patience", type=int, default=100); s.add_argument("--max-rounds", type=int, default=900)
    s.add_argument("--restart", action="store_true")
    sub.add_parser("calibrate")
    s = sub.add_parser("spatial"); s.add_argument("--blocks", type=int, default=5); s.add_argument("--frac", type=float, default=0.25)
    s.add_argument("--rounds", type=int, default=250); s.add_argument("--budget", type=int, default=200)
    s.add_argument("--restart", action="store_true")
    for name in ("test", "explain", "register"):
        s = sub.add_parser(name); s.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    globals()[f"stage_{a.stage.replace(chr(45), chr(95))}"](a, cfg)
