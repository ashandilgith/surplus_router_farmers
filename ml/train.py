"""Train, backtest and save every model.   Run:  python -m ml.train

Backtest design (walk-forward style, no shuffling):
  train on origins before 2024-07-01, test on origins from 2024-07-01 on.
  Rows are only used for training if their TARGET week is also before the cut,
  otherwise the model would peek at test-period prices.
Then refit on all data for production.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score

from core.config import DATA_DIR, HORIZONS, MODEL_DIR
from ml import synth
from ml.features import build_dataset
from ml.models import DemandCurve, GlutClassifier, PriceForecaster, SupplyProjector

CUT = pd.Timestamp("2024-07-01")


def mape(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(np.mean(np.abs(yhat - y) / y) * 100)


def load_or_generate():
    mk_p, pl_p = DATA_DIR / "market.csv", DATA_DIR / "planting.csv"
    if mk_p.exists() and pl_p.exists():
        return pd.read_csv(mk_p, parse_dates=["week"]), pd.read_csv(pl_p, parse_dates=["week"])
    mk, pl = synth.generate()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mk.to_csv(mk_p, index=False)
    pl.to_csv(pl_p, index=False)
    return mk, pl


def backtest(market, planting):
    datasets = {h: build_dataset(market, planting, h) for h in HORIZONS}
    train = {h: d[d.target_week < CUT] for h, d in datasets.items()}
    pf = PriceForecaster(HORIZONS).fit(train)
    gc = GlutClassifier(HORIZONS).fit(train)
    out = {}
    for h, d in datasets.items():
        te = d[(d.origin_week >= CUT)].dropna(subset=["future_price", "seasonal_naive"])
        pred = pf.predict(te, h)
        p = gc.predict_proba(te, h)
        y = te["y_glut"].astype(int)
        inside = ((te.future_price >= pred.p10) & (te.future_price <= pred.p90)).mean()
        res = {
            "n_test": int(len(te)),
            "mape_model_p50": mape(te.future_price, pred.p50),
            "mape_last_value": mape(te.future_price, te.price_now),
            "mape_seasonal_naive": mape(te.future_price, te.seasonal_naive),
            "p10_p90_coverage": float(inside),
            "glut_rate_test": float(y.mean()),
            "glut_auc": float(roc_auc_score(y, p)),
            "glut_brier": float(brier_score_loss(y, p)),
            "glut_precision_at_red": float(precision_score(y, p >= 0.75, zero_division=0)),
            "glut_recall_at_red": float(recall_score(y, p >= 0.75, zero_division=0)),
            "glut_recall_at_yellow": float(recall_score(y, p >= 0.45, zero_division=0)),
            "by_crop_mape_p50": {ck: mape(g.future_price, pred.loc[g.index, "p50"]) for ck, g in te.groupby("crop")},
        }
        out[h] = res
    return out


def ablation_no_registry(market, planting):
    """How much does the planting registry help? Retrain with the registry signal
    blanked out (as if no farmer logged anything) and compare test MAPE."""
    blank = planting.copy()
    blank["area_registered_ha"] = 1.0       # constant => ratio 1.0 => no information
    return {h: r["mape_model_p50"] for h, r in backtest(market, blank).items()}


def main():
    market, planting = load_or_generate()
    metrics = {"backtest": backtest(market, planting)}
    metrics["ablation_no_registry_mape_p50"] = ablation_no_registry(market, planting)

    # Production fit on everything
    datasets = {h: build_dataset(market, planting, h) for h in HORIZONS}
    sp = SupplyProjector().fit(market, planting)
    dc = DemandCurve().fit(market)
    pf = PriceForecaster(HORIZONS).fit(datasets)
    gc = GlutClassifier(HORIZONS).fit(datasets)
    metrics["supply_coverage_estimate"] = sp.coverage
    metrics["price_flexibility_estimate"] = dc.flex
    metrics["price_flexibility_true"] = synth.FLEX
    metrics["registry_coverage_true"] = synth.REGISTRY_COVERAGE

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"supply": sp, "demand": dc, "price": pf, "glut": gc,
                 "trained_through": str(market.week.max().date())}, MODEL_DIR / "anicast.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps(metrics, indent=2, default=lambda x: round(float(x), 3)))


if __name__ == "__main__":
    main()
