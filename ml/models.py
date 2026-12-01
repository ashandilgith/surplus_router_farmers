"""The four models.

SupplyProjector  - mechanistic: registry area -> tonnes arriving at harvest week.
DemandCurve      - econometric: how much price moves when supply moves (per crop).
PriceForecaster  - gradient-boosted quantile regression: P10/P50/P90 price h weeks out.
GlutClassifier   - gradient-boosted classifier: P(price at harvest < break-even).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from core.crops import CROPS
from ml.features import FEATURES

QUANTILES = (0.1, 0.5, 0.9)


class SupplyProjector:
    """tonnes(t+h) = registered_area(t+h-m) / coverage x yield.

    Coverage (share of real planting that is in the registry) is ESTIMATED from
    data: compare what the registry predicted with what actually arrived at the
    trading post over the last year. No need to know how many farmers exist.
    """

    def fit(self, market: pd.DataFrame, planting: pd.DataFrame, lookback_weeks: int = 52):
        self.coverage = {}
        for ck, c in CROPS.items():
            mk = market[market.crop == ck].set_index("week").sort_index()
            pl = planting[planting.crop == ck].set_index("week").sort_index()
            pred_t = (pl["area_registered_ha"].shift(c.maturity_weeks) * c.yield_t_per_ha).iloc[-lookback_weeks:]
            actual = mk["arrivals_t"].iloc[-lookback_weeks:]
            self.coverage[ck] = float(pred_t.sum() / actual.sum())
        return self

    def project(self, planting: pd.DataFrame, crop: str, weeks_ahead: int, as_of) -> pd.DataFrame:
        c = CROPS[crop]
        pl = planting[planting.crop == crop].set_index("week").sort_index()["area_registered_ha"]
        normal = pl.loc[:as_of].iloc[-52:].mean()
        rows = []
        for h in range(1, weeks_ahead + 1):
            tw = pd.Timestamp(as_of) + pd.Timedelta(weeks=h)
            pw = tw - pd.Timedelta(weeks=c.maturity_weeks)
            known = pw <= pd.Timestamp(as_of)
            area = float(pl.get(pw, normal)) if known else float(normal)
            rows.append({"target_week": tw, "tonnes": area / self.coverage[crop] * c.yield_t_per_ha,
                         "normal_tonnes": normal / self.coverage[crop] * c.yield_t_per_ha, "known": known})
        return pd.DataFrame(rows)


class DemandCurve:
    """Per crop:  log P = a + b*log(Supply) + c*log(fuel) + seasonal terms.

    -b is the price flexibility: % price change per 1% more supply. The simulator's
    true value is 1.8, so this doubles as a sanity check that we recover it.
    Note: OLS of price on quantity can be biased if supply also reacts to price
    within the same week; here supply is fixed months earlier at planting, which
    is exactly why this simple regression is defensible for vegetables.
    """

    def fit(self, market: pd.DataFrame):
        self.models, self.flex = {}, {}
        for ck in CROPS:
            d = market[market.crop == ck]
            X = self._X(d)
            y = np.log(d["price"])
            lr = LinearRegression().fit(X, y)
            self.models[ck] = lr
            self.flex[ck] = float(-lr.coef_[0])
        return self

    @staticmethod
    def _X(d):
        woy = d["week"].dt.isocalendar().week.to_numpy().astype(float)
        return np.column_stack([np.log(d["arrivals_t"] + d["imports_t"]), np.log(d["fuel_index"]),
                                np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52),
                                (woy >= 49).astype(float)])

    # ---- used by the same-day surplus router (core/router.py) ----
    def _rest(self, crop, week, fuel):
        """Everything in the regression except the supply term, for one week."""
        lr = self.models[crop]
        woy = float(pd.Timestamp(week).isocalendar().week)
        x = np.array([0.0, np.log(fuel), np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52),
                      float(woy >= 49)])
        return lr.intercept_ + float(lr.coef_ @ x)

    def price_at(self, crop: str, week, fuel: float, weekly_supply_t: float) -> float:
        """Expected price (PHP/kg) if `weekly_supply_t` tonnes reach the market that week."""
        b = self.models[crop].coef_[0]
        return float(np.exp(self._rest(crop, week, fuel) + b * np.log(max(weekly_supply_t, 1e-6))))

    def clearing_supply(self, crop: str, week, fuel: float, target_price: float) -> float:
        """Inverse of price_at: weekly tonnes the market absorbs while paying `target_price`.
        log P = rest + b log S   =>   S = exp((log P - rest) / b)."""
        b = self.models[crop].coef_[0]
        return float(np.exp((np.log(target_price) - self._rest(crop, week, fuel)) / b))

    def diversion_needed(self, crop: str, supply_t: float, price_forecast: float, target_price: float) -> float:
        """Tonnes to pull off the fresh market (cold storage, processing, rescue buys)
        so price rises from price_forecast to target_price.  P ~ S^-flex  =>  S' = S (P/P')^(1/flex)."""
        if price_forecast >= target_price:
            return 0.0
        s_new = supply_t * (price_forecast / target_price) ** (1 / self.flex[crop])
        return max(0.0, supply_t - s_new)


class PriceForecaster:
    """One set of 3 quantile models per horizon. Predicts log(P[t+h]/P[t])."""

    def __init__(self, horizons):
        self.horizons = horizons

    def _new(self, q):
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, categorical_features=[0], random_state=0)

    def fit(self, datasets: dict, calib_frac: float = 0.2):
        """Conformalised quantile regression (CQR):
        1. fit the quantile models on the earliest 80% of weeks,
        2. on the latest 20%, measure how far actuals fall outside [p10, p90],
        3. widen every future interval by that amount (in log space),
        4. refit the quantile models on 100% of the data.
        Gradient-boosted quantiles are usually overconfident; step 3 fixes the
        coverage without touching the median forecast."""
        self.models, self.widen = {}, {}
        for h in self.horizons:
            d = datasets[h].dropna(subset=FEATURES + ["y_logret"]).sort_values("origin_week")
            cut = d["origin_week"].quantile(1 - calib_frac)
            tr, ca = d[d.origin_week < cut], d[d.origin_week >= cut]
            lo = self._new(0.1).fit(tr[FEATURES], tr["y_logret"]).predict(ca[FEATURES])
            hi = self._new(0.9).fit(tr[FEATURES], tr["y_logret"]).predict(ca[FEATURES])
            y = ca["y_logret"].to_numpy()
            scores = np.maximum(lo - y, y - hi)
            n = len(scores)
            self.widen[h] = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * 0.8) / n)))
            self.models[h] = {q: self._new(q).fit(d[FEATURES], d["y_logret"]) for q in QUANTILES}
        return self

    def predict(self, X: pd.DataFrame, h: int) -> pd.DataFrame:
        preds = np.column_stack([self.models[h][q].predict(X[FEATURES]) for q in QUANTILES])
        preds.sort(axis=1)                 # fix rare quantile crossing
        preds[:, 0] -= self.widen[h]       # conformal widening
        preds[:, 2] += self.widen[h]
        price_now = X["price_now"].to_numpy()[:, None]
        out = pd.DataFrame(price_now * np.exp(preds), columns=["p10", "p50", "p90"], index=X.index)
        return out


class GlutClassifier:
    def __init__(self, horizons):
        self.horizons = horizons

    def fit(self, datasets: dict):
        self.models = {}
        for h in self.horizons:
            d = datasets[h].dropna(subset=FEATURES + ["y_glut"])
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=1.0, categorical_features=[0], class_weight="balanced", random_state=0)
            self.models[h] = clf.fit(d[FEATURES], d["y_glut"].astype(int))
        return self

    def predict_proba(self, X: pd.DataFrame, h: int) -> np.ndarray:
        return self.models[h].predict_proba(X[FEATURES])[:, 1]


def glut_prob_from_quantiles(p10, p50, p90, breakeven):
    """Alternative glut probability read straight off the price forecast:
    treat log-price as Normal with median p50 and spread from the P10-P90 band,
    then P(price < break-even) = Phi((log be - log p50) / sigma)."""
    from scipy.stats import norm
    sigma = (np.log(p90) - np.log(p10)) / (2 * 1.2816)
    return norm.cdf((np.log(breakeven) - np.log(p50)) / np.maximum(sigma, 1e-6))


def alert_level(p_glut: float) -> str:
    # class_weight="balanced" inflates probabilities, so thresholds are set on the
    # validation set for precision (see train.py metrics), not at 0.5.
    if p_glut >= 0.75:
        return "red"
    if p_glut >= 0.45:
        return "yellow"
    return "green"
