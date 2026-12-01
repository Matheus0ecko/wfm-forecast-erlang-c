"""Leitura da camada gold e previsão de volume e TMA por dia da semana x intervalo de 30 min."""
import numpy as np
import pandas as pd


def load_gold(path: str) -> pd.DataFrame:
    """Gold do pipeline -> grade completa (todo dia x 48 intervalos), intervalos sem ligação = 0."""
    g = pd.read_csv(path, parse_dates=["interval_start"])
    full = pd.date_range(g.interval_start.min().normalize(),
                         g.interval_start.max().normalize() + pd.Timedelta("23:30:00"), freq="30min")
    g = g.set_index("interval_start").reindex(full)
    g[["offered", "answered", "abandoned", "agents_active"]] = (
        g[["offered", "answered", "abandoned", "agents_active"]].fillna(0))
    g.index.name = "interval_start"
    g["date"] = g.index.normalize()
    g["weekday"] = g.index.dayofweek
    g["slot"] = g.index.hour * 2 + g.index.minute // 30
    return g.reset_index()


def forecast_day(history: pd.DataFrame, day: pd.Timestamp, weeks: int = 4) -> pd.DataFrame:
    """Previsão de um dia usando as N semanas anteriores no mesmo dia da semana.

    Volume: média ponderada (semanas recentes pesam mais).
    TMA: média ponderada pelo volume, para intervalos com pouco movimento não distorcerem.
    """
    past = [day - pd.Timedelta(weeks=k) for k in range(1, weeks + 1)]
    h = history[history.date.isin(past)].copy()
    h["w"] = h.date.map({d: weeks + 1 - k for k, d in enumerate(past, 1)})
    h["w_vol"] = h.w * h.offered
    h["aht_x"] = h.w_vol * h.aht_s.fillna(0)
    agg = h.groupby("slot").agg(w=("w", "sum"), wv=("w_vol", "sum"), ax=("aht_x", "sum"))
    out = pd.DataFrame({"slot": agg.index, "forecast": agg.wv / agg.w,
                        "aht_forecast": (agg.ax / agg.wv.replace(0, np.nan)).values})
    return out.reset_index(drop=True)


def wape(actual, forecast) -> float:
    """Erro absoluto ponderado: robusto a intervalos com volume zero (ao contrário do MAPE)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(actual - forecast).sum() / actual.sum())
