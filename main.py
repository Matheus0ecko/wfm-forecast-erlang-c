"""Backtest do forecast + dimensionamento com Erlang C sobre os dados reais (1999).

Uso: python main.py [data/demanda_intervalo.csv]

1. Para cada dia das últimas 8 semanas, prevê o volume com as 4 semanas anteriores.
2. Mede o erro (WAPE) contra o realizado e contra um baseline ingênuo (mesmo dia da semana passada).
3. Calcula os agentes recomendados (Erlang C) e compara com os agentes que de fato trabalharam,
   cruzando com o nível de serviço real: subdimensionar custou SLA?
"""
import sys

import numpy as np
import pandas as pd

from erlang import agents_required
from forecast import forecast_day, load_gold, wape

BACKTEST_WEEKS = 8
AGENT_HOUR_COST = 32.0  # R$/hora-agente (custo carregado, hipótese para ilustrar o impacto)


def main(path: str) -> None:
    g = load_gold(path)
    days = sorted(g.date.unique())[-BACKTEST_WEEKS * 7:]

    rows = []
    for day in days:
        day = pd.Timestamp(day)
        fc = forecast_day(g, day)
        real = g[g.date == day][["slot", "offered", "aht_s", "agents_active", "service_level"]]
        naive = g[g.date == day - pd.Timedelta(weeks=1)][["slot", "offered"]].rename(columns={"offered": "naive"})
        rows.append(real.merge(fc, on="slot").merge(naive, on="slot").assign(date=day))
    bt = pd.concat(rows)

    # dias com operação muito abaixo do normal (feriados) distorcem a métrica; são reportados à parte
    daily = bt.groupby("date").agg(real=("offered", "sum"), fc=("forecast", "sum"))
    holidays = daily[daily.real < 0.5 * daily.fc].index
    normal = bt[~bt.date.isin(holidays)]

    print(f"Backtest: {len(days)} dias ({pd.Timestamp(days[0]):%d/%m} a {pd.Timestamp(days[-1]):%d/%m/%Y})")
    print(f"  WAPE do forecast (média ponderada 4 semanas): {wape(normal.offered, normal.forecast):.1%}")
    print(f"  WAPE do baseline (semana anterior):           {wape(normal.offered, normal.naive):.1%}")
    print(f"  dias atípicos excluídos (provável feriado): {[f'{d:%d/%m}' for d in holidays]}")

    # dimensionamento só onde há operação e o forecast tem TMA
    op = normal[(normal.forecast >= 5) & normal.aht_forecast.notna() & (normal.agents_active > 0)].copy()
    op["recommended"] = [agents_required(f, a) for f, a in zip(op.forecast, op.aht_forecast)]
    op["gap"] = op.agents_active - op.recommended
    op["faixa"] = pd.cut(op.gap, [-np.inf, -3, 2, np.inf], labels=["abaixo (3+ a menos)", "alinhado (+-2)", "acima (3+ a mais)"])

    print("\nAgentes reais x recomendados pelo Erlang C (intervalos com operação):")
    resumo = op.groupby("faixa", observed=True).agg(
        intervalos=("slot", "size"), sl_real=("service_level", "mean"), gap_medio=("gap", "mean"))
    print(resumo.to_string(float_format=lambda x: f"{x:.2f}"))

    hours = 0.5
    over = op.gap.clip(lower=0).sum() * hours
    under = (-op.gap).clip(lower=0).sum() * hours
    print(f"\nImpacto no período: {over:,.0f} h-agente acima do necessário "
          f"(≈ R$ {over * AGENT_HOUR_COST:,.0f}) e {under:,.0f} h-agente faltando.")

    op.to_csv("backtest_dimensionamento.csv", index=False)
    print("Detalhe por intervalo em backtest_dimensionamento.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/demanda_intervalo.csv")
