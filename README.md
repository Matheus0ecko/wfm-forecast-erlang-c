# WFM: forecast de demanda + dimensionamento com Erlang C (dados reais)

Previsão de ligações por **dia da semana × intervalo de 30 min** e cálculo dos agentes necessários para o nível de serviço **80/20**, com backtest sobre **dados reais** de um call center bancário (1999, 417 mil ligações oferecidas). O resultado é confrontado com o que a operação de fato escalou e o SLA que ela realmente entregou.

Os dados vêm da camada gold do [wfm-databricks-pipeline](https://github.com/Matheus0ecko/wfm-databricks-pipeline), em `data/demanda_intervalo.csv`. A fonte é o Technion SEE Lab, *Anonymous Bank*.

## Resultado (backtest das últimas 8 semanas: 06/11 a 31/12/1999)

**Forecast**

| Modelo | WAPE |
|---|---|
| Média ponderada das 4 semanas anteriores (pesos 4-3-2-1) | **18,8%** |
| Baseline: mesmo dia da semana anterior | 23,3% |

**Agentes reais × recomendados pelo Erlang C** (1.553 intervalos com operação)

| Situação | Intervalos | SLA real médio |
|---|---|---|
| 3 ou mais agentes **abaixo** do recomendado | 172 | **24%** |
| Alinhado (±2) | 1.152 | 52% |
| 3 ou mais agentes **acima** do recomendado | 229 | **68%** |

**Leitura:**
- O SLA real acompanha de forma clara o gap de dimensionamento. Errar a escala custa nível de serviço.
- No período houve **818 h-agente acima do necessário** (≈ R$ 26 mil, a R$ 32/h) e **578 h-agente faltando**. O problema não é só ter pouca gente: é ter **gente no horário errado**.
- Mesmo "alinhado", o SLA real ficou em 52%, abaixo dos 80%. O motivo: "agentes ativos" (quem atendeu ao menos uma ligação no intervalo) superestima quem está de fato disponível. O [wfm-simulacao-filas](https://github.com/Matheus0ecko/wfm-simulacao-filas) calibra esse fator.

## Como funciona

1. `load_gold`: monta a grade completa de dias × 48 intervalos; intervalos sem ligação contam como zero.
2. `forecast_day`: o volume é a média ponderada das 4 semanas anteriores, e o TMA é a média ponderada pelo volume.
3. `erlang.py`: carga em Erlangs → menor número de agentes que atinge 80/20 com ocupação máxima de 85%, mais o shrinkage para chegar à escala.
4. `main.py`: backtest, comparação com o baseline e cruzamento com os agentes e o SLA reais. Grava `backtest_dimensionamento.csv`.

## Rodar

```bash
pip install -r requirements.txt
python main.py
python -m unittest -v
```

## Próximos passos

- Modelo com feriados e eventos como regressores (Prophet/SARIMAX), comparado pelo mesmo WAPE.
- Forecast de TMA por tipo de ligação.
- Otimizar a escala por turnos, e não por intervalo isolado.
