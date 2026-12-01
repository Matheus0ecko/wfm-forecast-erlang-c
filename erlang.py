"""Erlang C: probabilidade de espera, nível de serviço e agentes necessários."""
import math


def erlang_c(traffic: float, agents: int) -> float:
    """Probabilidade de um contato esperar na fila (Erlang C).

    Usa a recursão de Erlang B para não estourar fatorial com muitos agentes.
    """
    if agents <= traffic:
        return 1.0  # fila instável: todo mundo espera
    b = 1.0
    for k in range(1, agents + 1):
        b = traffic * b / (k + traffic * b)
    return agents * b / (agents - traffic * (1 - b))


def service_level(traffic: float, agents: int, aht_s: float, target_s: float) -> float:
    """% de contatos atendidos em até target_s segundos."""
    if agents <= traffic:
        return 0.0
    return 1 - erlang_c(traffic, agents) * math.exp(-(agents - traffic) * target_s / aht_s)


def agents_required(calls: float, aht_s: float, interval_s: int = 1800,
                    sl_target: float = 0.80, target_s: float = 20,
                    max_occupancy: float = 0.85) -> int:
    """Menor número de agentes que atinge o SLA e respeita a ocupação máxima."""
    if calls <= 0:
        return 0
    traffic = calls * aht_s / interval_s  # carga em Erlangs
    n = max(1, math.ceil(traffic / max_occupancy))
    while service_level(traffic, n, aht_s, target_s) < sl_target:
        n += 1
    return n


def with_shrinkage(agents: int, shrinkage: float = 0.30) -> int:
    """Converte agentes em posição para agentes escalados (pausas, absenteísmo, treinamento)."""
    return math.ceil(agents / (1 - shrinkage))
