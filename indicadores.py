"""
Indicadores operacionais para analise de resiliencia viaria urbana.

Os indices combinados aqui sao sinteticos e dependem de pesos definidos pelo
analista. Eles servem para comparar cenarios de planejamento e nao representam
previsao operacional exata de trafego.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

PESOS_IMPACTO_OPERACIONAL = {
    "tempo": 0.25,
    "distancia": 0.20,
    "acessibilidade": 0.25,
    "redundancia": 0.15,
    "saturacao": 0.10,
    "fragmentacao": 0.05,
}


def minmax(series: pd.Series) -> pd.Series:
    """Normalizacao min-max robusta para indicadores de criticidade."""
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    min_value = clean.min()
    max_value = clean.max()
    if max_value == min_value:
        return pd.Series(np.zeros(len(clean)), index=clean.index)
    return (clean - min_value) / (max_value - min_value)


def _primeira_coluna_existente(df: pd.DataFrame, candidatas: list[str]) -> pd.Series:
    for coluna in candidatas:
        if coluna in df.columns:
            return pd.to_numeric(df[coluna], errors="coerce")
    return pd.Series(np.zeros(len(df)), index=df.index)


def calcular_indice_impacto_operacional(
    df: pd.DataFrame,
    pesos: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Calcula ranking de impacto operacional com normalizacao min-max.

    O indice combina variacoes de tempo, distancia, acessibilidade,
    redundancia, saturacao e fragmentacao quando essas colunas existirem.
    Colunas ausentes recebem peso efetivo zero no calculo normalizado.
    """
    if df.empty:
        return df.copy()

    pesos_base = dict(PESOS_IMPACTO_OPERACIONAL)
    if pesos:
        pesos_base.update(pesos)

    out = df.copy()
    componentes = {
        "tempo": _primeira_coluna_existente(
            out,
            ["variacao_tempo_acesso_pct", "variacao_tempo_medio_pct", "variacao_tempo_pct"],
        ),
        "distancia": _primeira_coluna_existente(
            out,
            ["variacao_distancia_acesso_pct", "variacao_distancia_media_pct", "variacao_distancia_pct"],
        ),
        "acessibilidade": _primeira_coluna_existente(
            out,
            ["perda_acessibilidade_pct", "percentual_origens_sem_rota_pos_bloqueio"],
        ),
        "redundancia": _primeira_coluna_existente(out, ["penalidade_redundancia"]),
        "saturacao": _primeira_coluna_existente(out, ["delta_saturacao", "delta_saturacao_media"]),
        "fragmentacao": _primeira_coluna_existente(
            out,
            ["aumento_componentes", "numero_componentes_pos_bloqueio", "nos_fora_do_maior_componente"],
        ),
    }

    soma_pesos = 0.0
    indice = pd.Series(np.zeros(len(out)), index=out.index, dtype=float)
    for nome, valores in componentes.items():
        peso = float(pesos_base.get(nome, 0.0) or 0.0)
        if peso <= 0:
            continue
        coluna_score = f"score_operacional_{nome}"
        out[coluna_score] = minmax(valores)
        indice += peso * out[coluna_score]
        soma_pesos += peso

    out["indice_impacto_operacional"] = indice / soma_pesos if soma_pesos else 0.0
    out = out.sort_values("indice_impacto_operacional", ascending=False).reset_index(drop=True)
    out["posicao_impacto_operacional"] = np.arange(1, len(out) + 1)
    return out


def _peso_aresta(data: dict[str, Any], peso: str) -> float:
    valor = data.get(peso, data.get("length", 1.0))
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        valor = 1.0
    return max(valor, 1e-9)


def _simplificar_multigrafo(G: nx.Graph, peso: str) -> nx.Graph:
    """Converte MultiGraph/MultiDiGraph em grafo simples preservando menor peso."""
    H = nx.DiGraph() if G.is_directed() else nx.Graph()
    for node, data in G.nodes(data=True):
        H.add_node(node, **data)
    for u, v, data in G.edges(data=True):
        w = _peso_aresta(data, peso)
        if H.has_edge(u, v) and H[u][v].get(peso, float("inf")) <= w:
            continue
        attrs = dict(data)
        attrs[peso] = w
        H.add_edge(u, v, **attrs)
    return H


def calcular_redundancia_rotas(
    G: nx.Graph,
    pares_od: pd.DataFrame,
    peso: str = "length",
    max_rotas: int = 3,
) -> pd.DataFrame:
    """
    Calcula redundancia por par origem-destino usando shortest_simple_paths.

    Espera colunas ``id_cenario``, ``origem_no`` e ``destino_no``. Para cada
    par, retorna custos das melhores rotas e uma penalidade maior quando ha
    poucas alternativas ou quando a melhor alternativa e muito mais cara.
    """
    if pares_od.empty:
        return pd.DataFrame()

    H = _simplificar_multigrafo(G, peso)
    rows = []
    for row in pares_od.itertuples(index=False):
        origem = int(row.origem_no)
        destino = int(row.destino_no)
        id_cenario = str(getattr(row, "id_cenario", ""))
        try:
            gerador = nx.shortest_simple_paths(H, origem, destino, weight=peso)
            caminhos = []
            for caminho in gerador:
                caminhos.append(caminho)
                if len(caminhos) >= max_rotas:
                    break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            caminhos = []

        custos = []
        for caminho in caminhos:
            custo = sum(float(H[u][v].get(peso, 0.0) or 0.0) for u, v in zip(caminho[:-1], caminho[1:]))
            custos.append(custo)

        custo_1 = custos[0] if len(custos) > 0 else np.nan
        custo_2 = custos[1] if len(custos) > 1 else np.nan
        custo_3 = custos[2] if len(custos) > 2 else np.nan
        razao_2_1 = custo_2 / custo_1 if custo_1 and not np.isnan(custo_2) else np.nan
        custo_original = pd.to_numeric(getattr(row, "custo_original", np.nan), errors="coerce")
        razao_original = custo_1 / custo_original if custo_original and not np.isnan(custo_1) else np.nan
        penalidade_qtd = 1 - min(len(custos), max_rotas) / max(max_rotas, 1)
        penalidade_custo = max((razao_2_1 - 1) / 2, 0) if not np.isnan(razao_2_1) else 1

        rows.append(
            {
                "id_cenario": id_cenario,
                "origem_no": origem,
                "destino_no": destino,
                "numero_rotas_alternativas_viaveis": len(custos),
                "custo_melhor_rota": custo_1,
                "custo_segunda_rota": custo_2,
                "custo_terceira_rota": custo_3,
                "razao_segunda_melhor_sobre_melhor": razao_2_1,
                "razao_melhor_alternativa_rota_original": razao_original,
                "penalidade_redundancia": min(1.0, 0.6 * penalidade_qtd + 0.4 * penalidade_custo),
            }
        )

    return pd.DataFrame(rows)


def comparar_rankings_criticidade(
    ranking_topologico: pd.DataFrame,
    ranking_operacional: pd.DataFrame,
) -> pd.DataFrame:
    """Compara rankings por centralidade e por impacto operacional."""
    if ranking_topologico.empty or ranking_operacional.empty:
        return pd.DataFrame()

    topo = ranking_topologico.copy()
    oper = ranking_operacional.copy()
    chave = ["u", "v", "key"]
    if "posicao_centralidade" not in topo.columns:
        topo = topo.sort_values("betweenness_aresta", ascending=False).reset_index(drop=True)
        topo["posicao_centralidade"] = np.arange(1, len(topo) + 1)
    if "posicao_impacto_operacional" not in oper.columns:
        oper = calcular_indice_impacto_operacional(oper)

    cols_topo = chave + ["nome_via", "betweenness_aresta", "posicao_centralidade"]
    cols_oper = chave + ["indice_impacto_operacional", "posicao_impacto_operacional"]
    comparacao = topo[cols_topo].merge(oper[cols_oper], on=chave, how="outer")
    comparacao["diferenca_posicoes"] = (
        comparacao["posicao_centralidade"] - comparacao["posicao_impacto_operacional"]
    )

    try:
        spearman = comparacao[["posicao_centralidade", "posicao_impacto_operacional"]].corr(
            method="spearman"
        ).iloc[0, 1]
    except Exception:
        spearman = np.nan
    comparacao["correlacao_spearman_rankings"] = spearman

    topo_limite = comparacao["posicao_centralidade"].quantile(0.35)
    oper_limite = comparacao["posicao_impacto_operacional"].quantile(0.35)
    topo_baixo = comparacao["posicao_centralidade"].quantile(0.65)
    oper_baixo = comparacao["posicao_impacto_operacional"].quantile(0.65)
    comparacao["diagnostico"] = "criticidade coerente"
    comparacao.loc[
        (comparacao["posicao_centralidade"] <= topo_limite)
        & (comparacao["posicao_impacto_operacional"] >= oper_baixo),
        "diagnostico",
    ] = "topologicamente critico, baixo impacto operacional"
    comparacao.loc[
        (comparacao["posicao_centralidade"] >= topo_baixo)
        & (comparacao["posicao_impacto_operacional"] <= oper_limite),
        "diagnostico",
    ] = "baixo destaque topologico, alto impacto operacional"

    return comparacao.sort_values("posicao_impacto_operacional").reset_index(drop=True)
