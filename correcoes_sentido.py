"""
Correcoes manuais de sentido de vias.

Este modulo fica separado do dashboard para facilitar manutencao. Ele aplica
ajustes locais quando o sentido interpretado do OpenStreetMap nao corresponde
ao sentido real observado em campo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
from shapely.geometry import LineString, MultiLineString

COLUNAS_CORRECOES = ["u", "v", "key", "acao", "nome_via", "observacao"]

ACOES_CORRECAO = {
    "Mão única u → v": "mao_unica_uv",
    "Mão única v → u": "mao_unica_vu",
    "Mão dupla": "mao_dupla",
    "Remover sentido u → v": "remover_uv",
    "Remover sentido v → u": "remover_vu",
    "Inverter sentido atual": "inverter",
}


def carregar_correcoes_sentido(caminho_csv: Path) -> pd.DataFrame:
    """Carrega a tabela de correcoes. Se nao existir, retorna tabela vazia."""
    if not caminho_csv.exists():
        return pd.DataFrame(columns=COLUNAS_CORRECOES)

    df = pd.read_csv(caminho_csv)
    for coluna in COLUNAS_CORRECOES:
        if coluna not in df.columns:
            df[coluna] = ""
    return df[COLUNAS_CORRECOES].copy()


def salvar_correcao_sentido(
    caminho_csv: Path,
    u: int,
    v: int,
    key: int,
    acao: str,
    nome_via: str = "",
    observacao: str = "",
) -> pd.DataFrame:
    """Adiciona ou substitui uma correcao manual no CSV."""
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    df = carregar_correcoes_sentido(caminho_csv)
    nova_linha = pd.DataFrame(
        [
            {
                "u": int(u),
                "v": int(v),
                "key": int(key),
                "acao": acao,
                "nome_via": nome_via,
                "observacao": observacao,
            }
        ]
    )
    df = pd.concat([df, nova_linha], ignore_index=True)
    df = df.drop_duplicates(subset=["u", "v", "key"], keep="last")
    df.to_csv(caminho_csv, index=False)
    return df


def inverter_geometria(geometry: Any) -> Any:
    """Inverte a direcao da geometria para acompanhar o sentido da aresta."""
    if geometry is None or getattr(geometry, "is_empty", False):
        return geometry

    if geometry.geom_type == "LineString":
        return LineString(list(geometry.coords)[::-1])

    if geometry.geom_type == "MultiLineString":
        linhas = [LineString(list(line.coords)[::-1]) for line in reversed(geometry.geoms)]
        return MultiLineString(linhas)

    return geometry


def copiar_dados_aresta_orientados(data: dict, inverter: bool = False) -> dict:
    """Copia atributos de uma aresta, invertendo geometria quando necessario."""
    novo = dict(data)
    if inverter and "geometry" in novo:
        novo["geometry"] = inverter_geometria(novo["geometry"])
    return novo


def obter_dados_referencia(G: nx.MultiDiGraph, u: int, v: int, key: int) -> tuple[dict | None, bool]:
    """
    Busca dados de referencia para recriar uma aresta.

    Retorna (dados, inverter). inverter=True significa que os dados encontrados
    estavam no sentido oposto ao par u/v informado.
    """
    if G.has_edge(u, v, key):
        return G.edges[u, v, key], False

    if G.has_edge(u, v):
        first_key = next(iter(G[u][v]))
        return G.edges[u, v, first_key], False

    if G.has_edge(v, u, key):
        return G.edges[v, u, key], True

    if G.has_edge(v, u):
        first_key = next(iter(G[v][u]))
        return G.edges[v, u, first_key], True

    return None, False


def remover_sentido(G: nx.MultiDiGraph, u: int, v: int) -> None:
    """Remove todas as arestas existentes de u para v."""
    if not G.has_edge(u, v):
        return
    for key in list(G[u][v].keys()):
        G.remove_edge(u, v, key)


def garantir_sentido(G: nx.MultiDiGraph, u: int, v: int, key: int, dados: dict, inverter: bool) -> None:
    """Garante que exista uma aresta no sentido u->v."""
    if G.has_edge(u, v):
        return
    novos_dados = copiar_dados_aresta_orientados(dados, inverter=inverter)
    G.add_edge(u, v, key=key, **novos_dados)


def aplicar_correcao(G: nx.MultiDiGraph, u: int, v: int, key: int, acao: str) -> None:
    """Aplica uma correcao individual ao grafo direcionado."""
    dados, inverter = obter_dados_referencia(G, u, v, key)
    if dados is None:
        return

    if acao == "mao_dupla":
        garantir_sentido(G, u, v, key, dados, inverter)
        garantir_sentido(G, v, u, key, dados, not inverter)
        return

    if acao == "mao_unica_uv":
        remover_sentido(G, v, u)
        garantir_sentido(G, u, v, key, dados, inverter)
        return

    if acao == "mao_unica_vu":
        remover_sentido(G, u, v)
        garantir_sentido(G, v, u, key, dados, not inverter)
        return

    if acao == "remover_uv":
        remover_sentido(G, u, v)
        return

    if acao == "remover_vu":
        remover_sentido(G, v, u)
        return

    if acao == "inverter":
        if G.has_edge(u, v):
            remover_sentido(G, u, v)
            garantir_sentido(G, v, u, key, dados, not inverter)
        elif G.has_edge(v, u):
            remover_sentido(G, v, u)
            garantir_sentido(G, u, v, key, dados, inverter)


def aplicar_correcoes_sentido(G: nx.MultiDiGraph, caminho_csv: Path) -> nx.MultiDiGraph:
    """Aplica todas as correcoes salvas e retorna uma copia corrigida do grafo."""
    G_corrigido = G.copy()
    correcoes = carregar_correcoes_sentido(caminho_csv)

    for row in correcoes.itertuples(index=False):
        try:
            aplicar_correcao(
                G_corrigido,
                int(row.u),
                int(row.v),
                int(row.key),
                str(row.acao),
            )
        except (TypeError, ValueError):
            continue

    return G_corrigido
