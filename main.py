"""
Analise de resiliencia da rede viaria urbana por simulacao de bloqueios
Cidade de aplicacao: Muriae, Minas Gerais, Brasil

Este script foi pensado para rodar localmente no VS Code.
Ele usa dados abertos do OpenStreetMap via OSMnx e calcula metricas
topologicas e de desempenho antes e depois da remocao de trechos criticos.

Saidas geradas:
- CSV com resumo da rede original
- CSV com ranking das arestas criticas por betweenness
- CSV com resultados das simulacoes de bloqueio
- CSV com ranking final de vulnerabilidade
- GeoPackage com as 10 arestas criticas
- PNGs com mapas da rede, arestas criticas e trecho de maior impacto
- HTML com mapa interativo para exploracao visual dos resultados
- CSV/GeoPackage com cenarios de bloqueio de obras e rotas alternativas

Observacao metodologica:
As velocidades sao assumidas de forma simplificada quando nao houver dado
confiavel no OSM. Ajuste o parametro VELOCIDADE_MEDIA_KMH conforme o estudo.
"""

# %% [markdown]
# # 1. Preparacao do ambiente no VS Code
# Crie um ambiente virtual, instale as dependencias e selecione o interpretador
# Python desse ambiente no VS Code.

# %%
# Comandos sugeridos no terminal do VS Code:
# python3 -m venv .venv
# source .venv/bin/activate  # macOS/Linux
# pip install -r outputs/requirements_resiliencia_muriae.txt
#
# No VS Code:
# 1. Abra a paleta de comandos.
# 2. Execute "Python: Select Interpreter".
# 3. Selecione o Python dentro de .venv.
# 4. Rode este arquivo com "Run Python File" ou pelo painel Run and Debug.

# %% [markdown]
# # 2. Importacao e parametros do estudo
# Definimos os parametros centrais da analise. A velocidade media e uma
# hipotese explicita e ajustavel.

# %%
from __future__ import annotations

import math
import unicodedata
import warnings
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString

from acessibilidade import (
    associar_pontos_a_nos,
    calcular_matriz_acessibilidade,
    carregar_pontos_essenciais,
    comparar_acessibilidade,
    resumir_comparacao_acessibilidade,
    resumir_melhor_acesso_por_origem,
)
from indicadores import (
    calcular_indice_impacto_operacional,
    calcular_redundancia_rotas,
    comparar_rankings_criticidade,
)

warnings.filterwarnings("ignore", category=UserWarning)

PLACE_NAME = "Muriaé, Minas Gerais, Brazil"
NETWORK_TYPE = "drive"
VELOCIDADE_MEDIA_KMH = 40.0
N_ARESTAS_CRITICAS = 10
AMOSTRA_NOS_CAMINHOS = 150
RANDOM_SEED = 42
OUTPUT_DIR = Path("resultados_resiliencia_muriae")
PONTOS_ESSENCIAIS_PATHS = [
    Path("pontos_essenciais.csv"),
    OUTPUT_DIR / "pontos_essenciais.csv",
]

# Cenarios opcionais para analisar bloqueios planejados, como obras.
# Edite os nomes abaixo conforme as vias que deseja testar.
# O script busca os nomes no atributo "name" do OpenStreetMap.
CENARIOS_BLOQUEIO_OBRAS = {
    "Obra - Avenida Altino Rodrigues Pereira": [
        "Avenida Altino Rodrigues Pereira",
    ],
    "Obra - Rua João Dornelas": [
        "Rua João Dornelas",
    ],
    "Obra simultanea - Centro": [
        "Rua João Dornelas",
        "Rua Francisco Cascelli",
        "Avenida Marechal Floriano",
    ],
}

# Limita quantas rotas alternativas serao calculadas por cenario.
# Para cada cenario, o codigo prioriza os trechos bloqueados mais longos.
MAX_ROTAS_ALTERNATIVAS_POR_CENARIO = 5

ox.settings.use_cache = True
ox.settings.log_console = True


# %% [markdown]
# # 3. Funcoes auxiliares
# Estas funcoes padronizam nomes de vias, criam geometrias quando necessario
# e calculam tempos de viagem com base em comprimento e velocidade media.

# %%
def ensure_output_dir(output_dir: Path = OUTPUT_DIR) -> Path:
    """Cria a pasta de resultados, se ela ainda nao existir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def normalize_street_name(name: Any) -> str:
    """Converte o atributo name do OSM em texto simples."""
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return "Sem nome no OSM"
    if isinstance(name, list):
        return "; ".join(str(item) for item in name)
    return str(name)


def normalize_for_match(text: Any) -> str:
    """Normaliza texto para comparacao de nomes de vias."""
    normalized = unicodedata.normalize("NFKD", normalize_street_name(text))
    without_accents = "".join(char for char in normalized if not unicodedata.combining(char))
    return " ".join(without_accents.lower().split())


def street_name_matches(osm_name: Any, target_name: str) -> bool:
    """Verifica se o nome da via no OSM corresponde ao nome informado."""
    target = normalize_for_match(target_name)
    if not target:
        return False

    if isinstance(osm_name, list):
        candidates = [normalize_for_match(name) for name in osm_name]
    else:
        candidates = [normalize_for_match(osm_name)]

    return any(target == candidate or target in candidate for candidate in candidates)


def edge_geometry(G: nx.MultiGraph, u: int, v: int, key: int, data: dict) -> LineString:
    """Retorna a geometria da aresta ou cria uma linha entre os nos."""
    if data.get("geometry") is not None:
        return data["geometry"]

    ux = G.nodes[u]["x"]
    uy = G.nodes[u]["y"]
    vx = G.nodes[v]["x"]
    vy = G.nodes[v]["y"]
    return LineString([(ux, uy), (vx, vy)])


def add_travel_time(
    G: nx.MultiGraph,
    velocidade_media_kmh: float = VELOCIDADE_MEDIA_KMH,
) -> nx.MultiGraph:
    """
    Adiciona tempo de viagem simplificado em minutos.

    A formula usa:
    tempo_min = comprimento_m / (velocidade_km_h * 1000 / 60)
    """
    if velocidade_media_kmh <= 0:
        raise ValueError("A velocidade media deve ser maior que zero.")

    metros_por_minuto = velocidade_media_kmh * 1000 / 60
    for _, _, _, data in G.edges(keys=True, data=True):
        length = data.get("length")
        if length is None or pd.isna(length):
            data["length"] = 0.0
        data["travel_time_min"] = float(data["length"]) / metros_por_minuto
    return G


def graph_to_undirected_largest_component(G: nx.MultiDiGraph) -> nx.MultiGraph:
    """
    Converte a rede para nao direcionada e mantem o maior componente conectado.

    Para analise de vulnerabilidade estrutural, a versao nao direcionada reduz
    o peso das regras de sentido viario e enfatiza conectividade fisica.
    """
    G_undirected = ox.convert.to_undirected(G)
    largest_nodes = max(nx.connected_components(G_undirected), key=len)
    return G_undirected.subgraph(largest_nodes).copy()


# %% [markdown]
# # 4. Download e preparacao da rede
# A rede viaria e baixada diretamente do OpenStreetMap. Em caso de erro de
# geocodificacao ou conexao, a excecao e apresentada com uma mensagem clara.

# %%
def baixar_rede_osm(place_name: str = PLACE_NAME, network_type: str = NETWORK_TYPE) -> nx.MultiDiGraph:
    """Baixa a rede viaria da cidade usando OSMnx."""
    try:
        G = ox.graph_from_place(place_name, network_type=network_type, simplify=True)
    except Exception as exc:
        raise RuntimeError(
            "Nao foi possivel baixar a rede no OSMnx. "
            "Verifique o nome do local, a conexao e a disponibilidade no OSM."
        ) from exc

    if len(G.nodes) == 0 or len(G.edges) == 0:
        raise RuntimeError("A rede baixada esta vazia. Revise o recorte espacial.")

    return G


def preparar_rede(
    place_name: str = PLACE_NAME,
    velocidade_media_kmh: float = VELOCIDADE_MEDIA_KMH,
) -> nx.MultiGraph:
    """
    Baixa, projeta, converte para nao direcionada, limpa componentes menores
    e adiciona comprimento/tempo de viagem.
    """
    G_projected = preparar_rede_direcionada(place_name, velocidade_media_kmh)
    G_clean = graph_to_undirected_largest_component(G_projected)
    G_clean = add_travel_time(G_clean, velocidade_media_kmh=velocidade_media_kmh)
    return G_clean


def preparar_rede_direcionada(
    place_name: str = PLACE_NAME,
    velocidade_media_kmh: float = VELOCIDADE_MEDIA_KMH,
) -> nx.MultiDiGraph:
    """
    Baixa e prepara a rede direcionada de circulacao veicular.

    Esta versao preserva os sentidos de circulacao interpretados pelo OSMnx a
    partir dos atributos do OpenStreetMap, como "oneway". Ela deve ser usada
    para rotas alternativas operacionais.
    """
    G_drive = baixar_rede_osm(place_name=place_name, network_type=NETWORK_TYPE)
    G_projected = ox.project_graph(G_drive)

    if not all("length" in data for _, _, _, data in G_projected.edges(keys=True, data=True)):
        G_projected = ox.distance.add_edge_lengths(G_projected)

    largest_nodes = max(nx.weakly_connected_components(G_projected), key=len)
    G_clean = G_projected.subgraph(largest_nodes).copy()
    G_clean = add_travel_time(G_clean, velocidade_media_kmh=velocidade_media_kmh)
    return G_clean


# %% [markdown]
# # 5. Metricas de desempenho da rede
# Algumas metricas de caminhos minimos podem ficar pesadas. Por isso, a media
# de distancias e tempos pode ser estimada por amostragem de pares origem-
# destino dentro do maior componente conectado.

# %%
def total_edge_attribute(G: nx.MultiGraph, attr: str) -> float:
    """Soma um atributo numerico das arestas."""
    return float(sum(data.get(attr, 0.0) or 0.0 for _, _, _, data in G.edges(keys=True, data=True)))


def graph_area_km2(G: nx.MultiGraph) -> float:
    """Estima a area do envelope convexo dos nos, em km2, usando CRS projetado."""
    nodes_gdf = ox.graph_to_gdfs(G, edges=False)
    area_m2 = nodes_gdf.unary_union.convex_hull.area
    return float(area_m2 / 1_000_000)


def sampled_shortest_path_mean(
    G: nx.MultiGraph,
    weight: str,
    sample_size: int = AMOSTRA_NOS_CAMINHOS,
    seed: int = RANDOM_SEED,
) -> float:
    """
    Calcula media amostral de caminhos minimos a partir de um subconjunto de nos.

    Retorna NaN caso a rede tenha menos de 2 nos ou nao haja caminhos validos.
    """
    nodes = list(G.nodes)
    if len(nodes) < 2:
        return float("nan")

    rng = np.random.default_rng(seed)
    n_sample = min(sample_size, len(nodes))
    sampled_nodes = list(rng.choice(nodes, size=n_sample, replace=False))

    distances = []
    for origin in sampled_nodes:
        lengths = nx.single_source_dijkstra_path_length(G, origin, weight=weight)
        for destination in sampled_nodes:
            if destination != origin and destination in lengths:
                distances.append(lengths[destination])

    if not distances:
        return float("nan")
    return float(np.mean(distances))


def calcular_metricas_rede(
    G: nx.MultiGraph,
    sample_size: int = AMOSTRA_NOS_CAMINHOS,
    seed: int = RANDOM_SEED,
) -> dict:
    """Calcula metricas basicas de conectividade e desempenho."""
    componentes = list(nx.connected_components(G))
    maior_componente = max(componentes, key=len) if componentes else set()
    area_km2 = graph_area_km2(G) if len(G.nodes) >= 3 else float("nan")
    comprimento_total_km = total_edge_attribute(G, "length") / 1000

    densidade_km_km2 = (
        comprimento_total_km / area_km2
        if area_km2 and not np.isnan(area_km2) and area_km2 > 0
        else float("nan")
    )

    return {
        "numero_nos": G.number_of_nodes(),
        "numero_arestas": G.number_of_edges(),
        "comprimento_total_km": comprimento_total_km,
        "area_convex_hull_km2": area_km2,
        "densidade_km_por_km2": densidade_km_km2,
        "numero_componentes": len(componentes),
        "tamanho_maior_componente": len(maior_componente),
        "percentual_nos_maior_componente": 100 * len(maior_componente) / max(G.number_of_nodes(), 1),
        "distancia_media_m_amostral": sampled_shortest_path_mean(G, "length", sample_size, seed),
        "tempo_medio_min_amostral": sampled_shortest_path_mean(G, "travel_time_min", sample_size, seed),
    }


# %% [markdown]
# # 6. Centralidades da rede
# A betweenness de arestas identifica trechos que participam de muitos caminhos
# minimos. Degree e closeness ajudam a caracterizar a importancia dos nos.

# %%
def calcular_centralidades(
    G: nx.MultiGraph,
    sample_size: int = AMOSTRA_NOS_CAMINHOS,
    seed: int = RANDOM_SEED,
) -> tuple[dict, dict, dict]:
    """
    Calcula betweenness de arestas, closeness de nos e degree centrality.

    Para redes grandes, a betweenness pode ser estimada com k nos amostrados.
    """
    k = min(sample_size, G.number_of_nodes())
    edge_betweenness = nx.edge_betweenness_centrality(
        G,
        k=k,
        normalized=True,
        weight="length",
        seed=seed,
    )
    closeness = nx.closeness_centrality(G, distance="length")
    degree = nx.degree_centrality(G)
    return edge_betweenness, closeness, degree


def ranking_arestas_criticas(
    G: nx.MultiGraph,
    edge_betweenness: dict,
    n: int = N_ARESTAS_CRITICAS,
) -> pd.DataFrame:
    """Seleciona as arestas com maior betweenness centrality."""
    rows = []
    for edge_id, centrality in edge_betweenness.items():
        if len(edge_id) == 3:
            u, v, key = edge_id
        else:
            u, v = edge_id
            key = 0

        if not G.has_edge(u, v, key):
            continue

        data = G.edges[u, v, key]
        rows.append(
            {
                "u": u,
                "v": v,
                "key": key,
                "nome_via": normalize_street_name(data.get("name")),
                "comprimento_m": float(data.get("length", 0.0) or 0.0),
                "tempo_viagem_min": float(data.get("travel_time_min", 0.0) or 0.0),
                "betweenness_aresta": float(centrality),
                "highway": normalize_street_name(data.get("highway")),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Nao foi possivel gerar ranking de arestas criticas.")

    return (
        df.sort_values("betweenness_aresta", ascending=False)
        .head(n)
        .reset_index(drop=True)
        .assign(posicao_centralidade=lambda x: np.arange(1, len(x) + 1))
    )


def exportar_arestas_criticas_gpkg(
    G: nx.MultiGraph,
    critical_edges: pd.DataFrame,
    output_path: Path,
) -> gpd.GeoDataFrame:
    """Exporta as arestas criticas em GeoPackage."""
    records = []
    for row in critical_edges.itertuples(index=False):
        data = G.edges[row.u, row.v, row.key]
        records.append(
            {
                "u": row.u,
                "v": row.v,
                "key": row.key,
                "nome_via": row.nome_via,
                "comprimento_m": row.comprimento_m,
                "tempo_min": row.tempo_viagem_min,
                "betweenness": row.betweenness_aresta,
                "geometry": edge_geometry(G, row.u, row.v, row.key, data),
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=G.graph.get("crs"))
    gdf.to_file(output_path, layer="arestas_criticas", driver="GPKG")
    return gdf


# %% [markdown]
# # 7. Simulacao de bloqueios
# Cada uma das 10 arestas criticas e removida individualmente. Em seguida,
# recalculamos conectividade, distancia media e tempo medio para estimar o
# impacto da interrupcao. As medias de distancia e tempo pos-bloqueio sao
# calculadas no maior componente remanescente; a perda de conectividade e
# representada separadamente pelas metricas de fragmentacao.

# %%
def simular_bloqueios(
    G_original: nx.MultiGraph,
    critical_edges: pd.DataFrame,
    metricas_base: dict,
    sample_size: int = AMOSTRA_NOS_CAMINHOS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Remove individualmente cada aresta critica e mede o impacto."""
    results = []
    base_largest = metricas_base["tamanho_maior_componente"]
    base_dist = metricas_base["distancia_media_m_amostral"]
    base_time = metricas_base["tempo_medio_min_amostral"]

    for row in critical_edges.itertuples(index=False):
        G_blocked = G_original.copy()
        if G_blocked.has_edge(row.u, row.v, row.key):
            G_blocked.remove_edge(row.u, row.v, row.key)

        componentes = list(nx.connected_components(G_blocked))
        maior_componente = max(componentes, key=len) if componentes else set()
        nos_fora_maior = G_blocked.number_of_nodes() - len(maior_componente)

        if maior_componente:
            G_largest = G_blocked.subgraph(maior_componente).copy()
        else:
            G_largest = G_blocked

        dist_media = sampled_shortest_path_mean(G_largest, "length", sample_size, seed)
        tempo_medio = sampled_shortest_path_mean(G_largest, "travel_time_min", sample_size, seed)

        perda_nos_maior = base_largest - len(maior_componente)
        variacao_maior_pct = 100 * perda_nos_maior / max(base_largest, 1)

        variacao_dist_pct = (
            100 * (dist_media - base_dist) / base_dist
            if base_dist and not np.isnan(base_dist)
            else float("nan")
        )
        variacao_tempo_pct = (
            100 * (tempo_medio - base_time) / base_time
            if base_time and not np.isnan(base_time)
            else float("nan")
        )

        results.append(
            {
                "id_cenario": f"bloqueio_{row.u}_{row.v}_{row.key}",
                "u": row.u,
                "v": row.v,
                "key": row.key,
                "nome_via": row.nome_via,
                "betweenness_aresta": row.betweenness_aresta,
                "numero_componentes_pos_bloqueio": len(componentes),
                "tamanho_maior_componente_pos_bloqueio": len(maior_componente),
                "nos_fora_do_maior_componente": nos_fora_maior,
                "perda_nos_maior_componente": perda_nos_maior,
                "variacao_tamanho_maior_componente_pct": -variacao_maior_pct,
                "distancia_media_m_pos_bloqueio": dist_media,
                "variacao_distancia_media_pct": variacao_dist_pct,
                "tempo_medio_min_pos_bloqueio": tempo_medio,
                "variacao_tempo_medio_pct": variacao_tempo_pct,
            }
        )

    return pd.DataFrame(results)


# %% [markdown]
# # 8. Indice simples de impacto
# O indice combina quatro dimensoes: aumento de componentes, perda de nos no
# maior componente, aumento de distancia media e aumento de tempo medio.
# Cada dimensao e normalizada entre 0 e 1 para compor um escore comparavel.

# %%
def minmax(series: pd.Series) -> pd.Series:
    """Normalizacao min-max robusta para series constantes ou vazias."""
    clean = series.replace([np.inf, -np.inf], np.nan).fillna(0)
    min_value = clean.min()
    max_value = clean.max()
    if max_value == min_value:
        return pd.Series(np.zeros(len(clean)), index=clean.index)
    return (clean - min_value) / (max_value - min_value)


def calcular_indice_vulnerabilidade(
    bloqueios: pd.DataFrame,
    componentes_base: int,
) -> pd.DataFrame:
    """Cria ranking de vulnerabilidade a partir dos impactos normalizados."""
    df = bloqueios.copy()
    df["aumento_componentes"] = df["numero_componentes_pos_bloqueio"] - componentes_base

    df["score_componentes"] = minmax(df["aumento_componentes"])
    df["score_perda_nos"] = minmax(df["perda_nos_maior_componente"])
    df["score_distancia"] = minmax(df["variacao_distancia_media_pct"])
    df["score_tempo"] = minmax(df["variacao_tempo_medio_pct"])

    df["indice_impacto"] = (
        df["score_componentes"]
        + df["score_perda_nos"]
        + df["score_distancia"]
        + df["score_tempo"]
    ) / 4

    return (
        df.sort_values("indice_impacto", ascending=False)
        .reset_index(drop=True)
        .assign(posicao_vulnerabilidade=lambda x: np.arange(1, len(x) + 1))
    )


# %% [markdown]
# # 9. Cenarios de bloqueio para obras
# Esta etapa permite avaliar vias especificas indicadas pelo usuario. O codigo
# localiza segmentos pelo nome da via no OpenStreetMap, remove todos os
# segmentos encontrados no cenario e calcula impactos e rotas alternativas.

# %%
def selecionar_arestas_por_vias(
    G: nx.MultiGraph,
    nomes_vias: list[str],
    nome_cenario: str,
) -> pd.DataFrame:
    """Seleciona arestas cujos nomes correspondem as vias informadas."""
    rows = []
    for u, v, key, data in G.edges(keys=True, data=True):
        osm_name = data.get("name")
        via_informada = next(
            (nome for nome in nomes_vias if street_name_matches(osm_name, nome)),
            None,
        )
        if via_informada is None:
            continue

        rows.append(
            {
                "cenario": nome_cenario,
                "via_informada": via_informada,
                "u": u,
                "v": v,
                "key": key,
                "nome_via_osm": normalize_street_name(osm_name),
                "comprimento_m": float(data.get("length", 0.0) or 0.0),
                "tempo_viagem_min": float(data.get("travel_time_min", 0.0) or 0.0),
                "highway": normalize_street_name(data.get("highway")),
            }
        )

    return pd.DataFrame(rows)


def remover_arestas(G: nx.MultiGraph, edges_df: pd.DataFrame) -> nx.MultiGraph:
    """Remove as arestas informadas e retorna uma copia do grafo."""
    G_blocked = G.copy()
    for row in edges_df.itertuples(index=False):
        if G_blocked.has_edge(row.u, row.v, row.key):
            G_blocked.remove_edge(row.u, row.v, row.key)
    return G_blocked


def metricas_pos_bloqueio(
    G_blocked: nx.MultiGraph,
    metricas_base: dict,
    sample_size: int = AMOSTRA_NOS_CAMINHOS,
    seed: int = RANDOM_SEED,
) -> dict:
    """Calcula metricas depois de um bloqueio planejado."""
    componentes = list(nx.connected_components(G_blocked))
    maior_componente = max(componentes, key=len) if componentes else set()
    G_largest = G_blocked.subgraph(maior_componente).copy() if maior_componente else G_blocked

    dist_media = sampled_shortest_path_mean(G_largest, "length", sample_size, seed)
    tempo_medio = sampled_shortest_path_mean(G_largest, "travel_time_min", sample_size, seed)

    base_largest = metricas_base["tamanho_maior_componente"]
    base_dist = metricas_base["distancia_media_m_amostral"]
    base_time = metricas_base["tempo_medio_min_amostral"]
    perda_nos_maior = base_largest - len(maior_componente)

    return {
        "numero_componentes_pos_bloqueio": len(componentes),
        "tamanho_maior_componente_pos_bloqueio": len(maior_componente),
        "nos_fora_do_maior_componente": G_blocked.number_of_nodes() - len(maior_componente),
        "perda_nos_maior_componente": perda_nos_maior,
        "variacao_tamanho_maior_componente_pct": -100 * perda_nos_maior / max(base_largest, 1),
        "distancia_media_m_pos_bloqueio": dist_media,
        "variacao_distancia_media_pct": (
            100 * (dist_media - base_dist) / base_dist
            if base_dist and not np.isnan(base_dist)
            else float("nan")
        ),
        "tempo_medio_min_pos_bloqueio": tempo_medio,
        "variacao_tempo_medio_pct": (
            100 * (tempo_medio - base_time) / base_time
            if base_time and not np.isnan(base_time)
            else float("nan")
        ),
    }


def simular_cenarios_obras(
    G: nx.MultiGraph,
    cenarios: dict[str, list[str]],
    metricas_base: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simula bloqueios por cenario de obra e retorna resumo e arestas bloqueadas."""
    scenario_rows = []
    blocked_edges = []

    for nome_cenario, nomes_vias in cenarios.items():
        edges_df = selecionar_arestas_por_vias(G, nomes_vias, nome_cenario)

        if edges_df.empty:
            scenario_rows.append(
                {
                    "cenario": nome_cenario,
                    "vias_informadas": "; ".join(nomes_vias),
                    "status": "Nenhuma aresta encontrada no OSM",
                    "arestas_bloqueadas": 0,
                    "comprimento_bloqueado_m": 0.0,
                }
            )
            continue

        blocked_edges.append(edges_df)
        G_blocked = remover_arestas(G, edges_df)
        metrics = metricas_pos_bloqueio(G_blocked, metricas_base)
        scenario_rows.append(
            {
                "cenario": nome_cenario,
                "vias_informadas": "; ".join(nomes_vias),
                "status": "Simulado",
                "arestas_bloqueadas": len(edges_df),
                "comprimento_bloqueado_m": float(edges_df["comprimento_m"].sum()),
                **metrics,
            }
        )

    resumo = pd.DataFrame(scenario_rows)
    if not resumo.empty and "numero_componentes_pos_bloqueio" in resumo.columns:
        resumo["aumento_componentes"] = (
            resumo["numero_componentes_pos_bloqueio"].fillna(metricas_base["numero_componentes"])
            - metricas_base["numero_componentes"]
        )
        resumo["score_componentes"] = minmax(resumo["aumento_componentes"])
        resumo["score_perda_nos"] = minmax(resumo.get("perda_nos_maior_componente", pd.Series(dtype=float)))
        resumo["score_distancia"] = minmax(resumo.get("variacao_distancia_media_pct", pd.Series(dtype=float)))
        resumo["score_tempo"] = minmax(resumo.get("variacao_tempo_medio_pct", pd.Series(dtype=float)))
        resumo["indice_impacto_obras"] = (
            resumo["score_componentes"]
            + resumo["score_perda_nos"]
            + resumo["score_distancia"]
            + resumo["score_tempo"]
        ) / 4
        resumo = resumo.sort_values("indice_impacto_obras", ascending=False).reset_index(drop=True)

    todas_arestas = pd.concat(blocked_edges, ignore_index=True) if blocked_edges else pd.DataFrame()
    return resumo, todas_arestas


def squared_distance(coord_a: tuple[float, float], coord_b: tuple[float, float]) -> float:
    """Calcula distancia quadratica entre duas coordenadas."""
    return (coord_a[0] - coord_b[0]) ** 2 + (coord_a[1] - coord_b[1]) ** 2


def best_edge_data_between_nodes(G: nx.MultiGraph, u: int, v: int) -> dict | None:
    """Seleciona a aresta mais curta entre dois nos consecutivos da rota."""
    edge_options = G.get_edge_data(u, v)
    if not edge_options:
        return None
    return min(edge_options.values(), key=lambda data: data.get("length", float("inf")) or float("inf"))


def geometry_coords_oriented_to_node(
    G: nx.MultiGraph,
    u: int,
    v: int,
    data: dict,
) -> list[tuple[float, float]]:
    """
    Retorna coordenadas da geometria da aresta orientadas de u para v.

    Isso evita desenhar rotas como linhas retas entre nos simplificados e faz
    a rota seguir o traçado real das vias registrado no OpenStreetMap.
    """
    geometry = data.get("geometry")
    if geometry is None or geometry.is_empty:
        coords = [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
    elif geometry.geom_type == "LineString":
        coords = list(geometry.coords)
    elif geometry.geom_type == "MultiLineString":
        coords = []
        for line in geometry.geoms:
            line_coords = list(line.coords)
            if coords and line_coords and coords[-1] == line_coords[0]:
                coords.extend(line_coords[1:])
            else:
                coords.extend(line_coords)
    else:
        coords = [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]

    if len(coords) < 2:
        return coords

    u_coord = (G.nodes[u]["x"], G.nodes[u]["y"])
    if squared_distance(coords[-1], u_coord) < squared_distance(coords[0], u_coord):
        coords = list(reversed(coords))

    return coords


def route_geometry_from_nodes(G: nx.MultiGraph, node_path: list[int]) -> LineString:
    """Cria geometria de rota seguindo as geometrias reais das arestas."""
    route_coords = []
    for u, v in zip(node_path[:-1], node_path[1:]):
        data = best_edge_data_between_nodes(G, u, v)
        if data is None:
            segment_coords = [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        else:
            segment_coords = geometry_coords_oriented_to_node(G, u, v, data)

        if not segment_coords:
            continue
        if route_coords and route_coords[-1] == segment_coords[0]:
            route_coords.extend(segment_coords[1:])
        else:
            route_coords.extend(segment_coords)

    if len(route_coords) < 2:
        route_coords = [(G.nodes[node]["x"], G.nodes[node]["y"]) for node in node_path]
    return LineString(route_coords)


def path_total_edge_attr(G: nx.MultiGraph, node_path: list[int], attr: str) -> float:
    """Soma o menor valor de um atributo entre cada par consecutivo da rota."""
    total = 0.0
    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_options = G.get_edge_data(u, v)
        if not edge_options:
            continue
        values = [data.get(attr, 0.0) or 0.0 for data in edge_options.values()]
        total += min(values) if values else 0.0
    return float(total)


def calcular_rotas_alternativas_obras(
    G: nx.MultiGraph,
    cenarios: dict[str, list[str]],
    max_rotas_por_cenario: int = MAX_ROTAS_ALTERNATIVAS_POR_CENARIO,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """
    Calcula rotas alternativas entre as extremidades dos principais trechos bloqueados.

    Para cada cenario, todos os segmentos da obra sao removidos. Depois, para
    os trechos bloqueados mais longos, o codigo procura o menor caminho entre
    seus nos de origem e destino usando a rede remanescente.
    """
    rows = []
    geometries = []

    for nome_cenario, nomes_vias in cenarios.items():
        edges_df = selecionar_arestas_por_vias(G, nomes_vias, nome_cenario)
        if edges_df.empty:
            continue

        G_blocked = remover_arestas(G, edges_df)
        candidates = edges_df.sort_values("comprimento_m", ascending=False).head(max_rotas_por_cenario)

        for row in candidates.itertuples(index=False):
            try:
                node_path = nx.shortest_path(G_blocked, row.u, row.v, weight="length")
                distancia_m = path_total_edge_attr(G_blocked, node_path, "length")
                tempo_min = path_total_edge_attr(G_blocked, node_path, "travel_time_min")
                status = "Rota alternativa encontrada"
                geometry = route_geometry_from_nodes(G_blocked, node_path)
                numero_nos_rota = len(node_path)
            except nx.NetworkXNoPath:
                node_path = []
                distancia_m = float("nan")
                tempo_min = float("nan")
                status = "Sem rota alternativa conectada"
                geometry = LineString()
                numero_nos_rota = 0

            record = {
                "cenario": nome_cenario,
                "via_bloqueada": row.nome_via_osm,
                "u_bloqueado": row.u,
                "v_bloqueado": row.v,
                "comprimento_trecho_bloqueado_m": row.comprimento_m,
                "status": status,
                "distancia_rota_alternativa_m": distancia_m,
                "tempo_rota_alternativa_min": tempo_min,
                "numero_nos_rota": numero_nos_rota,
                "sequencia_nos": " > ".join(str(node) for node in node_path),
            }
            rows.append(record)
            geometries.append(geometry)

    rotas_df = pd.DataFrame(rows)
    rotas_gdf = gpd.GeoDataFrame(rotas_df.copy(), geometry=geometries, crs=G.graph.get("crs"))
    if not rotas_gdf.empty:
        rotas_gdf = rotas_gdf[~rotas_gdf.geometry.is_empty].copy()
    return rotas_df, rotas_gdf


# %% [markdown]
# # 9. Mapas
# Os mapas estaticos sao salvos em PNG. O primeiro mostra a rede completa; o
# segundo destaca as 10 arestas com maior betweenness; o terceiro destaca a
# aresta cuja remocao gerou maior impacto no indice composto. Tambem geramos
# um mapa dinamico em HTML para facilitar a exploracao visual.

# %%
def plotar_rede(G: nx.MultiGraph, output_path: Path) -> None:
    """Mapa simples da rede viaria."""
    fig, ax = ox.plot_graph(
        G,
        node_size=0,
        edge_color="#5c6670",
        edge_linewidth=0.6,
        bgcolor="white",
        show=False,
        close=False,
    )
    ax.set_title("Rede viaria de Muriae/MG - OSM", fontsize=12)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_arestas_destacadas(
    G: nx.MultiGraph,
    edges_gdf: gpd.GeoDataFrame,
    output_path: Path,
    title: str,
    highlight_color: str = "#d73027",
) -> None:
    """Plota a rede e destaca um conjunto de arestas."""
    nodes_gdf, all_edges_gdf = ox.graph_to_gdfs(G)

    fig, ax = plt.subplots(figsize=(9, 9))
    all_edges_gdf.plot(ax=ax, linewidth=0.45, color="#b8c0c8")
    edges_gdf.plot(ax=ax, linewidth=2.8, color=highlight_color)
    ax.set_title(title, fontsize=12)
    ax.set_axis_off()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def gdf_from_edge_rows(G: nx.MultiGraph, edges: pd.DataFrame) -> gpd.GeoDataFrame:
    """Cria GeoDataFrame a partir de linhas contendo u, v e key."""
    records = []
    for row in edges.itertuples(index=False):
        attrs = row._asdict()
        data = G.edges[row.u, row.v, row.key]
        attrs["geometry"] = edge_geometry(G, row.u, row.v, row.key, data)
        records.append(
            attrs
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=G.graph.get("crs"))


def geometry_to_latlon_paths(geometry: Any) -> list[list[tuple[float, float]]]:
    """Converte LineString/MultiLineString em listas de coordenadas lat/lon."""
    if geometry is None or geometry.is_empty:
        return []

    if geometry.geom_type == "LineString":
        return [[(lat, lon) for lon, lat in geometry.coords]]

    if geometry.geom_type == "MultiLineString":
        paths = []
        for line in geometry.geoms:
            paths.append([(lat, lon) for lon, lat in line.coords])
        return paths

    return []


def popup_html(row: pd.Series, columns: list[str]) -> str:
    """Monta HTML simples para popup do Folium."""
    lines = ["<div style='font-family: Arial; font-size: 12px;'>"]
    for column in columns:
        if column not in row.index:
            continue
        value = row[column]
        if isinstance(value, float):
            value = round(value, 4)
        lines.append(f"<b>{column}</b>: {value}<br>")
    lines.append("</div>")
    return "".join(lines)


def add_edges_to_folium(
    mapa: folium.Map,
    gdf: gpd.GeoDataFrame,
    layer_name: str,
    color: str,
    weight: float,
    opacity: float,
    popup_columns: list[str] | None = None,
    show: bool = True,
    show_arrows: bool = False,
    arrow_repeat: bool = True,
    arrow_center: bool = False,
    arrow_size_px: int = 10,
) -> None:
    """Adiciona arestas ao mapa interativo como linhas clicaveis."""
    layer = folium.FeatureGroup(name=layer_name, show=show)
    popup_columns = popup_columns or []

    for _, row in gdf.iterrows():
        paths = geometry_to_latlon_paths(row.geometry)
        if not paths:
            continue

        for path in paths:
            popup = None
            if popup_columns:
                popup = folium.Popup(popup_html(row, popup_columns), max_width=360)

            polyline = folium.PolyLine(
                locations=path,
                color=color,
                weight=weight,
                opacity=opacity,
                popup=popup,
            ).add_to(layer)

            if show_arrows and len(path) >= 2:
                add_direction_arrows_to_path(
                    layer,
                    path,
                    color=color,
                    repeat=arrow_repeat,
                    center=arrow_center,
                    arrow_size_px=arrow_size_px,
                )

    layer.add_to(mapa)


def path_bearing_degrees(start: tuple[float, float], end: tuple[float, float]) -> float:
    """Calcula angulo aproximado entre dois pontos lat/lon para rotacionar seta."""
    lat1, lon1 = start
    lat2, lon2 = end
    dx = lon2 - lon1
    dy = -(lat2 - lat1)
    return math.degrees(math.atan2(dy, dx))


def segment_length_degrees(start: tuple[float, float], end: tuple[float, float]) -> float:
    """Comprimento aproximado de um segmento em graus, suficiente para posicionamento visual."""
    return math.hypot(end[0] - start[0], end[1] - start[1])


def point_along_path(
    path: list[tuple[float, float]],
    fraction: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """
    Retorna ponto interpolado no eixo da linha e o segmento usado para orientar a seta.

    O caminho chega em latitude/longitude. Para fins visuais no Folium, essa
    interpolacao simples posiciona a seta no eixo central da geometria exibida.
    """
    if len(path) < 2:
        return None

    segment_lengths = [
        segment_length_degrees(start, end)
        for start, end in zip(path[:-1], path[1:])
    ]
    total_length = sum(segment_lengths)
    if total_length == 0:
        return None

    target = total_length * fraction
    accumulated = 0.0
    for start, end, length in zip(path[:-1], path[1:], segment_lengths):
        if length == 0:
            continue
        if accumulated + length >= target:
            local_fraction = (target - accumulated) / length
            lat = start[0] + (end[0] - start[0]) * local_fraction
            lon = start[1] + (end[1] - start[1]) * local_fraction
            return (lat, lon), start, end
        accumulated += length

    return path[-1], path[-2], path[-1]


def arrow_fractions(repeat: bool, center: bool) -> list[float]:
    """Escolhe posicoes relativas ao longo do eixo da via."""
    if center or not repeat:
        return [0.5]
    return [0.25, 0.5, 0.75]


def add_direction_arrows_to_path(
    layer: folium.FeatureGroup,
    path: list[tuple[float, float]],
    color: str,
    repeat: bool,
    center: bool,
    arrow_size_px: int = 10,
) -> None:
    """Adiciona setas visiveis como marcadores HTML rotacionados."""
    for fraction in arrow_fractions(repeat=repeat, center=center):
        interpolated = point_along_path(path, fraction)
        if interpolated is None:
            continue

        (lat, lon), segment_start, segment_end = interpolated
        angle = path_bearing_degrees(segment_start, segment_end)
        html = f"""
        <div class="direction-arrow-zoom" style="
            color: {color};
            font-size: {arrow_size_px}px;
            font-weight: 900;
            line-height: {arrow_size_px}px;
            text-shadow: 0 0 2px white, 0 0 2px white;
            transform: rotate({angle:.1f}deg);
            transform-origin: center center;
            pointer-events: none;
        ">➤</div>
        """
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html=html,
                icon_size=(arrow_size_px, arrow_size_px),
                icon_anchor=(arrow_size_px // 2, arrow_size_px // 2),
            ),
        ).add_to(layer)


def adicionar_controle_zoom_setas(mapa: folium.Map, zoom_minimo: int = 16) -> None:
    """Oculta/mostra setas conforme o zoom atual do mapa."""
    map_name = mapa.get_name()
    script = f"""
    <script>
    (function() {{
        var map = {map_name};
        var minZoom = {int(zoom_minimo)};
        function updateDirectionArrows() {{
            var show = map.getZoom() >= minZoom;
            document.querySelectorAll('.direction-arrow-zoom, .uv-label-zoom').forEach(function(el) {{
                el.style.display = show ? 'block' : 'none';
            }});
        }}
        map.on('zoomend overlayadd layeradd', updateDirectionArrows);
        setTimeout(updateDirectionArrows, 300);
        setTimeout(updateDirectionArrows, 1000);
    }})();
    </script>
    """
    mapa.get_root().html.add_child(folium.Element(script))


def criar_mapa_interativo(
    G: nx.MultiGraph,
    critical_gdf: gpd.GeoDataFrame,
    worst_gdf: gpd.GeoDataFrame,
    output_path: Path,
    obras_gdf: gpd.GeoDataFrame | None = None,
    rotas_gdf: gpd.GeoDataFrame | None = None,
) -> None:
    """
    Gera mapa dinamico HTML com camadas para rede, arestas criticas e maior impacto.

    O mapa usa WGS84, pois bibliotecas web de mapas trabalham em latitude e
    longitude. As metricas continuam sendo calculadas no CRS projetado.
    """
    nodes_gdf, all_edges_gdf = ox.graph_to_gdfs(G)
    nodes_wgs = nodes_gdf.to_crs(epsg=4326)
    edges_wgs = all_edges_gdf.to_crs(epsg=4326).reset_index()
    critical_wgs = critical_gdf.to_crs(epsg=4326)
    worst_wgs = worst_gdf.to_crs(epsg=4326)
    obras_wgs = obras_gdf.to_crs(epsg=4326) if obras_gdf is not None and not obras_gdf.empty else None
    rotas_wgs = rotas_gdf.to_crs(epsg=4326) if rotas_gdf is not None and not rotas_gdf.empty else None

    center_lat = float(nodes_wgs.geometry.y.mean())
    center_lon = float(nodes_wgs.geometry.x.mean())
    mapa = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")

    folium.TileLayer("CartoDB positron", name="Base clara").add_to(mapa)

    add_edges_to_folium(
        mapa,
        edges_wgs,
        layer_name="Rede viaria completa",
        color="#7f8c8d",
        weight=1.2,
        opacity=0.45,
        show=True,
    )
    add_edges_to_folium(
        mapa,
        critical_wgs,
        layer_name="10 arestas criticas por betweenness",
        color="#d73027",
        weight=5,
        opacity=0.9,
        popup_columns=[
            "nome_via",
            "comprimento_m",
            "tempo_min",
            "betweenness",
            "u",
            "v",
        ],
        show=True,
    )
    add_edges_to_folium(
        mapa,
        worst_wgs,
        layer_name="Aresta de maior impacto no bloqueio",
        color="#313695",
        weight=8,
        opacity=1,
        popup_columns=[
            "nome_via",
            "indice_impacto",
            "numero_componentes_pos_bloqueio",
            "perda_nos_maior_componente",
            "variacao_distancia_media_pct",
            "variacao_tempo_medio_pct",
        ],
        show=True,
    )
    if obras_wgs is not None:
        add_edges_to_folium(
            mapa,
            obras_wgs,
            layer_name="Cenarios de obras - trechos bloqueados",
            color="#fdae61",
            weight=6,
            opacity=0.95,
            popup_columns=[
                "cenario",
                "via_informada",
                "nome_via_osm",
                "comprimento_m",
                "highway",
            ],
            show=True,
        )

    if rotas_wgs is not None:
        add_edges_to_folium(
            mapa,
            rotas_wgs,
            layer_name="Rotas alternativas sugeridas",
            color="#1a9850",
            weight=4,
            opacity=0.9,
            popup_columns=[
                "cenario",
                "via_bloqueada",
                "distancia_rota_alternativa_m",
                "tempo_rota_alternativa_min",
                "status",
            ],
            show=True,
            show_arrows=True,
        )

    legend = """
    <div style="
        position: fixed;
        bottom: 28px;
        left: 28px;
        width: 270px;
        z-index: 9999;
        background: white;
        border: 1px solid #999;
        padding: 10px;
        font-family: Arial;
        font-size: 12px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.25);
    ">
      <b>Resiliencia viaria - Muriae/MG</b><br>
      <span style="color:#7f8c8d;">&#9473;</span> Rede viaria completa<br>
      <span style="color:#d73027;">&#9473;</span> 10 arestas criticas<br>
      <span style="color:#313695;">&#9473;</span> Maior impacto simulado<br>
      <span style="color:#fdae61;">&#9473;</span> Bloqueios de obras<br>
      <span style="color:#1a9850;">&#9473; &#9654;</span> Rotas alternativas e sentido<br>
      Clique nas linhas destacadas para ver metricas.
    </div>
    """
    mapa.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(mapa)
    mapa.save(output_path)


# %% [markdown]
# # 10. Acessibilidade, redundancia e impacto operacional
# As funcoes abaixo ampliam a analise estrutural para dimensoes operacionais:
# acesso a servicos essenciais, alternativas de rota e comparacao entre
# criticidade topologica e impacto estimado. A metodologia permanece
# macroscópica e deve ser interpretada como apoio ao planejamento.

# %%
def localizar_arquivo_pontos_essenciais() -> Path | None:
    """Retorna o primeiro CSV de pontos essenciais encontrado no projeto."""
    for caminho in PONTOS_ESSENCIAIS_PATHS:
        if caminho.exists():
            return caminho
    return None


def analisar_acessibilidade_bloqueios(
    G: nx.MultiGraph,
    arestas_criticas: pd.DataFrame,
    caminho_pontos: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Calcula acessibilidade antes/depois dos bloqueios criticos.

    Se nao houver CSV de pontos essenciais, retorna tabelas vazias para manter
    compatibilidade com o fluxo original.
    """
    if caminho_pontos is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    pontos = carregar_pontos_essenciais(caminho_pontos)
    pontos_com_nos = associar_pontos_a_nos(G, pontos)
    matriz_base = calcular_matriz_acessibilidade(G, pontos_com_nos)
    acessibilidade_base = resumir_melhor_acesso_por_origem(matriz_base)

    pos_rows = []
    comparacoes = []
    for row in arestas_criticas.itertuples(index=False):
        id_cenario = f"bloqueio_{row.u}_{row.v}_{row.key}"
        G_blocked = G.copy()
        if G_blocked.has_edge(row.u, row.v, row.key):
            G_blocked.remove_edge(row.u, row.v, row.key)

        matriz_pos = calcular_matriz_acessibilidade(G_blocked, pontos_com_nos)
        acessibilidade_pos = resumir_melhor_acesso_por_origem(matriz_pos)
        if not acessibilidade_pos.empty:
            acessibilidade_pos = acessibilidade_pos.copy()
            acessibilidade_pos["id_cenario"] = id_cenario
            acessibilidade_pos["u"] = row.u
            acessibilidade_pos["v"] = row.v
            acessibilidade_pos["key"] = row.key
            acessibilidade_pos["nome_via"] = row.nome_via
            pos_rows.append(acessibilidade_pos)

        comparacao = comparar_acessibilidade(acessibilidade_base, acessibilidade_pos, id_cenario)
        if not comparacao.empty:
            comparacao["u"] = row.u
            comparacao["v"] = row.v
            comparacao["key"] = row.key
            comparacao["nome_via"] = row.nome_via
            comparacoes.append(comparacao)

    acessibilidade_pos_bloqueios = pd.concat(pos_rows, ignore_index=True) if pos_rows else pd.DataFrame()
    comparacao_acessibilidade = (
        pd.concat(comparacoes, ignore_index=True) if comparacoes else pd.DataFrame()
    )
    resumo_comparacao = resumir_comparacao_acessibilidade(comparacao_acessibilidade)
    if not resumo_comparacao.empty:
        mapa_cenarios = arestas_criticas[["u", "v", "key", "nome_via"]].copy()
        mapa_cenarios["id_cenario"] = (
            "bloqueio_"
            + mapa_cenarios["u"].astype(str)
            + "_"
            + mapa_cenarios["v"].astype(str)
            + "_"
            + mapa_cenarios["key"].astype(str)
        )
        resumo_comparacao = resumo_comparacao.merge(mapa_cenarios, on="id_cenario", how="left")
    return acessibilidade_base, acessibilidade_pos_bloqueios, resumo_comparacao


def analisar_redundancia_bloqueios(
    G: nx.MultiGraph,
    arestas_criticas: pd.DataFrame,
) -> pd.DataFrame:
    """Calcula redundancia de rotas entre as extremidades dos trechos criticos."""
    rows = []
    for row in arestas_criticas.itertuples(index=False):
        id_cenario = f"bloqueio_{row.u}_{row.v}_{row.key}"
        G_blocked = G.copy()
        if G_blocked.has_edge(row.u, row.v, row.key):
            G_blocked.remove_edge(row.u, row.v, row.key)

        pares = pd.DataFrame(
            [
                {
                    "id_cenario": id_cenario,
                    "origem_no": row.u,
                    "destino_no": row.v,
                    "custo_original": row.comprimento_m,
                }
            ]
        )
        redundancia = calcular_redundancia_rotas(G_blocked, pares, peso="length", max_rotas=3)
        if not redundancia.empty:
            redundancia["u"] = row.u
            redundancia["v"] = row.v
            redundancia["key"] = row.key
            redundancia["nome_via"] = row.nome_via
            rows.append(redundancia)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def preparar_ranking_impacto_operacional(
    ranking_vulnerabilidade: pd.DataFrame,
    resumo_acessibilidade: pd.DataFrame,
    redundancia: pd.DataFrame,
    metricas_base: dict,
) -> pd.DataFrame:
    """Une indicadores estruturais, acessibilidade e redundancia em um ranking."""
    base = ranking_vulnerabilidade.copy()
    if "id_cenario" not in base.columns:
        base["id_cenario"] = (
            "bloqueio_"
            + base["u"].astype(str)
            + "_"
            + base["v"].astype(str)
            + "_"
            + base["key"].astype(str)
        )

    if not resumo_acessibilidade.empty:
        cols = [
            "id_cenario",
            "tempo_medio_essenciais_base_min",
            "tempo_medio_essenciais_pos_bloqueio_min",
            "variacao_tempo_acesso_pct",
            "distancia_media_essenciais_base_m",
            "distancia_media_essenciais_pos_bloqueio_m",
            "variacao_distancia_acesso_pct",
            "quantidade_origens_perderam_acesso",
            "percentual_origens_sem_rota_pos_bloqueio",
            "perda_acessibilidade_pct",
        ]
        base = base.merge(
            resumo_acessibilidade[[c for c in cols if c in resumo_acessibilidade.columns]],
            on="id_cenario",
            how="left",
        )

    if not redundancia.empty:
        cols = [
            "id_cenario",
            "numero_rotas_alternativas_viaveis",
            "custo_melhor_rota",
            "custo_segunda_rota",
            "custo_terceira_rota",
            "razao_segunda_melhor_sobre_melhor",
            "razao_melhor_alternativa_rota_original",
            "penalidade_redundancia",
        ]
        base = base.merge(
            redundancia[[c for c in cols if c in redundancia.columns]],
            on="id_cenario",
            how="left",
        )

    base["aumento_componentes"] = (
        base["numero_componentes_pos_bloqueio"].fillna(metricas_base["numero_componentes"])
        - metricas_base["numero_componentes"]
    )
    return calcular_indice_impacto_operacional(base)


# %% [markdown]
# # 11. Pipeline principal
# Execute esta celula para baixar a rede, calcular metricas, simular bloqueios
# e exportar todos os resultados.

# %%
def executar_analise() -> dict[str, Any]:
    """Executa todas as etapas da metodologia."""
    output_dir = ensure_output_dir()

    print("Baixando e preparando rede direcionada...")
    G_direcionado = preparar_rede_direcionada(PLACE_NAME, VELOCIDADE_MEDIA_KMH)
    G = graph_to_undirected_largest_component(G_direcionado)
    G = add_travel_time(G, VELOCIDADE_MEDIA_KMH)

    print("Calculando metricas da rede original...")
    metricas_base = calcular_metricas_rede(G)
    metricas_df = pd.DataFrame([metricas_base])

    print("Calculando centralidades...")
    edge_betweenness, closeness, degree = calcular_centralidades(G)
    arestas_criticas = ranking_arestas_criticas(G, edge_betweenness, N_ARESTAS_CRITICAS)

    print("Simulando bloqueios...")
    bloqueios = simular_bloqueios(G, arestas_criticas, metricas_base)
    ranking_vulnerabilidade = calcular_indice_vulnerabilidade(
        bloqueios,
        componentes_base=metricas_base["numero_componentes"],
    )

    print("Calculando acessibilidade, redundancia e impacto operacional...")
    caminho_pontos = localizar_arquivo_pontos_essenciais()
    if caminho_pontos is None:
        print("Arquivo pontos_essenciais.csv nao encontrado; acessibilidade sera ignorada.")
    acessibilidade_base, acessibilidade_pos_bloqueios, comparacao_acessibilidade = (
        analisar_acessibilidade_bloqueios(G, arestas_criticas, caminho_pontos)
    )
    redundancia_rotas = analisar_redundancia_bloqueios(G, arestas_criticas)
    ranking_impacto_operacional = preparar_ranking_impacto_operacional(
        ranking_vulnerabilidade,
        comparacao_acessibilidade,
        redundancia_rotas,
        metricas_base,
    )
    comparacao_rankings = comparar_rankings_criticidade(
        arestas_criticas,
        ranking_impacto_operacional,
    )

    print("Simulando cenarios de obras e rotas alternativas...")
    resumo_obras, arestas_obras = simular_cenarios_obras(
        G,
        CENARIOS_BLOQUEIO_OBRAS,
        metricas_base,
    )
    rotas_obras, rotas_obras_gdf = calcular_rotas_alternativas_obras(
        G_direcionado,
        CENARIOS_BLOQUEIO_OBRAS,
    )

    print("Exportando tabelas...")
    metricas_df.to_csv(output_dir / "resumo_rede_original.csv", index=False)
    arestas_criticas.to_csv(output_dir / "ranking_arestas_criticas.csv", index=False)
    bloqueios.to_csv(output_dir / "resultados_bloqueios.csv", index=False)
    ranking_vulnerabilidade.to_csv(output_dir / "ranking_vulnerabilidade.csv", index=False)
    acessibilidade_base.to_csv(output_dir / "acessibilidade_base.csv", index=False)
    acessibilidade_pos_bloqueios.to_csv(output_dir / "acessibilidade_pos_bloqueios.csv", index=False)
    comparacao_acessibilidade.to_csv(output_dir / "comparacao_acessibilidade.csv", index=False)
    redundancia_rotas.to_csv(output_dir / "redundancia_rotas.csv", index=False)
    ranking_impacto_operacional.to_csv(output_dir / "ranking_impacto_operacional.csv", index=False)
    comparacao_rankings.to_csv(output_dir / "comparacao_ranking_topologico_operacional.csv", index=False)
    resumo_obras.to_csv(output_dir / "resultados_cenarios_obras.csv", index=False)
    arestas_obras.to_csv(output_dir / "arestas_bloqueadas_obras.csv", index=False)
    rotas_obras.to_csv(output_dir / "rotas_alternativas_obras.csv", index=False)

    print("Exportando geometrias...")
    critical_gdf = exportar_arestas_criticas_gpkg(
        G,
        arestas_criticas,
        output_dir / "arestas_criticas.gpkg",
    )
    obras_gdf = gdf_from_edge_rows(G, arestas_obras) if not arestas_obras.empty else gpd.GeoDataFrame()
    if not obras_gdf.empty:
        obras_gdf.to_file(output_dir / "arestas_bloqueadas_obras.gpkg", layer="obras", driver="GPKG")
    if not rotas_obras_gdf.empty:
        rotas_obras_gdf.to_file(output_dir / "rotas_alternativas_obras.gpkg", layer="rotas", driver="GPKG")

    print("Gerando mapas...")
    plotar_rede(G, output_dir / "mapa_rede_viaria_muriae.png")
    plotar_arestas_destacadas(
        G,
        critical_gdf,
        output_dir / "mapa_10_arestas_criticas.png",
        "10 arestas mais criticas por betweenness",
        highlight_color="#d73027",
    )

    pior_aresta = ranking_vulnerabilidade.head(1)
    pior_gdf = gdf_from_edge_rows(G, pior_aresta)
    plotar_arestas_destacadas(
        G,
        pior_gdf,
        output_dir / "mapa_aresta_maior_impacto.png",
        "Aresta cuja remocao causa maior impacto",
        highlight_color="#313695",
    )
    criar_mapa_interativo(
        G,
        critical_gdf,
        pior_gdf,
        output_dir / "mapa_interativo_resiliencia_muriae.html",
        obras_gdf=obras_gdf,
        rotas_gdf=rotas_obras_gdf,
    )

    print("Analise concluida.")
    print(f"Resultados salvos em: {output_dir.resolve()}")

    return {
        "grafo": G,
        "grafo_direcionado": G_direcionado,
        "metricas_base": metricas_df,
        "arestas_criticas": arestas_criticas,
        "bloqueios": bloqueios,
        "ranking_vulnerabilidade": ranking_vulnerabilidade,
        "acessibilidade_base": acessibilidade_base,
        "acessibilidade_pos_bloqueios": acessibilidade_pos_bloqueios,
        "comparacao_acessibilidade": comparacao_acessibilidade,
        "redundancia_rotas": redundancia_rotas,
        "ranking_impacto_operacional": ranking_impacto_operacional,
        "comparacao_rankings": comparacao_rankings,
        "resumo_obras": resumo_obras,
        "arestas_obras": arestas_obras,
        "rotas_alternativas_obras": rotas_obras,
        "centralidade_closeness_nos": closeness,
        "centralidade_degree_nos": degree,
    }


# Execute automaticamente quando rodar como script.
if __name__ == "__main__":
    resultados = executar_analise()


# %% [markdown]
# # 11. Interpretacao para artigo cientifico
#
# ## Metodologia
# A metodologia pode ser descrita como uma analise de vulnerabilidade estrutural
# da rede viaria urbana baseada em grafos. Os nos representam intersecoes e
# extremidades de vias, enquanto as arestas representam segmentos viarios
# extraidos do OpenStreetMap. A rede foi analisada em sua forma nao direcionada
# para enfatizar a conectividade fisica. Quando o objetivo for avaliar operacao
# viaria com sentidos de circulacao, recomenda-se repetir a analise com grafo
# direcionado.
#
# As arestas criticas foram selecionadas pela centralidade de intermediacao
# (edge betweenness centrality), que mede a frequencia com que um segmento
# aparece em caminhos minimos entre pares de nos. Em seguida, cada uma das 10
# arestas mais centrais foi removida individualmente, simulando um bloqueio
# localizado. A resposta da rede foi avaliada por mudancas no numero de
# componentes conectados, no tamanho do maior componente, na distancia media
# dos caminhos minimos e no tempo medio de viagem estimado.
#
# ## Resultados
# A tabela de arestas criticas indica os trechos com maior papel potencial de
# articulacao da rede. Valores altos de betweenness sugerem que a via concentra
# muitos caminhos minimos e, portanto, pode ser importante para a distribuicao
# dos fluxos urbanos.
#
# O ranking de vulnerabilidade deve ser interpretado como o impacto relativo da
# remocao simulada. Uma aresta pode ter alta centralidade, mas impacto moderado
# se houver rotas alternativas proximas. Por outro lado, uma aresta com menor
# centralidade relativa pode gerar grande perda de conectividade se funcionar
# como ponte entre bairros ou setores urbanos.
#
# O indice de impacto combina quatro efeitos: fragmentacao da rede, perda de
# nos no maior componente, aumento da distancia media e aumento do tempo medio.
# Quanto mais proximo de 1, maior a vulnerabilidade relativa entre os trechos
# avaliados. Esse indice nao deve ser tratado como medida absoluta de risco,
# mas como criterio de priorizacao para investigacoes de campo, planejamento de
# contingencia, manutencao preventiva e estudos mais detalhados de acessibilidade.
#
# ## Cuidados de interpretacao
# Os dados do OSM podem ter lacunas ou classificacoes incompletas. Alem disso,
# a velocidade media adotada e uma simplificacao; para estudos operacionais,
# substitua por velocidades observadas, limites regulamentados ou estimativas
# por tipo de via. A media de caminhos minimos por amostragem reduz custo
# computacional, mas introduz variabilidade; para publicacao, informe o tamanho
# da amostra e a semente aleatoria usada.
