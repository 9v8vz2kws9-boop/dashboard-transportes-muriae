"""
Dashboard interativo para simulacao de bloqueios de obras.

Execute no terminal do VS Code:
streamlit run dashboard.py

Fluxo:
1. O usuario valida o sentido das vias na rede.
2. Seleciona um ou mais trechos a bloquear por obras/intervencoes.
3. O app avalia acessibilidade e impacto estrutural no sistema viario.
"""

from __future__ import annotations

from itertools import combinations
from io import BytesIO
from numbers import Number
from pathlib import Path
import textwrap
import unicodedata

import folium
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import networkx as nx
import osmnx as ox
import pandas as pd
import streamlit as st
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points, unary_union
from streamlit_folium import st_folium

from acessibilidade import (
    COLUNAS_PONTOS_ESSENCIAIS,
    associar_pontos_a_nos,
    calcular_acesso_origem_servicos,
    calcular_matriz_acessibilidade,
    comparar_acesso_estabelecimentos,
    comparar_acessibilidade,
    resumir_comparacao_acessibilidade,
    resumir_melhor_acesso_por_origem,
)
from correcoes_sentido import (
    ACOES_CORRECAO,
    aplicar_correcoes_sentido,
    carregar_correcoes_sentido,
    salvar_correcao_sentido,
)
from gestores import renderizar_aba_gestores
from main import (
    AMOSTRA_NOS_CAMINHOS,
    PLACE_NAME,
    RANDOM_SEED,
    VELOCIDADE_MEDIA_KMH,
    add_travel_time,
    add_edges_to_folium,
    adicionar_controle_zoom_setas,
    calcular_metricas_rede,
    edge_geometry,
    geometry_coords_oriented_to_node,
    graph_to_undirected_largest_component,
    metricas_pos_bloqueio,
    path_total_edge_attr,
    preparar_rede_direcionada,
    remover_arestas,
    route_geometry_from_nodes,
)
from indicadores import calcular_indice_impacto_operacional

CORRECOES_SENTIDO_PATH = Path("correcoes_sentido_vias.csv")
PONTOS_ESSENCIAIS_PATHS = [
    Path("pontos_essenciais.csv"),
]
RANKING_OPERACIONAL_PATH = Path("resultados_resiliencia_muriae/ranking_impacto_operacional.csv")

st.set_page_config(
    page_title="Resiliencia viaria - Muriae/MG",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def carregar_rede(velocidade_media_kmh: float):
    """Carrega a rede direcionada e uma versao nao direcionada para metricas."""
    G_direcionado = preparar_rede_direcionada(PLACE_NAME, velocidade_media_kmh)
    G_nao_direcionado = graph_to_undirected_largest_component(G_direcionado)
    G_nao_direcionado = add_travel_time(G_nao_direcionado, velocidade_media_kmh)
    return G_nao_direcionado, G_direcionado


@st.cache_data(show_spinner=False)
def gdfs_rede(_G):
    """Converte grafo em GeoDataFrames para exibicao."""
    nodes_gdf, edges_gdf = ox.graph_to_gdfs(_G)
    return nodes_gdf, edges_gdf


def is_oneway_like(value) -> bool:
    """Identifica valores do OSM que indicam sentido unico."""
    if isinstance(value, list):
        return any(is_oneway_like(item) for item in value)
    return str(value).lower() in {"yes", "true", "1", "-1"}


@st.cache_data(show_spinner=False)
def gdf_arestas_direcionadas(_G):
    """Cria GeoDataFrame de arestas orientadas para visualizacao."""
    records = []
    for u, v, key, data in _G.edges(keys=True, data=True):
        coords = geometry_coords_oriented_to_node(_G, u, v, data)
        if len(coords) < 2:
            continue
        records.append(
            {
                "u": u,
                "v": v,
                "key": key,
                "nome_via": data.get("name", "Sem nome no OSM"),
                "oneway": data.get("oneway", ""),
                "highway": data.get("highway", ""),
                "comprimento_m": float(data.get("length", 0.0) or 0.0),
                "geometry": LineString(coords),
            }
        )

    return gpd.GeoDataFrame(records, geometry="geometry", crs=_G.graph.get("crs"))


@st.cache_data(show_spinner=False)
def carregar_pontos_essenciais_padrao() -> pd.DataFrame:
    """Carrega pontos essenciais de arquivo padrao, se existir."""
    for caminho in PONTOS_ESSENCIAIS_PATHS:
        if caminho.exists():
            return ler_csv_pontos_essenciais(caminho)
    return pd.DataFrame(columns=COLUNAS_PONTOS_ESSENCIAIS)


def caminho_pontos_essenciais_padrao() -> Path | None:
    """Retorna o caminho do CSV padrao de pontos essenciais, quando existir."""
    for caminho in PONTOS_ESSENCIAIS_PATHS:
        if caminho.exists():
            return caminho
    return None


def ler_csv_pontos_essenciais(caminho: Path) -> pd.DataFrame:
    """Le CSV de pontos essenciais aceitando separador ';' e linha titulo."""
    tentativas = [
        {"sep": ";", "skiprows": 1, "encoding": "utf-8-sig"},
        {"sep": ";", "encoding": "utf-8-sig"},
        {"sep": ",", "encoding": "utf-8-sig"},
    ]
    for kwargs in tentativas:
        try:
            df = pd.read_csv(caminho, **kwargs)
        except Exception:
            continue
        df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]
        if all(col in df.columns for col in COLUNAS_PONTOS_ESSENCIAIS):
            return df
    return pd.read_csv(caminho, sep=None, engine="python", encoding="utf-8-sig")


def normalizar_pontos_essenciais_df(df: pd.DataFrame) -> pd.DataFrame:
    """Valida e normaliza pontos essenciais informados pelo usuario."""
    df = df.copy()
    df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]
    faltantes = [col for col in COLUNAS_PONTOS_ESSENCIAIS if col not in df.columns]
    if faltantes:
        raise ValueError(f"Colunas obrigatorias ausentes: {', '.join(faltantes)}")
    pontos = df[COLUNAS_PONTOS_ESSENCIAIS].copy()
    pontos["id_ponto"] = pontos["id_ponto"].astype(str)
    pontos["nome"] = pontos["nome"].astype(str)
    pontos["tipo"] = pontos["tipo"].astype(str).str.strip().str.lower()
    pontos["latitude"] = pd.to_numeric(pontos["latitude"], errors="coerce")
    pontos["longitude"] = pd.to_numeric(pontos["longitude"], errors="coerce")
    return pontos.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)


def inicializar_estado() -> None:
    """Inicializa variaveis de sessao do Streamlit."""
    st.session_state.setdefault("arestas_bloqueadas", [])
    st.session_state.setdefault("arestas_bloqueio_pendentes", [])
    st.session_state.setdefault("ultimo_clique_adicionado", None)
    st.session_state.setdefault("ultimo_clique_bloqueio_pendente", None)
    st.session_state.setdefault("ultimo_clique_validacao", None)
    st.session_state.setdefault("ultimo_clique", None)
    st.session_state.setdefault("etapa_bloqueio_ok", False)
    st.session_state.setdefault("etapa_analise_ok", False)
    st.session_state.setdefault("etapa_correcao_ok", False)
    st.session_state.setdefault("trecho_correcao", None)
    st.session_state.setdefault("velocidade_media_kmh", float(VELOCIDADE_MEDIA_KMH))
    st.session_state.setdefault("amostra_nos_caminhos", int(AMOSTRA_NOS_CAMINHOS))
    st.session_state.setdefault("mostrar_sentidos", False)
    st.session_state.setdefault("zoom_minimo_setas", 16)
    st.session_state.setdefault("etapa_atual", "1. Validação da rede")
    st.session_state.setdefault("etapa_widget_version", 0)
    st.session_state.setdefault("cenarios_salvos", [])


def ponto_wgs84_para_crs_grafo(lat: float, lon: float, crs) -> Point:
    """Converte ponto clicado no mapa para o CRS projetado do grafo."""
    point = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(crs).iloc[0]
    return point


def interpretar_local(texto: str) -> tuple[float, float]:
    """
    Interpreta a origem informada como coordenada ou endereco.

    Formato recomendado para coordenadas: latitude, longitude
    Exemplo: -21.1304, -42.3668
    Se nao parecer coordenada, o texto e geocodificado com OSMnx/Nominatim.
    """
    valor = texto.strip()
    if not valor:
        raise ValueError("Informe origem e destino.")

    partes = [parte.strip() for parte in valor.split(",")]
    if len(partes) == 2:
        try:
            return float(partes[0]), float(partes[1])
        except ValueError:
            pass

    consulta = valor
    if "muria" not in valor.lower():
        consulta = f"{valor}, Muriaé, Minas Gerais, Brazil"
    lat, lon = ox.geocode(consulta)
    return float(lat), float(lon)


def normalizar_nome_busca(texto: str) -> str:
    """Normaliza texto para comparacao simples de nomes de vias."""
    sem_acento = unicodedata.normalize("NFKD", str(texto))
    sem_acento = "".join(ch for ch in sem_acento if not unicodedata.combining(ch))
    tokens = sem_acento.lower().replace(".", " ").split()
    expansoes = {
        "r": "rua",
        "av": "avenida",
        "cel": "coronel",
        "dr": "doutor",
        "gov": "governador",
        "pres": "presidente",
    }
    tokens = [expansoes.get(token, token) for token in tokens]
    return " ".join(tokens)


def nomes_aresta(data: dict) -> list[str]:
    """Retorna nomes de via da aresta como lista."""
    nome = data.get("name")
    if nome is None:
        return []
    if isinstance(nome, list):
        return [str(item) for item in nome if str(item).strip()]
    return [str(nome)]


def origem_por_via_ou_endereco(G, texto: str) -> dict:
    """
    Resolve a origem como via da rede, coordenada ou endereco geocodificado.

    Quando o texto corresponde ao nome de uma via no grafo, todos os trechos
    encontrados sao somados e a origem passa a ser o ponto medio do conjunto.
    """
    valor = texto.strip()
    consulta_norm = normalizar_nome_busca(valor)
    if not consulta_norm:
        raise ValueError("Informe a origem.")

    matches = []
    for u, v, key, data in G.edges(keys=True, data=True):
        nomes = nomes_aresta(data)
        nomes_norm = [normalizar_nome_busca(nome) for nome in nomes]
        if consulta_norm in nomes_norm:
            matches.append((u, v, key, data, nomes[0] if nomes else valor))

    if not matches:
        for u, v, key, data in G.edges(keys=True, data=True):
            nomes = nomes_aresta(data)
            nomes_norm = [normalizar_nome_busca(nome) for nome in nomes]
            if any(consulta_norm in nome_norm or nome_norm in consulta_norm for nome_norm in nomes_norm):
                matches.append((u, v, key, data, nomes[0] if nomes else valor))

    if matches:
        geoms = [edge_geometry(G, u, v, key, data) for u, v, key, data, _ in matches]
        geoms = [geom for geom in geoms if geom is not None and not geom.is_empty]
        if geoms:
            conjunto = unary_union(geoms)
            ponto_medio = nearest_points(conjunto, conjunto.centroid)[0]
            ponto_wgs = gpd.GeoSeries([ponto_medio], crs=G.graph.get("crs")).to_crs(epsg=4326).iloc[0]
            nomes_encontrados = sorted({nome for *_, nome in matches})
            comprimento_total_m = sum(float(geom.length) for geom in geoms)
            return {
                "id": "origem_via",
                "nome": valor,
                "lat": float(ponto_wgs.y),
                "lng": float(ponto_wgs.x),
                "modo": "via",
                "trechos_encontrados": len(matches),
                "comprimento_total_m": comprimento_total_m,
                "vias_encontradas": "; ".join(nomes_encontrados[:5]),
            }

    lat, lon = interpretar_local(valor)
    return {
        "id": "origem_usuario",
        "nome": valor,
        "lat": lat,
        "lng": lon,
        "modo": "coordenada/endereço",
    }


def nearest_node_from_latlon(G, lat: float, lon: float) -> int:
    """
    Encontra o no mais proximo de uma coordenada no CRS do grafo.

    A busca e feita diretamente nos nos do grafo para evitar a dependencia
    opcional scipy exigida pelo OSMnx em grafos projetados.
    """
    point = ponto_wgs84_para_crs_grafo(lat, lon, G.graph.get("crs"))
    nearest_node = min(
        G.nodes,
        key=lambda node: (G.nodes[node]["x"] - point.x) ** 2 + (G.nodes[node]["y"] - point.y) ** 2,
    )
    return int(nearest_node)


def projetar_latlon_para_crs(lat: float, lon: float, crs) -> tuple[float, float]:
    """Converte coordenada WGS84 para coordenada projetada do grafo."""
    point = ponto_wgs84_para_crs_grafo(lat, lon, crs)
    return float(point.x), float(point.y)


def _substring_coords_ate_distancia(coords: list[tuple[float, float]], distancia: float) -> list[tuple[float, float]]:
    """Recorta coordenadas do inicio ate uma distancia acumulada."""
    if len(coords) < 2:
        return coords
    line = LineString(coords)
    alvo = max(0.0, min(float(distancia), float(line.length)))
    if alvo <= 0:
        return [coords[0]]

    out = [coords[0]]
    acumulado = 0.0
    for inicio, fim in zip(coords[:-1], coords[1:]):
        segmento = LineString([inicio, fim])
        comprimento = float(segmento.length)
        if acumulado + comprimento < alvo:
            out.append(fim)
            acumulado += comprimento
            continue
        ponto = segmento.interpolate(alvo - acumulado)
        out.append((float(ponto.x), float(ponto.y)))
        break
    return out


def _substring_coords_de_distancia(coords: list[tuple[float, float]], distancia: float) -> list[tuple[float, float]]:
    """Recorta coordenadas de uma distancia acumulada ate o final."""
    if len(coords) < 2:
        return coords
    line = LineString(coords)
    alvo = max(0.0, min(float(distancia), float(line.length)))
    if alvo >= line.length:
        return [coords[-1]]

    acumulado = 0.0
    for index, (inicio, fim) in enumerate(zip(coords[:-1], coords[1:])):
        segmento = LineString([inicio, fim])
        comprimento = float(segmento.length)
        if acumulado + comprimento < alvo:
            acumulado += comprimento
            continue
        ponto = segmento.interpolate(alvo - acumulado)
        return [(float(ponto.x), float(ponto.y))] + coords[index + 1 :]
    return [coords[-1]]


def _deduplicar_coords(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Remove coordenadas consecutivas repetidas."""
    out = []
    for coord in coords:
        if not out or coord != out[-1]:
            out.append(coord)
    return out


def candidatos_acesso_ponto(G, lat: float, lon: float) -> list[dict]:
    """Gera candidatos de acesso do ponto exato para a aresta mais proxima."""
    x, y = projetar_latlon_para_crs(lat, lon, G.graph.get("crs"))
    ponto_exato = (x, y)
    u, v, key = ox.distance.nearest_edges(G, X=x, Y=y)
    u = int(u)
    v = int(v)
    key = int(key)
    data = G.edges[u, v, key] if G.has_edge(u, v, key) else G.edges[u, v, next(iter(G[u][v]))]
    coords = geometry_coords_oriented_to_node(G, u, v, data)
    if len(coords) < 2:
        coords = [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]

    linha = LineString(coords)
    ponto = Point(x, y)
    distancia_proj = linha.project(ponto)
    ponto_proj = linha.interpolate(distancia_proj)
    proj_coord = (float(ponto_proj.x), float(ponto_proj.y))
    trecho_u_proj = _substring_coords_ate_distancia(coords, distancia_proj)
    trecho_proj_v = _substring_coords_de_distancia(coords, distancia_proj)
    custo_reto = float(Point(ponto_exato).distance(ponto_proj))

    origem_para_u = _deduplicar_coords([ponto_exato, proj_coord] + list(reversed(trecho_u_proj))[1:])
    origem_para_v = _deduplicar_coords([ponto_exato, proj_coord] + trecho_proj_v[1:])
    u_para_destino = _deduplicar_coords(trecho_u_proj + [ponto_exato])
    v_para_destino = _deduplicar_coords(list(reversed(trecho_proj_v)) + [ponto_exato])

    return [
        {
            "node": u,
            "origem_connector": origem_para_u,
            "destino_connector": u_para_destino,
            "connector_cost": custo_reto + LineString(trecho_u_proj).length,
        },
        {
            "node": v,
            "origem_connector": origem_para_v,
            "destino_connector": v_para_destino,
            "connector_cost": custo_reto + LineString(trecho_proj_v).length,
        },
    ]


def montar_geometria_rota_ponto_a_ponto(
    G,
    node_path: list[int],
    acesso_origem: dict,
    acesso_destino: dict,
) -> LineString:
    """Monta rota conectando coordenadas exatas de origem e destino."""
    coords = list(acesso_origem["origem_connector"])
    rota_coords = list(route_geometry_from_nodes(G, node_path).coords) if len(node_path) >= 2 else []
    if coords and rota_coords and coords[-1] == rota_coords[0]:
        coords.extend(rota_coords[1:])
    else:
        coords.extend(rota_coords)

    destino_coords = list(acesso_destino["destino_connector"])
    if coords and destino_coords and coords[-1] == destino_coords[0]:
        coords.extend(destino_coords[1:])
    else:
        coords.extend(destino_coords)
    coords = _deduplicar_coords(coords)
    return LineString(coords) if len(coords) >= 2 else LineString()


def aresta_mais_proxima_do_clique(G, lat: float, lon: float) -> tuple[int, int, int]:
    """Retorna a aresta mais proxima do ponto clicado pelo usuario."""
    point = ponto_wgs84_para_crs_grafo(lat, lon, G.graph.get("crs"))
    u, v, key = ox.distance.nearest_edges(G, X=point.x, Y=point.y)
    return int(u), int(v), int(key)


def edge_records_to_df(G, edge_ids: list[tuple[int, int, int]]) -> pd.DataFrame:
    """Transforma arestas selecionadas em tabela."""
    rows = []
    for index, (u, v, key) in enumerate(edge_ids, start=1):
        if not G.has_edge(u, v, key):
            continue
        data = G.edges[u, v, key]
        rows.append(
            {
                "ordem": index,
                "u": u,
                "v": v,
                "key": key,
                "nome_via": data.get("name", "Sem nome no OSM"),
                "comprimento_m": float(data.get("length", 0.0) or 0.0),
                "tempo_min": float(data.get("travel_time_min", 0.0) or 0.0),
                "highway": data.get("highway", ""),
            }
        )
    return pd.DataFrame(rows)


def bloqueio_edge_records_to_df(
    G,
    edge_ids: list[tuple[int, int, int]],
    previous_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Transforma arestas de bloqueio em tabela editavel com sentido de bloqueio."""
    previous_values = {}
    if previous_df is not None and not previous_df.empty:
        for row in previous_df.itertuples(index=False):
            previous_values[(int(row.u), int(row.v), int(row.key))] = {
                "bloqueio_sentido": str(getattr(row, "bloqueio_sentido", "ambos") or "ambos"),
                "tipo_intervencao": str(getattr(row, "tipo_intervencao", "bloqueio total") or "bloqueio total"),
                "capacidade_remanescente_pct": float(
                    getattr(row, "capacidade_remanescente_pct", 0.0) or 0.0
                ),
            }

    rows = []
    for index, (u, v, key) in enumerate(edge_ids, start=1):
        if not G.has_edge(u, v, key):
            continue
        data = G.edges[u, v, key]
        edge_id = (int(u), int(v), int(key))
        previous = previous_values.get(edge_id, {})
        rows.append(
            {
                "ordem": index,
                "u": int(u),
                "v": int(v),
                "key": int(key),
                "nome_via": data.get("name", "Sem nome no OSM"),
                "comprimento_m": float(data.get("length", 0.0) or 0.0),
                "tempo_min": float(data.get("travel_time_min", 0.0) or 0.0),
                "highway": data.get("highway", ""),
                "bloqueio_sentido": previous.get("bloqueio_sentido", "ambos"),
                "tipo_intervencao": previous.get("tipo_intervencao", "bloqueio total"),
                "capacidade_remanescente_pct": previous.get("capacidade_remanescente_pct", 0.0),
            }
        )
    return pd.DataFrame(rows)


def edges_df_to_gdf(G, edges_df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Cria GeoDataFrame dos bloqueios selecionados."""
    if edges_df.empty:
        return gpd.GeoDataFrame(geometry=[], crs=G.graph.get("crs"))

    records = []
    for row in edges_df.itertuples(index=False):
        data = G.edges[row.u, row.v, row.key]
        record = row._asdict()
        record["geometry"] = edge_geometry(G, row.u, row.v, row.key, data)
        records.append(record)
    return gpd.GeoDataFrame(records, geometry="geometry", crs=G.graph.get("crs"))


def calcular_desvios_locais_bloqueios(
    G,
    bloqueios_df: pd.DataFrame,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """
    Calcula caminhos alternativos locais para os trechos bloqueados.

    Remove-se o conjunto de bloqueios do cenario e busca-se o menor caminho
    entre todos os pares de extremidades dos trechos bloqueados. Isso produz
    sugestoes cartograficas de desvio nas vias proximas da obra.
    """
    if bloqueios_df.empty:
        return pd.DataFrame(), gpd.GeoDataFrame(geometry=[], crs=G.graph.get("crs"))

    G_blocked = remover_arestas(G, bloqueios_df)
    rows = []
    geometries = []
    endpoints = []
    endpoint_vias = {}
    for row in bloqueios_df.itertuples(index=False):
        nome_via = str(getattr(row, "nome_via", "Sem nome no OSM") or "Sem nome no OSM")
        for node in [int(row.u), int(row.v)]:
            if node not in endpoints:
                endpoints.append(node)
            endpoint_vias.setdefault(node, set()).add(nome_via)

    for ordem, (origem_no, destino_no) in enumerate(combinations(endpoints, 2), start=1):
        status = "Rota alternativa encontrada"
        node_path = []
        distancia_m = None
        tempo_min = None
        geometry = LineString()
        try:
            node_path = nx.shortest_path(G_blocked, origem_no, destino_no, weight="length")
            distancia_m = path_total_edge_attr(G_blocked, node_path, "length")
            tempo_min = path_total_edge_attr(G_blocked, node_path, "travel_time_min")
            geometry = route_geometry_from_nodes(G_blocked, node_path)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            status = "Sem desvio conectado"

        vias_relacionadas = sorted(endpoint_vias.get(origem_no, set()) | endpoint_vias.get(destino_no, set()))

        rows.append(
            {
                "ordem": ordem,
                "extremidade_origem": origem_no,
                "extremidade_destino": destino_no,
                "vias_bloqueadas_relacionadas": "; ".join(vias_relacionadas),
                "status": status,
                "distancia_desvio_m": distancia_m,
                "tempo_desvio_min": tempo_min,
                "numero_nos_desvio": len(node_path),
                "sequencia_nos": " > ".join(str(node) for node in node_path),
            }
        )
        geometries.append(geometry)

    desvios_df = pd.DataFrame(rows)
    desvios_gdf = gpd.GeoDataFrame(desvios_df.copy(), geometry=geometries, crs=G.graph.get("crs"))
    if not desvios_gdf.empty:
        desvios_gdf = desvios_gdf[~desvios_gdf.geometry.is_empty & desvios_gdf.geometry.notna()].copy()
    return desvios_df, desvios_gdf


def add_uv_labels_to_folium(
    mapa: folium.Map,
    nodes_wgs: gpd.GeoDataFrame,
    edges_df: pd.DataFrame,
    layer_name: str = "Identificação u/v dos trechos selecionados",
) -> None:
    """Adiciona rotulos u/v nas extremidades dos trechos pre-selecionados."""
    if edges_df.empty:
        return

    layer = folium.FeatureGroup(name=layer_name, show=True)
    label_style = """
        display: flex;
        align-items: center;
        justify-content: center;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        border: 2px solid #111827;
        background: rgba(255, 255, 255, 0.94);
        color: #111827;
        font-size: 12px;
        font-weight: 800;
        line-height: 18px;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.30);
        pointer-events: none;
    """

    for row in edges_df.itertuples(index=False):
        for label, node_id in [("u", int(row.u)), ("v", int(row.v))]:
            if node_id not in nodes_wgs.index:
                continue
            point = nodes_wgs.loc[node_id].geometry
            folium.Marker(
                location=[float(point.y), float(point.x)],
                tooltip=f"{label}: nó {node_id}",
                icon=folium.DivIcon(
                    html=f'<div class="uv-label-zoom" style="{label_style}">{label}</div>',
                    icon_size=(18, 18),
                    icon_anchor=(9, 9),
                ),
            ).add_to(layer)

    layer.add_to(mapa)


def criar_mapa_dashboard(
    G,
    edges_gdf: gpd.GeoDataFrame,
    directed_edges_gdf: gpd.GeoDataFrame | None = None,
    mostrar_sentidos: bool = False,
    validacao_gdf: gpd.GeoDataFrame | None = None,
    bloqueios_pendentes_gdf: gpd.GeoDataFrame | None = None,
    bloqueios_gdf: gpd.GeoDataFrame | None = None,
    desvios_gdf: gpd.GeoDataFrame | None = None,
    pontos_essenciais_gdf: gpd.GeoDataFrame | None = None,
    zoom_minimo_setas: int = 16,
) -> folium.Map:
    """Cria mapa interativo do dashboard."""
    nodes_gdf, _ = gdfs_rede(G)
    nodes_wgs = nodes_gdf.to_crs(epsg=4326)
    edges_wgs = edges_gdf.to_crs(epsg=4326).reset_index()

    mapa = folium.Map(
        location=[float(nodes_wgs.geometry.y.mean()), float(nodes_wgs.geometry.x.mean())],
        zoom_start=13,
        tiles="CartoDB positron",
    )

    add_edges_to_folium(
        mapa,
        edges_wgs,
        layer_name="Rede viaria",
        color="#8a8f98",
        weight=1.1,
        opacity=0.45,
        show=True,
    )

    if mostrar_sentidos and directed_edges_gdf is not None and not directed_edges_gdf.empty:
        add_edges_to_folium(
            mapa,
            directed_edges_gdf.to_crs(epsg=4326),
            layer_name="Sentido real das vias (OSM)",
            color="#6a51a3",
            weight=1.4,
            opacity=0.75,
            popup_columns=["nome_via", "oneway", "highway", "comprimento_m", "u", "v"],
            show=False,
            show_arrows=True,
            arrow_repeat=False,
            arrow_center=True,
            arrow_size_px=11,
        )

    if validacao_gdf is not None and not validacao_gdf.empty:
        add_edges_to_folium(
            mapa,
            validacao_gdf.to_crs(epsg=4326),
            layer_name="Trecho selecionado para validação",
            color="#ffd92f",
            weight=7,
            opacity=0.95,
            popup_columns=["ordem", "nome_via", "comprimento_m", "tempo_min"],
            show=True,
        )
        add_uv_labels_to_folium(
            mapa,
            nodes_wgs,
            validacao_gdf,
            layer_name="Identificação u/v da validação",
        )

    if bloqueios_pendentes_gdf is not None and not bloqueios_pendentes_gdf.empty:
        add_edges_to_folium(
            mapa,
            bloqueios_pendentes_gdf.to_crs(epsg=4326),
            layer_name="Trechos selecionados para bloqueio",
            color="#ffd92f",
            weight=7,
            opacity=0.95,
            popup_columns=["ordem", "nome_via", "comprimento_m", "tempo_min", "bloqueio_sentido"],
            show=True,
        )
        add_uv_labels_to_folium(
            mapa,
            nodes_wgs,
            bloqueios_pendentes_gdf,
        )

    if bloqueios_gdf is not None and not bloqueios_gdf.empty:
        add_edges_to_folium(
            mapa,
            bloqueios_gdf.to_crs(epsg=4326),
            layer_name="Trechos bloqueados",
            color="#d73027",
            weight=6,
            opacity=0.95,
            popup_columns=["ordem", "nome_via", "comprimento_m", "tempo_min"],
            show=True,
        )

    if desvios_gdf is not None and not desvios_gdf.empty:
        add_edges_to_folium(
            mapa,
            desvios_gdf.to_crs(epsg=4326),
            layer_name="Desvios locais sugeridos",
            color="#2563eb",
            weight=1,
            opacity=0.0,
            popup_columns=[
                "vias_bloqueadas_relacionadas",
                "extremidade_origem",
                "extremidade_destino",
                "distancia_desvio_m",
                "tempo_desvio_min",
                "status",
            ],
            show=True,
            show_arrows=True,
            arrow_repeat=True,
            arrow_center=False,
            arrow_size_px=13,
        )

    if pontos_essenciais_gdf is not None and not pontos_essenciais_gdf.empty:
        pontos_wgs = pontos_essenciais_gdf.to_crs(epsg=4326)
        layer = folium.FeatureGroup(name="Pontos essenciais", show=True)
        cores_tipo = {
            "hospital": "red",
            "upa": "red",
            "bombeiros": "orange",
            "defesa civil": "cadetblue",
            "rodoviária": "purple",
            "rodoviaria": "purple",
            "escola": "green",
            "centro": "blue",
            "polo gerador": "darkblue",
        }
        for row in pontos_wgs.itertuples(index=False):
            tipo = str(getattr(row, "tipo", "") or "").lower()
            folium.Marker(
                [row.geometry.y, row.geometry.x],
                tooltip=f"{getattr(row, 'nome', 'Ponto essencial')} ({tipo})",
                popup=(
                    f"<b>{getattr(row, 'nome', 'Ponto essencial')}</b><br>"
                    f"Tipo: {tipo}<br>"
                    f"Nó: {getattr(row, 'no_rede', '')}"
                ),
                icon=folium.Icon(color=cores_tipo.get(tipo, "gray"), icon="info-sign"),
            ).add_to(layer)
        layer.add_to(mapa)

    folium.LayerControl(collapsed=False).add_to(mapa)
    adicionar_controle_zoom_setas(mapa, zoom_minimo=zoom_minimo_setas)
    return mapa


def format_metric(value, suffix: str = "") -> str:
    """Formata metricas para exibicao."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:,.2f}{suffix}".replace(",", "X").replace(".", ",").replace("X", ".")


def formatar_texto_tabela(value):
    """Padroniza valores vazios e status textuais para exibicao em tabelas."""
    if value is None or pd.isna(value):
        return "-"
    if isinstance(value, Number) and not isinstance(value, bool):
        return f"{float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if isinstance(value, str):
        texto = value.strip()
        if not texto or texto.lower() == "none":
            return "-"
        if "_" in texto:
            texto = texto.replace("_", " ")
            return texto[:1].upper() + texto[1:].lower()
        if texto.lower() in {"crítico", "critico", "alto", "moderado", "baixo", "não avaliado"}:
            return texto[:1].upper() + texto[1:].lower()
    return value


def titulo_coluna_tabela(coluna: str) -> str:
    """Converte nomes internos de colunas para cabecalhos legiveis."""
    texto = str(coluna)
    unidade = None
    for sufixo, label in [
        ("_pct", " (%)"),
        ("_km", " (km)"),
        ("_m", " (m)"),
        ("_min", " (min)"),
        ("_veic_h", " (veic/h)"),
    ]:
        if texto.endswith(sufixo):
            texto = texto[: -len(sufixo)]
            unidade = label
            break

    texto = texto.replace("_", " ")
    substituicoes = {
        "variacao": "variação",
        "distancia": "distância",
        "medio": "médio",
        "media": "média",
        "numero": "número",
        "nos": "nós",
        "cenario": "cenário",
        "intervencao": "intervenção",
        "pos": "pós",
        "norm": "normalizado",
    }
    partes = [substituicoes.get(parte, parte) for parte in texto.split()]
    cabecalho = " ".join(partes)
    if unidade:
        cabecalho = f"{cabecalho}{unidade}"
    return cabecalho.upper()


def preparar_tabela_exibicao(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica padrao visual comum a todas as tabelas exibidas."""
    tabela = df.copy()
    for coluna in tabela.columns:
        tabela[coluna] = tabela[coluna].map(formatar_texto_tabela)
    return tabela.rename(columns={col: titulo_coluna_tabela(col) for col in tabela.columns})


def estilizar_tabela_exibicao(df: pd.DataFrame):
    """Aplica estilo visual comum aos cabecalhos das tabelas."""
    return df.style.hide(axis="index").set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("color", "black"),
                    ("font-weight", "bold"),
                    ("text-align", "center"),
                    ("vertical-align", "middle"),
                    ("background-color", "#f3f4f6"),
                    ("border", "1px solid #d1d5db"),
                    ("padding", "6px 8px"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("border", "1px solid #e5e7eb"),
                    ("padding", "6px 8px"),
                    ("vertical-align", "middle"),
                ],
            },
            {
                "selector": "table",
                "props": [
                    ("border-collapse", "collapse"),
                    ("width", "100%"),
                ],
            },
        ]
    )


def exibir_tabela(df: pd.DataFrame) -> None:
    """Exibe tabela HTML para garantir estilo de cabecalho no Streamlit."""
    styler = estilizar_tabela_exibicao(preparar_tabela_exibicao(df))
    html = f'<div style="width:100%; overflow-x:auto;">{styler.to_html()}</div>'
    st.markdown(html, unsafe_allow_html=True)


def calcular_rota_otima_origem_ponto(
    G,
    origem: dict,
    ponto_essencial: pd.Series,
    peso: str = "length",
    velocidade_media_kmh: float = VELOCIDADE_MEDIA_KMH,
) -> tuple[dict | None, gpd.GeoDataFrame]:
    """Calcula a rota otima entre uma origem e um ponto essencial na rede informada."""
    acessos_origem = candidatos_acesso_ponto(G, float(origem["lat"]), float(origem["lng"]))
    acessos_destino = candidatos_acesso_ponto(
        G,
        float(ponto_essencial["latitude"]),
        float(ponto_essencial["longitude"]),
    )
    melhor = None
    for acesso_origem in acessos_origem:
        for acesso_destino in acessos_destino:
            try:
                node_path = nx.shortest_path(
                    G,
                    int(acesso_origem["node"]),
                    int(acesso_destino["node"]),
                    weight=peso,
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            distancia_rede = path_total_edge_attr(G, node_path, "length")
            custo_total = (
                distancia_rede
                + float(acesso_origem["connector_cost"])
                + float(acesso_destino["connector_cost"])
            )
            if melhor is None or custo_total < melhor["custo_total"]:
                melhor = {
                    "node_path": node_path,
                    "acesso_origem": acesso_origem,
                    "acesso_destino": acesso_destino,
                    "custo_total": custo_total,
                }

    if melhor is None:
        return None, gpd.GeoDataFrame(geometry=[], crs=G.graph.get("crs"))

    node_path = melhor["node_path"]
    geometry = montar_geometria_rota_ponto_a_ponto(
        G,
        node_path,
        melhor["acesso_origem"],
        melhor["acesso_destino"],
    )
    dados = {
        "origem": origem["nome"],
        "destino": ponto_essencial["nome"],
        "tipo_destino": ponto_essencial["tipo"],
        "origem_no": int(melhor["acesso_origem"]["node"]),
        "destino_no": int(melhor["acesso_destino"]["node"]),
        "distancia_m": float(melhor["custo_total"]),
        "tempo_min": path_total_edge_attr(G, node_path, "travel_time_min")
        + (float(melhor["acesso_origem"]["connector_cost"]) / 1000 / velocidade_media_kmh * 60)
        + (float(melhor["acesso_destino"]["connector_cost"]) / 1000 / velocidade_media_kmh * 60),
        "numero_nos_rota": len(node_path),
        "sequencia_nos": " > ".join(str(node) for node in node_path),
    }
    gdf = gpd.GeoDataFrame([dados], geometry=[geometry], crs=G.graph.get("crs"))
    return dados, gdf


def criar_mapa_origem_ponto_essencial(
    origem: dict,
    ponto_essencial: pd.Series,
    rota_gdf: gpd.GeoDataFrame | None = None,
) -> folium.Map:
    """Cria mapa simplificado com a origem e um ponto essencial escolhido."""
    origem_lat = float(origem["lat"])
    origem_lon = float(origem["lng"])
    destino_lat = float(ponto_essencial["latitude"])
    destino_lon = float(ponto_essencial["longitude"])
    mapa = folium.Map(
        location=[(origem_lat + destino_lat) / 2, (origem_lon + destino_lon) / 2],
        zoom_start=14,
        tiles="CartoDB positron",
    )
    if rota_gdf is not None and not rota_gdf.empty:
        add_edges_to_folium(
            mapa,
            rota_gdf.to_crs(epsg=4326),
            layer_name="Rota ótima considerando bloqueios",
            color="#2563eb",
            weight=5,
            opacity=0.9,
            popup_columns=["distancia_m", "tempo_min", "numero_nos_rota"],
            show=True,
            show_arrows=True,
            arrow_repeat=True,
            arrow_center=False,
            arrow_size_px=12,
        )
    folium.Marker(
        [origem_lat, origem_lon],
        tooltip="Origem",
        popup=f"<b>Origem</b><br>{origem['nome']}",
        icon=folium.Icon(color="blue", icon="play"),
    ).add_to(mapa)
    folium.Marker(
        [destino_lat, destino_lon],
        tooltip=str(ponto_essencial["nome"]),
        popup=(
            f"<b>{ponto_essencial['nome']}</b><br>"
            f"Tipo: {ponto_essencial['tipo']}"
        ),
        icon=folium.Icon(color="red", icon="info-sign"),
    ).add_to(mapa)
    mapa.fit_bounds(
        [[origem_lat, origem_lon], [destino_lat, destino_lon]],
        padding=(32, 32),
    )
    return mapa


def safe_pct_change(after: float | None, before: float | None) -> float | None:
    """Calcula variacao percentual protegendo divisao por zero."""
    if before is None or after is None or pd.isna(before) or pd.isna(after) or before == 0:
        return None
    return 100 * (after - before) / before


def classificar_severidade(indice: float | None, impacto: dict | None = None) -> str:
    """Classifica o impacto do cenario para leitura gerencial."""
    if indice is None or pd.isna(indice):
        return "Não avaliado"
    if impacto and impacto.get("nos_fora_do_maior_componente", 0) > 0:
        return "Crítico"
    if indice >= 50:
        return "Crítico"
    if indice >= 25:
        return "Alto"
    if indice >= 10:
        return "Moderado"
    return "Baixo"


def calcular_indice_impacto_cenario(
    impacto: dict | None,
    perda_acessibilidade_pct: float | None = None,
) -> tuple[float | None, str]:
    """
    Combina efeitos estruturais e de acessibilidade em um indice simples.

    O indice e uma medida comparativa entre cenarios, nao uma grandeza fisica.
    """
    valores = {
        "tempo_rede": max(0.0, (impacto or {}).get("variacao_tempo_medio_pct") or 0.0),
        "distancia_rede": max(0.0, (impacto or {}).get("variacao_distancia_media_pct") or 0.0),
        "perda_conectividade": max(0.0, float((impacto or {}).get("nos_fora_do_maior_componente") or 0.0)),
        "perda_acessibilidade": max(0.0, perda_acessibilidade_pct or 0.0),
    }
    indice = (
        0.30 * valores["tempo_rede"]
        + 0.20 * valores["distancia_rede"]
        + 0.25 * valores["perda_acessibilidade"]
        + 0.25 * min(valores["perda_conectividade"], 100.0)
    )
    return float(indice), classificar_severidade(indice, impacto)


def montar_resumo_cenario(
    nome_cenario: str,
    descricao_cenario: str,
    tipo_intervencao_global: str,
    velocidade: float,
    selected_df: pd.DataFrame,
    impacto: dict | None,
    indice_impacto: float | None,
    severidade: str,
) -> pd.DataFrame:
    """Monta uma tabela longa para exportacao do resumo do cenario."""
    rows = [
        {"grupo": "cenário", "indicador": "nome", "valor": nome_cenario},
        {"grupo": "cenário", "indicador": "descrição", "valor": descricao_cenario},
        {"grupo": "cenário", "indicador": "tipo_intervencao_predominante", "valor": tipo_intervencao_global},
        {"grupo": "parâmetro", "indicador": "velocidade_media_kmh", "valor": velocidade},
        {"grupo": "intervenção", "indicador": "trechos_aplicados", "valor": len(selected_df)},
        {"grupo": "impacto", "indicador": "indice_impacto_cenario", "valor": indice_impacto},
        {"grupo": "impacto", "indicador": "severidade", "valor": severidade},
    ]
    if impacto:
        for key, value in impacto.items():
            rows.append({"grupo": "impacto_rede", "indicador": key, "valor": value})
    return pd.DataFrame(rows)


def _to_float(value, default: float = 0.0) -> float:
    """Converte valores de metrica para float de forma tolerante."""
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def montar_registro_cenario_salvo(
    nome_cenario: str,
    descricao_cenario: str,
    tipo_intervencao_global: str,
    selected_df: pd.DataFrame,
    impacto: dict | None,
    indice_impacto: float | None,
    severidade: str,
    resumo_acesso: pd.DataFrame,
) -> dict:
    """Consolida o cenario atual em um registro comparavel."""
    acesso = resumo_acesso.iloc[0].to_dict() if resumo_acesso is not None and not resumo_acesso.empty else {}

    perda_acessibilidade = _to_float(acesso.get("perda_acessibilidade_pct"), 0.0)

    score_composto = (
        0.30 * max(0.0, _to_float((impacto or {}).get("variacao_tempo_medio_pct")))
        + 0.20 * max(0.0, _to_float((impacto or {}).get("variacao_distancia_media_pct")))
        + 0.25 * max(0.0, perda_acessibilidade)
        + 0.25 * min(100.0, max(0.0, _to_float((impacto or {}).get("nos_fora_do_maior_componente"))))
    )

    return {
        "nome_cenario": nome_cenario,
        "descricao": descricao_cenario,
        "tipo_intervencao": tipo_intervencao_global,
        "trechos_bloqueados": int(len(selected_df)),
        "vias_intervencao": "; ".join(selected_df.get("nome_via", pd.Series(dtype=str)).astype(str).unique()[:12]),
        "componentes_pos_bloqueio": (impacto or {}).get("numero_componentes_pos_bloqueio"),
        "nos_fora_maior_componente": (impacto or {}).get("nos_fora_do_maior_componente"),
        "variacao_tempo_rede_pct": (impacto or {}).get("variacao_tempo_medio_pct"),
        "variacao_distancia_rede_pct": (impacto or {}).get("variacao_distancia_media_pct"),
        "perda_acessibilidade_pct": perda_acessibilidade,
        "origens_sem_rota_pct": acesso.get("percentual_origens_sem_rota_pos_bloqueio"),
        "indice_impacto_cenario": indice_impacto,
        "severidade": severidade,
        "score_comparacao": float(score_composto),
    }


def comparar_cenarios_salvos(cenarios: list[dict]) -> pd.DataFrame:
    """Compara cenarios salvos com indicadores normalizados por maximo observado."""
    if not cenarios:
        return pd.DataFrame()
    df = pd.DataFrame(cenarios).copy()

    indicadores = {
        "variacao_tempo_rede_pct": "tempo_rede_norm",
        "variacao_distancia_rede_pct": "distancia_rede_norm",
        "perda_acessibilidade_pct": "acessibilidade_norm",
        "nos_fora_maior_componente": "conectividade_norm",
    }
    for col, col_norm in indicadores.items():
        valores = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0).clip(lower=0)
        maximo = float(valores.max())
        df[col_norm] = (100 * valores / maximo) if maximo > 0 else 0.0

    df["score_comparacao"] = (
        0.30 * df["tempo_rede_norm"]
        + 0.20 * df["distancia_rede_norm"]
        + 0.25 * df["acessibilidade_norm"]
        + 0.25 * df["conectividade_norm"]
    )
    df = df.sort_values("score_comparacao", ascending=True).reset_index(drop=True)
    df["posicao"] = range(1, len(df) + 1)
    df["melhor_cenario"] = df["posicao"] == 1
    return df


def justificar_melhor_cenario(comparacao: pd.DataFrame) -> str:
    """Gera justificativa textual para o melhor cenario."""
    if comparacao.empty:
        return "Nenhum cenário foi salvo para comparação."
    melhor = comparacao.iloc[0]
    return (
        f"O cenário recomendado é '{melhor['nome_cenario']}' porque apresenta o menor score composto normalizado "
        f"de impacto ({melhor['score_comparacao']:.2f}). A escolha prioriza menor aumento de tempo e "
        f"distância, menor perda de acessibilidade aos serviços essenciais, menor fragmentação da rede "
        f"e menor perda de conectividade em relação aos demais cenários salvos. Como se trata de análise macroscópica, a recomendação deve ser "
        f"interpretada como apoio ao planejamento e não como previsão operacional exata."
    )


def _pdf_text_page(pdf: PdfPages, titulo: str, linhas: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.94, titulo, fontsize=16, weight="bold", va="top")
    y = 0.89
    for linha in linhas:
        for parte in textwrap.wrap(str(linha), width=92):
            fig.text(0.08, y, parte, fontsize=10, va="top")
            y -= 0.024
            if y < 0.08:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("white")
                y = 0.94
        y -= 0.012
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def gerar_relatorio_cenarios_pdf(comparacao: pd.DataFrame) -> bytes:
    """Gera PDF comparativo com descritivo dos cenarios e recomendacao."""
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        justificativa = justificar_melhor_cenario(comparacao)
        _pdf_text_page(
            pdf,
            "Relatório comparativo de cenários",
            [
                "Projeto: Resiliência viária urbana de Muriaé/MG.",
                justificativa,
                "Critério de escolha: menor score composto normalizado, combinando tempo, distância, acessibilidade e conectividade.",
            ],
        )

        tabela = comparacao[
            [
                "posicao",
                "nome_cenario",
                "score_comparacao",
                "variacao_tempo_rede_pct",
                "variacao_distancia_rede_pct",
                "perda_acessibilidade_pct",
                "nos_fora_maior_componente",
                "tempo_rede_norm",
                "distancia_rede_norm",
                "acessibilidade_norm",
                "conectividade_norm",
                "severidade",
            ]
        ].copy()
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.set_title("Tabela comparativa dos cenários", fontsize=14, weight="bold", pad=18)
        tabela_fmt = tabela.fillna("N/A")
        table = ax.table(
            cellText=tabela_fmt.values,
            colLabels=tabela_fmt.columns,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.4)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for row in comparacao.itertuples(index=False):
            linhas = [
                f"Descrição: {row.descricao}",
                f"Tipo predominante: {row.tipo_intervencao}",
                f"Trechos bloqueados: {row.trechos_bloqueados}",
                f"Vias/intervenções: {row.vias_intervencao or 'não informado'}",
                f"Variação do tempo médio da rede: {format_metric(row.variacao_tempo_rede_pct, '%')}",
                f"Variação da distância média da rede: {format_metric(row.variacao_distancia_rede_pct, '%')}",
                f"Nós fora do maior componente: {format_metric(row.nos_fora_maior_componente)}",
                f"Perda de acessibilidade: {format_metric(row.perda_acessibilidade_pct, '%')}",
                f"Tempo normalizado: {format_metric(row.tempo_rede_norm)}",
                f"Distância normalizada: {format_metric(row.distancia_rede_norm)}",
                f"Acessibilidade normalizada: {format_metric(row.acessibilidade_norm)}",
                f"Conectividade normalizada: {format_metric(row.conectividade_norm)}",
                f"Severidade: {row.severidade}",
                f"Score comparativo normalizado: {format_metric(row.score_comparacao)}",
            ]
            _pdf_text_page(pdf, f"Cenário {row.posicao}: {row.nome_cenario}", linhas)
    buffer.seek(0)
    return buffer.getvalue()


def main_dashboard() -> None:
    inicializar_estado()

    st.title("Dashboard de bloqueios e acessibilidade viária")
    st.caption("Muriaé/MG - rede viária do OpenStreetMap via OSMnx")

    velocidade = float(st.session_state["velocidade_media_kmh"])
    amostra = int(st.session_state["amostra_nos_caminhos"])
    mostrar_sentidos = bool(st.session_state["mostrar_sentidos"])
    zoom_minimo_setas = int(st.session_state["zoom_minimo_setas"])

    with st.sidebar:
        st.header("Visão")
        aba_dashboard = st.radio(
            "Aba do dashboard",
            ["Operação do cenário"],
            index=0,
        )
        st.divider()

        st.header("Cenário")
        nome_cenario = st.text_input("Nome do cenário", value="Cenário de intervenção viária")
        descricao_cenario = st.text_area(
            "Descrição",
            value="Simulação de obra/bloqueio e seus efeitos sobre acessibilidade e sistema viário.",
            height=90,
        )
        tipo_intervencao_global = st.selectbox(
            "Tipo predominante",
            options=[
                "bloqueio total",
                "bloqueio parcial",
                "redução de capacidade",
                "inversão temporária de sentido",
                "operação especial",
            ],
        )

        st.divider()
        st.header("Etapas obrigatórias")
        etapas_disponiveis = ["1. Validação da rede"]
        if st.session_state["etapa_correcao_ok"]:
            etapas_disponiveis.append("2. Intervenções")
        if st.session_state["etapa_bloqueio_ok"]:
            etapas_disponiveis.append("3. Análise da rede")
        if st.session_state.get("etapa_atual") not in etapas_disponiveis:
            st.session_state["etapa_atual"] = etapas_disponiveis[-1]
        etapa_atual = st.radio(
            "Tópico ativo",
            etapas_disponiveis,
            index=etapas_disponiveis.index(st.session_state["etapa_atual"]),
            key=f"etapa_radio_{st.session_state['etapa_widget_version']}",
        )
        st.session_state["etapa_atual"] = etapa_atual

        st.divider()
        if st.button("Reiniciar estudo", use_container_width=True):
            for chave in [
                "arestas_bloqueadas",
                "arestas_bloqueio_pendentes",
                "bloqueios_df",
                "bloqueios_pendentes_df",
                "trecho_correcao",
                "ultimo_clique_bloqueio_pendente",
                "ultimo_clique_validacao",
                "etapa_atual",
                "etapa_widget_version",
            ]:
                st.session_state.pop(chave, None)
            for chave in ["etapa_bloqueio_ok", "etapa_analise_ok", "etapa_correcao_ok"]:
                st.session_state[chave] = False
            st.rerun()

    with st.spinner("Carregando rede viária..."):
        _, G_direcionado_base = carregar_rede(velocidade)
        correcoes_sentido_df = carregar_correcoes_sentido(CORRECOES_SENTIDO_PATH)
        G_direcionado = aplicar_correcoes_sentido(G_direcionado_base, CORRECOES_SENTIDO_PATH)
        G = graph_to_undirected_largest_component(G_direcionado)
        G = add_travel_time(G, velocidade)
        metricas_base = calcular_metricas_rede(G, sample_size=amostra, seed=RANDOM_SEED)
        _, edges_gdf = gdfs_rede(G)
        directed_edges_gdf = (
            gdf_arestas_direcionadas(G_direcionado)
            if mostrar_sentidos
            else gpd.GeoDataFrame(geometry=[], crs=G.graph.get("crs"))
        )
        pontos_essenciais_padrao = pd.DataFrame()
        pontos_essenciais_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        try:
            pontos_essenciais_padrao = normalizar_pontos_essenciais_df(carregar_pontos_essenciais_padrao())
            if not pontos_essenciais_padrao.empty:
                pontos_essenciais_gdf = associar_pontos_a_nos(G, pontos_essenciais_padrao)
        except Exception:
            pontos_essenciais_padrao = pd.DataFrame()
            pontos_essenciais_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    if aba_dashboard == "Análise para Gestores":
        renderizar_aba_gestores(
            output_dir=Path("resultados_resiliencia_muriae"),
            G=G,
            edges_gdf=edges_gdf,
        )
        return

    selected_df = bloqueio_edge_records_to_df(
        G,
        st.session_state["arestas_bloqueadas"],
        previous_df=st.session_state.get("bloqueios_df"),
    )
    st.session_state["bloqueios_df"] = selected_df
    bloqueios_gdf = edges_df_to_gdf(G, selected_df)

    pendentes_df = bloqueio_edge_records_to_df(
        G,
        st.session_state["arestas_bloqueio_pendentes"],
        previous_df=st.session_state.get("bloqueios_pendentes_df"),
    )
    st.session_state["bloqueios_pendentes_df"] = pendentes_df
    bloqueios_pendentes_gdf = edges_df_to_gdf(G, pendentes_df)

    validacao_df = edge_records_to_df(
        G,
        [st.session_state["trecho_correcao"]] if st.session_state.get("trecho_correcao") else [],
    )
    validacao_gdf = edges_df_to_gdf(G, validacao_df)
    desvios_df, desvios_gdf = calcular_desvios_locais_bloqueios(G, selected_df)

    impacto = None
    indice_impacto = None
    severidade = "não avaliado"

    if not selected_df.empty:
        try:
            G_blocked = remover_arestas(G, selected_df)
            impacto = metricas_pos_bloqueio(
                G_blocked,
                metricas_base,
                sample_size=amostra,
                seed=RANDOM_SEED,
            )
        except Exception:
            impacto = None

    mapa = criar_mapa_dashboard(
        G,
        edges_gdf,
        directed_edges_gdf,
        mostrar_sentidos,
        validacao_gdf,
        bloqueios_pendentes_gdf,
        bloqueios_gdf,
        desvios_gdf,
        pontos_essenciais_gdf,
        zoom_minimo_setas=zoom_minimo_setas,
    )

    col_map, col_panel = st.columns([2.2, 1], gap="large")
    with col_map:
        map_result = st_folium(
            mapa,
            height=720,
            use_container_width=True,
            returned_objects=["last_clicked"],
        )
        clicked = map_result.get("last_clicked") if map_result else None
        if clicked:
            st.session_state["ultimo_clique"] = clicked
            if etapa_atual == "1. Validação da rede":
                clique_token = f"{clicked['lat']:.8f},{clicked['lng']:.8f}"
                if clique_token != st.session_state.get("ultimo_clique_validacao"):
                    st.session_state["trecho_correcao"] = aresta_mais_proxima_do_clique(
                        G,
                        clicked["lat"],
                        clicked["lng"],
                    )
                    st.session_state["ultimo_clique_validacao"] = clique_token
                    st.rerun()
            elif etapa_atual == "2. Intervenções":
                clique_token = f"{clicked['lat']:.8f},{clicked['lng']:.8f}"
                if clique_token != st.session_state.get("ultimo_clique_bloqueio_pendente"):
                    edge_id = aresta_mais_proxima_do_clique(G, clicked["lat"], clicked["lng"])
                    if (
                        edge_id not in st.session_state["arestas_bloqueio_pendentes"]
                        and edge_id not in st.session_state["arestas_bloqueadas"]
                    ):
                        st.session_state["arestas_bloqueio_pendentes"].append(edge_id)
                    st.session_state["ultimo_clique_bloqueio_pendente"] = clique_token
                    st.session_state["etapa_bloqueio_ok"] = False
                    st.session_state["etapa_analise_ok"] = False
                    st.rerun()

    with col_panel:
        st.subheader(etapa_atual)
        st.markdown("**Parâmetros da etapa**")
        if etapa_atual == "1. Validação da rede":
            st.session_state["mostrar_sentidos"] = st.checkbox(
                "Mostrar sentido real das vias",
                value=bool(st.session_state["mostrar_sentidos"]),
                help="Ative para conferir setas e validar sentidos antes das intervenções.",
            )
            st.session_state["zoom_minimo_setas"] = st.slider(
                "Zoom mínimo para setas e rótulos",
                min_value=13,
                max_value=19,
                value=int(st.session_state["zoom_minimo_setas"]),
                step=1,
            )
        elif etapa_atual == "2. Intervenções":
            st.session_state["zoom_minimo_setas"] = st.slider(
                "Zoom mínimo para rótulos u/v",
                min_value=13,
                max_value=19,
                value=int(st.session_state["zoom_minimo_setas"]),
                step=1,
            )
        elif etapa_atual == "3. Análise da rede":
            st.session_state["velocidade_media_kmh"] = st.number_input(
                "Velocidade média assumida (km/h)",
                min_value=5.0,
                max_value=100.0,
                value=float(st.session_state["velocidade_media_kmh"]),
                step=5.0,
            )
            st.session_state["amostra_nos_caminhos"] = st.slider(
                "Amostra de nós para caminhos médios",
                min_value=30,
                max_value=300,
                value=int(st.session_state["amostra_nos_caminhos"]),
                step=10,
            )
        st.divider()
        ultimo_clique = st.session_state.get("ultimo_clique")
        if ultimo_clique:
            st.caption(f"Último clique: `{ultimo_clique['lat']:.6f}, {ultimo_clique['lng']:.6f}`")
        else:
            st.info("Clique no mapa para selecionar o elemento da etapa ativa.")

        if etapa_atual == "1. Validação da rede":
            st.caption("Clique no mapa para selecionar o trecho em amarelo e visualizar u/v.")
        elif etapa_atual == "2. Intervenções":
            st.caption("Clique no mapa para pré-selecionar trechos em amarelo.")
        if etapa_atual == "1. Validação da rede":
            trecho = st.session_state.get("trecho_correcao")
            st.caption("O trecho selecionado fica amarelo. Aproxime o zoom para visualizar u e v nas extremidades.")
            if mostrar_sentidos:
                st.caption("A camada de sentido real está disponível no controle do mapa.")
            else:
                st.warning("Ative 'Mostrar sentido real das vias' nos parâmetros da etapa para conferir as setas antes de corrigir.")
            if trecho:
                trecho_df = edge_records_to_df(G, [trecho])
                if not trecho_df.empty:
                    trecho_corrigir = trecho_df.iloc[0]
                    st.caption(
                        f"Trecho selecionado: {trecho_corrigir['nome_via']} | "
                        f"u={trecho_corrigir['u']} → v={trecho_corrigir['v']}"
                    )
                    acao_label = st.selectbox("Correção", options=list(ACOES_CORRECAO.keys()))
                    observacao = st.text_input("Observação da correção", value="")
                    if st.button("Salvar correção de sentido", use_container_width=True):
                        salvar_correcao_sentido(
                            CORRECOES_SENTIDO_PATH,
                            trecho_corrigir["u"],
                            trecho_corrigir["v"],
                            trecho_corrigir["key"],
                            ACOES_CORRECAO[acao_label],
                            nome_via=str(trecho_corrigir["nome_via"]),
                            observacao=observacao,
                        )
                        st.cache_data.clear()
                        st.success("Correção salva. O mapa será recarregado.")
                        st.rerun()
                    if st.button("Limpar trecho selecionado", use_container_width=True):
                        st.session_state["trecho_correcao"] = None
                        st.session_state["ultimo_clique_validacao"] = None
                        st.rerun()
            if not correcoes_sentido_df.empty:
                with st.expander("Correções salvas"):
                    exibir_tabela(correcoes_sentido_df)
            if st.button("Concluir validação e liberar intervenções", type="primary", use_container_width=True):
                st.session_state["etapa_correcao_ok"] = True
                st.session_state["etapa_atual"] = "2. Intervenções"
                st.session_state["etapa_widget_version"] += 1
                st.rerun()

        elif etapa_atual == "2. Intervenções":
            st.metric("Trechos bloqueados", len(st.session_state["arestas_bloqueadas"]))
            st.metric("Trechos pré-selecionados", len(st.session_state["arestas_bloqueio_pendentes"]))
            if not pendentes_df.empty:
                st.caption("Pré-seleção em amarelo. Ajuste o sentido antes de aplicar.")
                edited_pendentes_df = st.data_editor(
                    pendentes_df[
                        [
                            "ordem",
                            "nome_via",
                            "comprimento_m",
                            "tempo_min",
                            "bloqueio_sentido",
                            "tipo_intervencao",
                            "capacidade_remanescente_pct",
                            "u",
                            "v",
                            "key",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                    key="bloqueios_pendentes_editor",
                    column_config={
                        "ordem": st.column_config.NumberColumn("ORDEM"),
                        "nome_via": st.column_config.TextColumn("NOME VIA"),
                        "comprimento_m": st.column_config.NumberColumn("COMPRIMENTO (m)"),
                        "tempo_min": st.column_config.NumberColumn("TEMPO (min)"),
                        "bloqueio_sentido": st.column_config.SelectboxColumn(
                            "SENTIDO A BLOQUEAR",
                            options=["ambos", "u_v", "v_u"],
                            help="ambos bloqueia a pista inteira; u_v ou v_u bloqueia somente um sentido.",
                        ),
                        "tipo_intervencao": st.column_config.SelectboxColumn(
                            "TIPO",
                            options=[
                                "bloqueio total",
                                "bloqueio parcial",
                                "redução de capacidade",
                                "inversão temporária de sentido",
                                "operação especial",
                            ],
                        ),
                        "capacidade_remanescente_pct": st.column_config.NumberColumn(
                            "CAPACIDADE REMANESCENTE (%)",
                            min_value=0,
                            max_value=100,
                            step=5,
                            help="0 representa bloqueio total; valores maiores representam operação parcial.",
                        ),
                        "u": None,
                        "v": None,
                        "key": None,
                    },
                )
                st.session_state["bloqueios_pendentes_df"] = edited_pendentes_df
                if st.button("Aplicar trechos pré-selecionados", type="primary", use_container_width=True):
                    bloqueios_atuais = st.session_state.get("bloqueios_df", selected_df)
                    combinado = pd.concat([bloqueios_atuais, edited_pendentes_df], ignore_index=True)
                    combinado = combinado.drop_duplicates(subset=["u", "v", "key"], keep="last")
                    combinado["ordem"] = range(1, len(combinado) + 1)
                    st.session_state["arestas_bloqueadas"] = [
                        (int(row.u), int(row.v), int(row.key))
                        for row in combinado.itertuples(index=False)
                    ]
                    st.session_state["bloqueios_df"] = combinado
                    st.session_state["arestas_bloqueio_pendentes"] = []
                    st.session_state["bloqueios_pendentes_df"] = pd.DataFrame()
                    st.session_state["ultimo_clique_bloqueio_pendente"] = None
                    st.session_state["etapa_bloqueio_ok"] = False
                    st.session_state["etapa_analise_ok"] = False
                    st.rerun()
                if st.button("Limpar pré-seleção", use_container_width=True):
                    st.session_state["arestas_bloqueio_pendentes"] = []
                    st.session_state["bloqueios_pendentes_df"] = pd.DataFrame()
                    st.session_state["ultimo_clique_bloqueio_pendente"] = None
                    st.rerun()
            if not selected_df.empty:
                st.caption("Bloqueios aplicados em vermelho.")
                edited_bloqueios_df = st.data_editor(
                    selected_df[
                        [
                            "ordem",
                            "nome_via",
                            "comprimento_m",
                            "tempo_min",
                            "bloqueio_sentido",
                            "tipo_intervencao",
                            "capacidade_remanescente_pct",
                            "u",
                            "v",
                            "key",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                    key="bloqueios_editor",
                    column_config={
                        "ordem": st.column_config.NumberColumn("ORDEM"),
                        "nome_via": st.column_config.TextColumn("NOME VIA"),
                        "comprimento_m": st.column_config.NumberColumn("COMPRIMENTO (m)"),
                        "tempo_min": st.column_config.NumberColumn("TEMPO (min)"),
                        "bloqueio_sentido": st.column_config.SelectboxColumn(
                            "SENTIDO BLOQUEADO",
                            options=["ambos", "u_v", "v_u"],
                            help="ambos bloqueia a pista inteira; u_v ou v_u bloqueia somente um sentido.",
                        ),
                        "tipo_intervencao": st.column_config.SelectboxColumn(
                            "TIPO",
                            options=[
                                "bloqueio total",
                                "bloqueio parcial",
                                "redução de capacidade",
                                "inversão temporária de sentido",
                                "operação especial",
                            ],
                        ),
                        "capacidade_remanescente_pct": st.column_config.NumberColumn(
                            "CAPACIDADE REMANESCENTE (%)",
                            min_value=0,
                            max_value=100,
                            step=5,
                        ),
                        "u": None,
                        "v": None,
                        "key": None,
                    },
                )
                st.session_state["bloqueios_df"] = edited_bloqueios_df
            if st.button("Limpar bloqueios", use_container_width=True):
                st.session_state["arestas_bloqueadas"] = []
                st.session_state["arestas_bloqueio_pendentes"] = []
                st.session_state["bloqueios_df"] = pd.DataFrame()
                st.session_state["bloqueios_pendentes_df"] = pd.DataFrame()
                st.session_state["ultimo_clique_bloqueio_pendente"] = None
                st.session_state["etapa_bloqueio_ok"] = False
                st.session_state["etapa_analise_ok"] = False
                st.rerun()
            if st.button(
                "Concluir intervenções e liberar análise",
                type="primary",
                use_container_width=True,
                disabled=not pendentes_df.empty,
            ):
                st.session_state["etapa_bloqueio_ok"] = True
                st.session_state["etapa_atual"] = "3. Análise da rede"
                st.session_state["etapa_widget_version"] += 1
                st.rerun()

        elif etapa_atual == "3. Análise da rede":
            if selected_df.empty:
                st.warning("Aplique ao menos um trecho de intervenção para calcular o impacto.")
            elif impacto:
                st.success("Indicadores de impacto da rede calculados para os bloqueios aplicados.")
                st.write(
                    f"Componentes após bloqueio: **{impacto['numero_componentes_pos_bloqueio']}**"
                )
                st.write(
                    "Nós fora do maior componente: "
                    f"**{impacto['nos_fora_do_maior_componente']}**"
                )
            if st.button(
                "Concluir análise do cenário",
                type="primary",
                use_container_width=True,
                disabled=impacto is None,
            ):
                st.session_state["etapa_analise_ok"] = True
                st.session_state["etapa_widget_version"] += 1
                st.rerun()

    st.divider()

    base_cols = st.columns(4)
    base_cols[0].metric("Nós", f"{metricas_base['numero_nos']}")
    base_cols[1].metric("Arestas", f"{metricas_base['numero_arestas']}")
    base_cols[2].metric("Distância média", format_metric(metricas_base["distancia_media_m_amostral"] / 1000, " km"))
    base_cols[3].metric("Tempo médio", format_metric(metricas_base["tempo_medio_min_amostral"], " min"))

    if impacto:
        st.subheader("Painel Antes x Depois")
        antes_depois = pd.DataFrame(
            [
                {
                    "indicador": "Distância média amostral da rede (km)",
                    "antes": metricas_base["distancia_media_m_amostral"] / 1000,
                    "depois": None,
                    "variacao_pct": (impacto or {}).get("variacao_distancia_media_pct"),
                },
                {
                    "indicador": "Tempo médio amostral da rede (min)",
                    "antes": metricas_base["tempo_medio_min_amostral"],
                    "depois": None,
                    "variacao_pct": (impacto or {}).get("variacao_tempo_medio_pct"),
                },
                {
                    "indicador": "Trechos de intervenção aplicados",
                    "antes": 0,
                    "depois": len(selected_df),
                    "variacao_pct": None,
                },
                {
                    "indicador": "Nós fora do maior componente",
                    "antes": 0,
                    "depois": (impacto or {}).get("nos_fora_do_maior_componente"),
                    "variacao_pct": None,
                },
            ]
        )
        exibir_tabela(antes_depois)

    if impacto:
        st.subheader("Impacto estrutural dos bloqueios")
        impact_cols = st.columns(4)
        impact_cols[0].metric("Componentes após bloqueio", impacto["numero_componentes_pos_bloqueio"])
        impact_cols[1].metric("Nós fora do maior componente", impacto["nos_fora_do_maior_componente"])
        impact_cols[2].metric("Variação distância média", format_metric(impacto["variacao_distancia_media_pct"], "%"))
        impact_cols[3].metric("Variação tempo médio", format_metric(impacto["variacao_tempo_medio_pct"], "%"))

    if not desvios_df.empty:
        st.subheader("Desvios locais sugeridos")
        desvios_tabela = desvios_df[
            [
                "vias_bloqueadas_relacionadas",
                "status",
                "distancia_desvio_m",
                "tempo_desvio_min",
            ]
        ].copy()
        exibir_tabela(desvios_tabela)
        st.download_button(
            "Baixar desvios locais em CSV",
            data=desvios_df.to_csv(index=False).encode("utf-8"),
            file_name="desvios_locais_bloqueios.csv",
            mime="text/csv",
        )

    resumo_acesso = pd.DataFrame()
    comparacao_acesso = pd.DataFrame()
    st.subheader("Acessibilidade e impacto operacional")
    st.caption(
        "Análise macroscópica/preliminar. Tempos, capacidades e caminhos dependem dos dados do OpenStreetMap "
        "e das hipóteses de velocidade; os indicadores apoiam comparação de cenários."
    )
    caminho_pontos = caminho_pontos_essenciais_padrao()
    pontos_para_analise = pontos_essenciais_padrao.copy()
    if caminho_pontos is not None:
        st.caption(f"CSV de pontos essenciais carregado automaticamente: `{caminho_pontos}`")

    if pontos_para_analise.empty:
        caminhos_txt = ", ".join(str(caminho) for caminho in PONTOS_ESSENCIAIS_PATHS)
        st.info(f"CSV de pontos essenciais não encontrado. Caminhos procurados: {caminhos_txt}.")
    else:
        tipos_servico = sorted(pontos_para_analise["tipo"].dropna().astype(str).unique())
        tipo_servico = st.selectbox("Tipo de serviço essencial", options=["todos"] + tipos_servico)
        tipos_destino = None if tipo_servico == "todos" else [tipo_servico]
        modo_origem = st.radio(
            "Origem para análise localizada",
            options=["Nenhuma", "Selecionar ponto do CSV", "Informar coordenada ou endereço"],
            horizontal=True,
        )
        origem_usuario = None
        if modo_origem == "Selecionar ponto do CSV":
            pontos_opcoes = pontos_para_analise.copy()
            pontos_opcoes["label_origem"] = (
                pontos_opcoes["nome"].astype(str)
                + " ("
                + pontos_opcoes["tipo"].astype(str)
                + ")"
            )
            label_origem = st.selectbox(
                "Ponto de origem",
                options=pontos_opcoes["label_origem"].tolist(),
            )
            row_origem = pontos_opcoes[pontos_opcoes["label_origem"] == label_origem].iloc[0]
            origem_usuario = {
                "id": str(row_origem["id_ponto"]),
                "nome": str(row_origem["nome"]),
                "lat": float(row_origem["latitude"]),
                "lng": float(row_origem["longitude"]),
            }
        elif modo_origem == "Informar coordenada ou endereço":
            origem_texto_usuario = st.text_input(
                "Origem",
                placeholder="-21.130400, -42.366800 ou endereço em Muriaé",
            )
            if origem_texto_usuario.strip():
                try:
                    origem_usuario = origem_por_via_ou_endereco(G, origem_texto_usuario)
                    if origem_usuario.get("modo") == "via":
                        st.caption(
                            "Origem interpretada como via: "
                            f"{origem_usuario['trechos_encontrados']} trechos somados, "
                            f"{format_metric(origem_usuario['comprimento_total_m'], ' m')}. "
                            "A coordenada usada é o ponto médio desses trechos."
                        )
                except Exception as exc:
                    st.warning(f"Não foi possível localizar a origem informada: {exc}")

        try:
            pontos_com_nos = associar_pontos_a_nos(G, pontos_para_analise)
            G_acessibilidade_pos = remover_arestas(G, selected_df) if not selected_df.empty else G
            st.markdown("**Acessibilidade entre pontos essenciais**")
            matriz_base = calcular_matriz_acessibilidade(G, pontos_com_nos, tipos_destino=tipos_destino)
            matriz_pos = calcular_matriz_acessibilidade(
                G_acessibilidade_pos,
                pontos_com_nos,
                tipos_destino=tipos_destino,
            )
            acesso_base = resumir_melhor_acesso_por_origem(matriz_base)
            acesso_pos = resumir_melhor_acesso_por_origem(matriz_pos)
            comparacao_acesso = comparar_acessibilidade(acesso_base, acesso_pos, nome_cenario)
            resumo_acesso = resumir_comparacao_acessibilidade(comparacao_acesso)

            if not resumo_acesso.empty:
                row_acesso = resumo_acesso.iloc[0]
                acesso_cols = st.columns(4)
                acesso_cols[0].metric(
                    "Tempo médio antes",
                    format_metric(row_acesso["tempo_medio_essenciais_base_min"], " min"),
                )
                acesso_cols[1].metric(
                    "Tempo médio depois",
                    format_metric(row_acesso["tempo_medio_essenciais_pos_bloqueio_min"], " min"),
                )
                acesso_cols[2].metric(
                    "Origens afetadas",
                    format_metric(row_acesso["percentual_origens_sem_rota_pos_bloqueio"], "%"),
                )
                acesso_cols[3].metric(
                    "Perda acessibilidade",
                    format_metric(row_acesso["perda_acessibilidade_pct"], "%"),
                )

            if not comparacao_acesso.empty:
                tabela_acesso = comparacao_acesso[
                    [
                        "nome_origem",
                        "tipo_origem",
                        "tipo_destino",
                        "status_pos_bloqueio",
                        "tempo_min_base",
                        "tempo_min_pos_bloqueio",
                        "variacao_tempo_pct",
                        "distancia_m_base",
                        "distancia_m_pos_bloqueio",
                        "perdeu_acesso",
                    ]
                ].sort_values(["perdeu_acesso", "variacao_tempo_pct"], ascending=False)
                tabela_acesso = tabela_acesso.rename(
                    columns={
                        "nome_origem": "ponto_avaliado",
                        "tipo_origem": "tipo_ponto",
                        "tipo_destino": "servico_destino",
                        "status_pos_bloqueio": "status_com_bloqueio",
                    }
                )
                exibir_tabela(tabela_acesso)

                st.download_button(
                    "Baixar acessibilidade dos pontos em CSV",
                    data=comparacao_acesso.to_csv(index=False).encode("utf-8"),
                    file_name="acessibilidade_pontos_bloqueios.csv",
                    mime="text/csv",
                )

            if origem_usuario is not None:
                st.markdown("**Acessibilidade a partir da origem selecionada**")
                pontos_destino_mapa = pontos_para_analise.copy()
                if tipos_destino:
                    pontos_destino_mapa = pontos_destino_mapa[
                        pontos_destino_mapa["tipo"].isin(tipos_destino)
                    ].copy()
                if not pontos_destino_mapa.empty:
                    pontos_destino_mapa["label_ponto_essencial"] = (
                        pontos_destino_mapa["nome"].astype(str)
                        + " ("
                        + pontos_destino_mapa["tipo"].astype(str)
                        + ") - "
                        + pontos_destino_mapa["id_ponto"].astype(str)
                    )
                    label_ponto_essencial = st.selectbox(
                        "Ponto essencial para visualizar no mapa",
                        options=pontos_destino_mapa["label_ponto_essencial"].tolist(),
                    )
                    ponto_essencial_mapa = pontos_destino_mapa[
                        pontos_destino_mapa["label_ponto_essencial"] == label_ponto_essencial
                    ].iloc[0]
                    rota_otima_info, rota_otima_gdf = calcular_rota_otima_origem_ponto(
                        G_acessibilidade_pos,
                        origem_usuario,
                        ponto_essencial_mapa,
                        peso="length",
                    )
                    mapa_origem_destino = criar_mapa_origem_ponto_essencial(
                        origem_usuario,
                        ponto_essencial_mapa,
                        rota_otima_gdf,
                    )
                    st_folium(
                        mapa_origem_destino,
                        height=360,
                        use_container_width=True,
                        returned_objects=[],
                    )
                    if rota_otima_info:
                        rota_cols = st.columns(3)
                        rota_cols[0].metric(
                            "Distância da rota",
                            format_metric(rota_otima_info["distancia_m"] / 1000, " km"),
                        )
                        rota_cols[1].metric(
                            "Tempo da rota",
                            format_metric(rota_otima_info["tempo_min"], " min"),
                        )
                        rota_cols[2].metric(
                            "Nós da rota",
                            f"{rota_otima_info['numero_nos_rota']}",
                        )
                    else:
                        st.warning("Não há rota conectada entre a origem e o ponto essencial com os bloqueios aplicados.")
                origem_no = nearest_node_from_latlon(
                    G,
                    float(origem_usuario["lat"]),
                    float(origem_usuario["lng"]),
                )
                acesso_origem_base = calcular_acesso_origem_servicos(
                    G,
                    origem_no,
                    pontos_com_nos,
                    tipos_destino=tipos_destino,
                    id_origem=str(origem_usuario["id"]),
                    nome_origem=str(origem_usuario["nome"]),
                )
                acesso_origem_pos = calcular_acesso_origem_servicos(
                    G_acessibilidade_pos,
                    origem_no,
                    pontos_com_nos,
                    tipos_destino=tipos_destino,
                    id_origem=str(origem_usuario["id"]),
                    nome_origem=str(origem_usuario["nome"]),
                )
                comparacao_origem = comparar_acesso_estabelecimentos(
                    acesso_origem_base,
                    acesso_origem_pos,
                    f"{nome_cenario}_origem_usuario",
                )
                resumo_origem = resumir_comparacao_acessibilidade(comparacao_origem)
                if not resumo_origem.empty:
                    row_origem_resumo = resumo_origem.iloc[0]
                    origem_cols = st.columns(4)
                    origem_cols[0].metric(
                        "Tempo médio antes",
                        format_metric(row_origem_resumo["tempo_medio_essenciais_base_min"], " min"),
                    )
                    origem_cols[1].metric(
                        "Tempo médio depois",
                        format_metric(row_origem_resumo["tempo_medio_essenciais_pos_bloqueio_min"], " min"),
                    )
                    origem_cols[2].metric(
                        "Serviços sem rota",
                        format_metric(row_origem_resumo["percentual_origens_sem_rota_pos_bloqueio"], "%"),
                    )
                    origem_cols[3].metric(
                        "Perda acessibilidade",
                        format_metric(row_origem_resumo["perda_acessibilidade_pct"], "%"),
                    )
                if not comparacao_origem.empty:
                    tabela_origem = comparacao_origem[
                        [
                            "nome_destino",
                            "tipo_destino",
                            "status_pos_bloqueio",
                            "tempo_min_base",
                            "tempo_min_pos_bloqueio",
                            "variacao_tempo_pct",
                            "distancia_m_base",
                            "distancia_m_pos_bloqueio",
                            "perdeu_acesso",
                        ]
                    ].sort_values(["perdeu_acesso", "variacao_tempo_pct"], ascending=False)
                    tabela_origem = tabela_origem.rename(
                        columns={
                            "nome_destino": "servico",
                            "tipo_destino": "tipo",
                            "status_pos_bloqueio": "status_com_bloqueio",
                        }
                    )
                    exibir_tabela(tabela_origem)
                    st.download_button(
                        "Baixar acessibilidade da origem em CSV",
                        data=comparacao_origem.to_csv(index=False).encode("utf-8"),
                        file_name="acessibilidade_origem_usuario.csv",
                        mime="text/csv",
                    )

            if impacto:
                impacto_operacional_df = pd.DataFrame(
                    [
                        {
                            "cenario": nome_cenario,
                            "variacao_tempo_medio_pct": impacto.get("variacao_tempo_medio_pct"),
                            "variacao_distancia_media_pct": impacto.get("variacao_distancia_media_pct"),
                            "perda_acessibilidade_pct": (
                                resumo_acesso.iloc[0]["perda_acessibilidade_pct"]
                                if not resumo_acesso.empty
                                else None
                            ),
                            "numero_componentes_pos_bloqueio": impacto.get("numero_componentes_pos_bloqueio"),
                            "nos_fora_do_maior_componente": impacto.get("nos_fora_do_maior_componente"),
                        }
                    ]
                )
                impacto_operacional_df = calcular_indice_impacto_operacional(impacto_operacional_df)
                exibir_tabela(impacto_operacional_df)
        except Exception as exc:
            st.warning(f"Não foi possível calcular acessibilidade neste cenário: {exc}")

    perda_acessibilidade_indice = (
        resumo_acesso.iloc[0]["perda_acessibilidade_pct"] if not resumo_acesso.empty else None
    )
    if impacto:
        indice_impacto, severidade = calcular_indice_impacto_cenario(
            impacto,
            perda_acessibilidade_pct=perda_acessibilidade_indice,
        )
        impact_summary_cols = st.columns(2)
        impact_summary_cols[0].metric("Índice de impacto do cenário", format_metric(indice_impacto))
        impact_summary_cols[1].metric("Severidade", severidade)
        st.caption(
            "O índice combina variações médias da rede, perda de acessibilidade, perda de conectividade "
            "e fragmentação da rede. Use-o para comparar cenários, não como unidade física."
        )

    if RANKING_OPERACIONAL_PATH.exists():
        with st.expander("Ranking de impacto operacional exportado"):
            ranking_operacional = pd.read_csv(RANKING_OPERACIONAL_PATH)
            exibir_tabela(ranking_operacional)

    st.subheader("Resumo científico do cenário")
    resumo_cenario = montar_resumo_cenario(
        nome_cenario=nome_cenario,
        descricao_cenario=descricao_cenario,
        tipo_intervencao_global=tipo_intervencao_global,
        velocidade=velocidade,
        selected_df=selected_df,
        impacto=impacto,
        indice_impacto=indice_impacto,
        severidade=severidade,
    )
    cenario_cols = st.columns(4)
    cenario_cols[0].metric("Cenário", nome_cenario)
    cenario_cols[1].metric("Intervenções", len(selected_df))
    cenario_cols[2].metric("Índice", format_metric(indice_impacto))
    cenario_cols[3].metric("Severidade", severidade)
    with st.expander("Ver resumo tabular do cenário"):
        exibir_tabela(resumo_cenario)
    export_cols = st.columns(2)
    export_cols[0].download_button(
        "Baixar resumo do cenário em CSV",
        data=resumo_cenario.to_csv(index=False).encode("utf-8"),
        file_name="resumo_cenario_intervencao.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if not selected_df.empty:
        export_cols[1].download_button(
            "Baixar intervenções aplicadas em CSV",
            data=selected_df.to_csv(index=False).encode("utf-8"),
            file_name="intervencoes_aplicadas.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.subheader("Comparação de cenários")
    st.caption(
        "Salve cada estudo concluído. Depois de cadastrar todos os cenários, compare os resultados "
        "e baixe um relatório em PDF com a recomendação. O score comparativo normaliza cada indicador "
        "pelo maior valor observado entre os cenários salvos."
    )
    comparador_cols = st.columns(3)
    pode_salvar_cenario = impacto is not None
    if comparador_cols[0].button(
        "Salvar cenário atual",
        type="primary",
        use_container_width=True,
        disabled=not pode_salvar_cenario,
    ):
        registro = montar_registro_cenario_salvo(
            nome_cenario=nome_cenario,
            descricao_cenario=descricao_cenario,
            tipo_intervencao_global=tipo_intervencao_global,
            selected_df=selected_df,
            impacto=impacto,
            indice_impacto=indice_impacto,
            severidade=severidade,
            resumo_acesso=resumo_acesso,
        )
        st.session_state["cenarios_salvos"].append(registro)
        st.success(f"Cenário '{nome_cenario}' salvo para comparação.")

    if comparador_cols[1].button("Preparar novo cenário", use_container_width=True):
        for chave in [
            "arestas_bloqueadas",
            "arestas_bloqueio_pendentes",
            "bloqueios_df",
            "bloqueios_pendentes_df",
            "ultimo_clique_bloqueio_pendente",
        ]:
            st.session_state.pop(chave, None)
        st.session_state["etapa_bloqueio_ok"] = False
        st.session_state["etapa_analise_ok"] = False
        st.session_state["etapa_atual"] = "2. Intervenções" if st.session_state.get("etapa_correcao_ok") else "1. Validação da rede"
        st.session_state["etapa_widget_version"] += 1
        st.rerun()

    if comparador_cols[2].button(
        "Limpar cenários salvos",
        use_container_width=True,
        disabled=not bool(st.session_state["cenarios_salvos"]),
    ):
        st.session_state["cenarios_salvos"] = []
        st.rerun()

    cenarios_salvos = st.session_state["cenarios_salvos"]
    if cenarios_salvos:
        comparacao_cenarios = comparar_cenarios_salvos(cenarios_salvos)
        exibir_tabela(
            comparacao_cenarios[
                [
                    "posicao",
                    "nome_cenario",
                    "score_comparacao",
                    "variacao_tempo_rede_pct",
                    "variacao_distancia_rede_pct",
                    "perda_acessibilidade_pct",
                    "nos_fora_maior_componente",
                    "tempo_rede_norm",
                    "distancia_rede_norm",
                    "acessibilidade_norm",
                    "conectividade_norm",
                    "severidade",
                    "melhor_cenario",
                ]
            ]
        )
        melhor = comparacao_cenarios.iloc[0]
        st.success(justificar_melhor_cenario(comparacao_cenarios))
        download_cols = st.columns(2)
        download_cols[0].download_button(
            "Baixar comparação em CSV",
            data=comparacao_cenarios.to_csv(index=False).encode("utf-8"),
            file_name="comparacao_cenarios.csv",
            mime="text/csv",
            use_container_width=True,
        )
        pdf_bytes = gerar_relatorio_cenarios_pdf(comparacao_cenarios)
        download_cols[1].download_button(
            "Baixar relatório em PDF",
            data=pdf_bytes,
            file_name="relatorio_comparacao_cenarios.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.caption(f"Melhor cenário atual: {melhor['nome_cenario']}.")
    else:
        st.info("Nenhum cenário salvo ainda. Conclua uma análise e clique em 'Salvar cenário atual'.")

    if etapa_atual == "1. Validação da rede":
        st.info("Etapa 1: valide os sentidos da rede antes de simular intervenções. Isso evita calcular rotas sobre uma base viária incorreta.")
    elif etapa_atual == "2. Intervenções":
        st.info("Etapa 2: selecione os trechos de intervenção, escolha sentido, tipo e capacidade remanescente antes de liberar a análise.")
    elif etapa_atual == "3. Análise da rede":
        st.info("Etapa 3: avalie como os bloqueios alteram conectividade, tempos médios, distâncias médias e acessibilidade a pontos essenciais.")


if __name__ == "__main__":
    main_dashboard()
