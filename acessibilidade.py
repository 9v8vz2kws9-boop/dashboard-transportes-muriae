"""
Funcoes para analise macroscópica de acessibilidade na rede viaria.

As rotinas deste modulo usam tempos e distancias derivados do grafo OSMnx.
Elas apoiam planejamento preliminar e nao substituem simulacao microscopica
de trafego, calibracao operacional ou verificacao de campo.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Point

COLUNAS_PONTOS_ESSENCIAIS = ["id_ponto", "nome", "tipo", "latitude", "longitude"]
TIPOS_ESSENCIAIS_ESPERADOS = {
    "hospital",
    "upa",
    "bombeiros",
    "defesa civil",
    "rodoviaria",
    "rodoviária",
    "escola",
    "centro",
    "polo gerador",
}


def carregar_pontos_essenciais(caminho_csv: str | Path) -> pd.DataFrame:
    """Carrega pontos essenciais de um CSV padronizado."""
    caminho = Path(caminho_csv)
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo de pontos essenciais nao encontrado: {caminho}")

    df = pd.read_csv(caminho)
    faltantes = [col for col in COLUNAS_PONTOS_ESSENCIAIS if col not in df.columns]
    if faltantes:
        raise ValueError(f"CSV de pontos essenciais sem colunas obrigatorias: {', '.join(faltantes)}")

    pontos = df[COLUNAS_PONTOS_ESSENCIAIS].copy()
    pontos["id_ponto"] = pontos["id_ponto"].astype(str)
    pontos["nome"] = pontos["nome"].astype(str)
    pontos["tipo"] = pontos["tipo"].astype(str).str.strip().str.lower()
    pontos["latitude"] = pd.to_numeric(pontos["latitude"], errors="coerce")
    pontos["longitude"] = pd.to_numeric(pontos["longitude"], errors="coerce")
    pontos = pontos.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    return pontos


def pontos_para_geodataframe(pontos: pd.DataFrame, crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    """Converte a tabela de pontos essenciais para GeoDataFrame."""
    geometry = [Point(lon, lat) for lat, lon in zip(pontos["latitude"], pontos["longitude"])]
    return gpd.GeoDataFrame(pontos.copy(), geometry=geometry, crs=crs)


def ponto_wgs84_para_crs_grafo(lat: float, lon: float, crs) -> Point:
    """Projeta uma coordenada WGS84 para o CRS do grafo."""
    return gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(crs).iloc[0]


def no_mais_proximo_por_coordenada(G: nx.Graph, lat: float, lon: float) -> int:
    """Encontra o no do grafo mais proximo de uma coordenada."""
    point = ponto_wgs84_para_crs_grafo(lat, lon, G.graph.get("crs"))
    nearest_node = min(
        G.nodes,
        key=lambda node: (G.nodes[node]["x"] - point.x) ** 2 + (G.nodes[node]["y"] - point.y) ** 2,
    )
    return int(nearest_node)


def associar_pontos_a_nos(G: nx.Graph, pontos: pd.DataFrame) -> gpd.GeoDataFrame:
    """Associa cada ponto essencial ao no mais proximo do grafo."""
    gdf = pontos_para_geodataframe(pontos)
    gdf["no_rede"] = [
        no_mais_proximo_por_coordenada(G, float(row.latitude), float(row.longitude))
        for row in gdf.itertuples(index=False)
    ]
    return gdf


def _filtrar_destinos(
    pontos_com_nos: pd.DataFrame,
    tipos_destino: list[str] | tuple[str, ...] | set[str] | None,
) -> pd.DataFrame:
    if not tipos_destino:
        return pontos_com_nos.copy()
    tipos = {str(tipo).strip().lower() for tipo in tipos_destino}
    return pontos_com_nos[pontos_com_nos["tipo"].isin(tipos)].copy()


def calcular_matriz_acessibilidade(
    G: nx.Graph,
    pontos_com_nos: pd.DataFrame,
    tipos_destino: list[str] | tuple[str, ...] | set[str] | None = None,
) -> pd.DataFrame:
    """
    Calcula tempos e distancias minimos entre pontos e servicos essenciais.

    O resultado e uma matriz origem-destino tabular. Pares sem rota recebem
    status ``sem_rota`` e valores nulos para tempo/distancia.
    """
    destinos = _filtrar_destinos(pontos_com_nos, tipos_destino)
    rows = []

    for origem in pontos_com_nos.itertuples(index=False):
        try:
            tempos = nx.single_source_dijkstra_path_length(G, int(origem.no_rede), weight="travel_time_min")
        except (nx.NetworkXError, nx.NodeNotFound):
            tempos = {}
        try:
            distancias = nx.single_source_dijkstra_path_length(G, int(origem.no_rede), weight="length")
        except (nx.NetworkXError, nx.NodeNotFound):
            distancias = {}

        for destino in destinos.itertuples(index=False):
            if str(origem.id_ponto) == str(destino.id_ponto):
                continue
            destino_no = int(destino.no_rede)
            tem_rota = destino_no in tempos and destino_no in distancias
            rows.append(
                {
                    "id_origem": origem.id_ponto,
                    "nome_origem": origem.nome,
                    "tipo_origem": origem.tipo,
                    "no_origem": int(origem.no_rede),
                    "id_destino": destino.id_ponto,
                    "nome_destino": destino.nome,
                    "tipo_destino": destino.tipo,
                    "no_destino": destino_no,
                    "tempo_min": float(tempos[destino_no]) if tem_rota else None,
                    "distancia_m": float(distancias[destino_no]) if tem_rota else None,
                    "status": "com_rota" if tem_rota else "sem_rota",
                }
            )

    return pd.DataFrame(rows)


def resumir_melhor_acesso_por_origem(matriz: pd.DataFrame) -> pd.DataFrame:
    """Resume o melhor acesso de cada origem para cada tipo de destino."""
    if matriz.empty:
        return pd.DataFrame()

    rows = []
    group_cols = ["id_origem", "nome_origem", "tipo_origem", "tipo_destino"]
    for keys, grupo in matriz.groupby(group_cols, dropna=False):
        com_rota = grupo[grupo["status"] == "com_rota"].copy()
        if com_rota.empty:
            melhor_tempo = None
            melhor_distancia = None
            id_destino = None
            nome_destino = None
            status = "sem_rota"
        else:
            melhor = com_rota.sort_values(["tempo_min", "distancia_m"]).iloc[0]
            melhor_tempo = float(melhor["tempo_min"])
            melhor_distancia = float(melhor["distancia_m"])
            id_destino = melhor["id_destino"]
            nome_destino = melhor["nome_destino"]
            status = "com_rota"

        rows.append(
            {
                "id_origem": keys[0],
                "nome_origem": keys[1],
                "tipo_origem": keys[2],
                "tipo_destino": keys[3],
                "id_destino_mais_proximo": id_destino,
                "nome_destino_mais_proximo": nome_destino,
                "tempo_min": melhor_tempo,
                "distancia_m": melhor_distancia,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def comparar_acessibilidade(
    base: pd.DataFrame,
    pos_bloqueio: pd.DataFrame,
    id_cenario: str,
) -> pd.DataFrame:
    """Compara acessibilidade base e pos-bloqueio por origem/tipo de servico."""
    if base.empty or pos_bloqueio.empty:
        return pd.DataFrame()

    chaves = ["id_origem", "tipo_destino"]
    base_cols = chaves + ["nome_origem", "tipo_origem", "tempo_min", "distancia_m", "status"]
    pos_cols = chaves + ["tempo_min", "distancia_m", "status"]
    merged = base[base_cols].merge(
        pos_bloqueio[pos_cols],
        on=chaves,
        how="outer",
        suffixes=("_base", "_pos_bloqueio"),
    )
    merged["id_cenario"] = id_cenario
    merged["delta_tempo_min"] = merged["tempo_min_pos_bloqueio"] - merged["tempo_min_base"]
    merged["delta_distancia_m"] = merged["distancia_m_pos_bloqueio"] - merged["distancia_m_base"]
    merged["variacao_tempo_pct"] = 100 * merged["delta_tempo_min"] / merged["tempo_min_base"]
    merged["variacao_distancia_pct"] = 100 * merged["delta_distancia_m"] / merged["distancia_m_base"]
    merged["perdeu_acesso"] = (
        (merged["status_base"] == "com_rota") & (merged["status_pos_bloqueio"] != "com_rota")
    )
    return merged


def comparar_acesso_estabelecimentos(
    base: pd.DataFrame,
    pos_bloqueio: pd.DataFrame,
    id_cenario: str,
) -> pd.DataFrame:
    """Compara o acesso de uma origem a cada estabelecimento essencial."""
    if base.empty or pos_bloqueio.empty:
        return pd.DataFrame()

    chaves = ["id_origem", "id_destino"]
    base_cols = chaves + [
        "nome_origem",
        "nome_destino",
        "tipo_destino",
        "no_destino",
        "tempo_min",
        "distancia_m",
        "status",
    ]
    pos_cols = chaves + ["tempo_min", "distancia_m", "status"]
    merged = base[base_cols].merge(
        pos_bloqueio[pos_cols],
        on=chaves,
        how="outer",
        suffixes=("_base", "_pos_bloqueio"),
    )
    merged["id_cenario"] = id_cenario
    merged["delta_tempo_min"] = merged["tempo_min_pos_bloqueio"] - merged["tempo_min_base"]
    merged["delta_distancia_m"] = merged["distancia_m_pos_bloqueio"] - merged["distancia_m_base"]
    merged["variacao_tempo_pct"] = 100 * merged["delta_tempo_min"] / merged["tempo_min_base"]
    merged["variacao_distancia_pct"] = 100 * merged["delta_distancia_m"] / merged["distancia_m_base"]
    merged["perdeu_acesso"] = (
        (merged["status_base"] == "com_rota") & (merged["status_pos_bloqueio"] != "com_rota")
    )
    return merged


def resumir_comparacao_acessibilidade(comparacao: pd.DataFrame) -> pd.DataFrame:
    """Agrega indicadores de acessibilidade por cenario de bloqueio."""
    if comparacao.empty:
        return pd.DataFrame()

    rows = []
    for id_cenario, grupo in comparacao.groupby("id_cenario", dropna=False):
        acessiveis_base = grupo[grupo["status_base"] == "com_rota"]
        acessiveis_pos = grupo[grupo["status_pos_bloqueio"] == "com_rota"]
        origens_base = max(len(acessiveis_base), 1)
        perdeu_acesso = int(grupo["perdeu_acesso"].sum())
        rows.append(
            {
                "id_cenario": id_cenario,
                "tempo_medio_essenciais_base_min": acessiveis_base["tempo_min_base"].mean(),
                "tempo_medio_essenciais_pos_bloqueio_min": acessiveis_pos["tempo_min_pos_bloqueio"].mean(),
                "distancia_media_essenciais_base_m": acessiveis_base["distancia_m_base"].mean(),
                "distancia_media_essenciais_pos_bloqueio_m": acessiveis_pos["distancia_m_pos_bloqueio"].mean(),
                "origens_avaliadas": int(grupo["id_origem"].nunique()),
                "quantidade_origens_perderam_acesso": perdeu_acesso,
                "percentual_origens_sem_rota_pos_bloqueio": 100 * perdeu_acesso / origens_base,
            }
        )

    resumo = pd.DataFrame(rows)
    resumo["variacao_tempo_acesso_pct"] = (
        100
        * (
            resumo["tempo_medio_essenciais_pos_bloqueio_min"]
            - resumo["tempo_medio_essenciais_base_min"]
        )
        / resumo["tempo_medio_essenciais_base_min"]
    )
    resumo["variacao_distancia_acesso_pct"] = (
        100
        * (
            resumo["distancia_media_essenciais_pos_bloqueio_m"]
            - resumo["distancia_media_essenciais_base_m"]
        )
        / resumo["distancia_media_essenciais_base_m"]
    )
    resumo["perda_acessibilidade_pct"] = resumo[
        ["variacao_tempo_acesso_pct", "percentual_origens_sem_rota_pos_bloqueio"]
    ].fillna(0).mean(axis=1)
    return resumo


def calcular_acesso_origem_servicos(
    G: nx.Graph,
    origem_no: int,
    pontos_servicos_com_nos: pd.DataFrame,
    tipos_destino: list[str] | tuple[str, ...] | set[str] | None = None,
    id_origem: str = "origem_usuario",
    nome_origem: str = "Origem selecionada",
) -> pd.DataFrame:
    """
    Calcula o acesso de uma origem especifica aos servicos essenciais.

    Esta funcao e indicada para o dashboard: a pergunta operacional mais direta
    e se a origem escolhida pelo usuario perdeu acesso, ou passou a acessar os
    servicos essenciais com maior tempo/distancia apos um bloqueio.
    """
    destinos = _filtrar_destinos(pontos_servicos_com_nos, tipos_destino)
    if destinos.empty:
        return pd.DataFrame()

    try:
        tempos = nx.single_source_dijkstra_path_length(G, int(origem_no), weight="travel_time_min")
    except (nx.NetworkXError, nx.NodeNotFound):
        tempos = {}
    try:
        distancias = nx.single_source_dijkstra_path_length(G, int(origem_no), weight="length")
    except (nx.NetworkXError, nx.NodeNotFound):
        distancias = {}

    rows = []
    for destino in destinos.itertuples(index=False):
        destino_no = int(destino.no_rede)
        tem_rota = destino_no in tempos and destino_no in distancias
        rows.append(
            {
                "id_origem": id_origem,
                "nome_origem": nome_origem,
                "no_origem": int(origem_no),
                "id_destino": destino.id_ponto,
                "nome_destino": destino.nome,
                "tipo_destino": destino.tipo,
                "no_destino": destino_no,
                "tempo_min": float(tempos[destino_no]) if tem_rota else None,
                "distancia_m": float(distancias[destino_no]) if tem_rota else None,
                "status": "com_rota" if tem_rota else "sem_rota",
            }
        )

    return pd.DataFrame(rows)


def resumir_melhor_acesso_origem_servicos(acessos: pd.DataFrame) -> pd.DataFrame:
    """Seleciona o melhor servico acessivel por tipo para uma origem."""
    if acessos.empty:
        return pd.DataFrame()

    rows = []
    for tipo_destino, grupo in acessos.groupby("tipo_destino", dropna=False):
        com_rota = grupo[grupo["status"] == "com_rota"].copy()
        if com_rota.empty:
            rows.append(
                {
                    "id_origem": grupo["id_origem"].iloc[0],
                    "nome_origem": grupo["nome_origem"].iloc[0],
                    "no_origem": int(grupo["no_origem"].iloc[0]),
                    "tipo_destino": tipo_destino,
                    "id_destino_mais_proximo": None,
                    "nome_destino_mais_proximo": None,
                    "tempo_min": None,
                    "distancia_m": None,
                    "status": "sem_rota",
                }
            )
            continue

        melhor = com_rota.sort_values(["tempo_min", "distancia_m"]).iloc[0]
        rows.append(
            {
                "id_origem": melhor["id_origem"],
                "nome_origem": melhor["nome_origem"],
                "no_origem": int(melhor["no_origem"]),
                "tipo_destino": tipo_destino,
                "id_destino_mais_proximo": melhor["id_destino"],
                "nome_destino_mais_proximo": melhor["nome_destino"],
                "tempo_min": float(melhor["tempo_min"]),
                "distancia_m": float(melhor["distancia_m"]),
                "status": "com_rota",
            }
        )

    return pd.DataFrame(rows)
