"""
Aba executiva para gestores publicos no dashboard de resiliencia viaria.

O modulo le os resultados ja exportados em ``resultados_resiliencia_muriae``
e evita interromper o dashboard quando algum arquivo ainda nao foi gerado.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import networkx as nx
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from indicadores import calcular_indice_impacto_operacional


OUTPUT_DIR_PADRAO = Path("resultados_resiliencia_muriae")
CORRECOES_SENTIDO_PADRAO = Path("correcoes_sentido_vias.csv")


def carregar_csv_seguro(caminho: str | Path) -> pd.DataFrame:
    """Carrega CSV com tratamento amigavel para arquivo ausente ou invalido."""
    caminho = Path(caminho)
    if not caminho.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(caminho)
    except Exception as exc:
        st.warning(f"Nao foi possivel ler {caminho.name}: {exc}")
        return pd.DataFrame()


def _carregar_gpkg_seguro(caminho: Path) -> gpd.GeoDataFrame:
    if not caminho.exists():
        return gpd.GeoDataFrame(geometry=[])
    try:
        return gpd.read_file(caminho)
    except Exception as exc:
        st.warning(f"Nao foi possivel ler a camada {caminho.name}: {exc}")
        return gpd.GeoDataFrame(geometry=[])


def _primeira_coluna(df: pd.DataFrame, candidatas: list[str]) -> str | None:
    for coluna in candidatas:
        if coluna in df.columns:
            return coluna
    return None


def _valor_linha(row: pd.Series, candidatas: list[str], default: Any = None) -> Any:
    for coluna in candidatas:
        if coluna in row.index and pd.notna(row[coluna]):
            return row[coluna]
    return default


def _formatar_numero(valor: Any, sufixo: str = "", casas: int = 2) -> str:
    if valor is None or pd.isna(valor):
        return "N/D"
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return str(valor)
    if abs(numero - int(numero)) < 1e-9:
        return f"{int(numero):,}".replace(",", ".") + sufixo
    texto = f"{numero:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return texto + sufixo


def _normalizar_colunas(df: pd.DataFrame, mapa: dict[str, list[str]]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for destino, candidatas in mapa.items():
        origem = _primeira_coluna(df, candidatas)
        out[destino] = df[origem] if origem else pd.NA
    return out


def _coluna_via(df: pd.DataFrame) -> str | None:
    return _primeira_coluna(df, ["nome_via", "via", "nome_via_osm", "vias_informadas", "cenario"])


def _normalizar_nome_via(valor: Any) -> str:
    if valor is None or pd.isna(valor):
        return "sem nome no osm"
    return " ".join(str(valor).strip().lower().split())


def _media_ponderada(grupo: pd.DataFrame, coluna: str, peso_col: str | None) -> float:
    valores = pd.to_numeric(grupo[coluna], errors="coerce")
    if peso_col and peso_col in grupo.columns:
        pesos = pd.to_numeric(grupo[peso_col], errors="coerce").fillna(0)
        validos = valores.notna() & pesos.gt(0)
        if validos.any():
            return float((valores[validos] * pesos[validos]).sum() / pesos[validos].sum())
    return float(valores.mean()) if valores.notna().any() else float("nan")


def agregar_por_via(df: pd.DataFrame, recalcular_indice: bool = False) -> pd.DataFrame:
    """
    Consolida segmentos OSM com o mesmo nome de via.

    Metricas extensivas sao somadas; metricas de pior caso usam maximo/minimo;
    percentuais usam media ponderada pelo comprimento quando disponivel.
    """
    if df.empty:
        return df.copy()

    via_col = _coluna_via(df)
    if not via_col:
        return df.copy()

    base = df.copy()
    base["via"] = base[via_col].fillna("Sem nome no OSM").astype(str)
    peso_col = _primeira_coluna(base, ["comprimento_m", "comprimento_bloqueado_m"])

    colunas_soma = [
        "comprimento_m",
        "comprimento_bloqueado_m",
        "tempo_viagem_min",
        "travel_time_min",
        "tempo_min",
        "betweenness_aresta",
        "perda_nos_maior_componente",
        "nos_fora_do_maior_componente",
        "aumento_componentes",
        "arestas_bloqueadas",
        "score_componentes",
        "score_perda_nos",
        "score_distancia",
        "score_tempo",
    ]
    colunas_max = [
        "numero_componentes_pos_bloqueio",
        "indice_impacto",
        "indice_impacto_obras",
        "indice_impacto_operacional",
        "perda_acessibilidade_pct",
        "penalidade_redundancia",
        "delta_saturacao",
        "delta_saturacao_media",
    ]
    colunas_min = ["tamanho_maior_componente_pos_bloqueio"]
    colunas_media_ponderada = [
        "variacao_tamanho_maior_componente_pct",
        "distancia_media_m_pos_bloqueio",
        "variacao_distancia_media_pct",
        "tempo_medio_min_pos_bloqueio",
        "variacao_tempo_medio_pct",
        "variacao_tempo_acesso_pct",
        "variacao_distancia_acesso_pct",
    ]

    registros = []
    for via, grupo in base.groupby("via", dropna=False, sort=False):
        row: dict[str, Any] = {"via": via, "nome_via": via, "quantidade_trechos": int(len(grupo))}
        for coluna in colunas_soma:
            if coluna in grupo.columns:
                row[coluna] = pd.to_numeric(grupo[coluna], errors="coerce").fillna(0).sum()
        for coluna in colunas_max:
            if coluna in grupo.columns:
                valores = pd.to_numeric(grupo[coluna], errors="coerce")
                row[coluna] = valores.max() if valores.notna().any() else pd.NA
        for coluna in colunas_min:
            if coluna in grupo.columns:
                valores = pd.to_numeric(grupo[coluna], errors="coerce")
                row[coluna] = valores.min() if valores.notna().any() else pd.NA
        for coluna in colunas_media_ponderada:
            if coluna in grupo.columns:
                row[coluna] = _media_ponderada(grupo, coluna, peso_col)

        for coluna in ["highway", "tipo_via", "classe_impacto", "principais_fatores", "diagnostico", "interpretacao"]:
            if coluna in grupo.columns:
                valores = grupo[coluna].dropna().astype(str)
                row[coluna] = valores.mode().iloc[0] if not valores.empty else pd.NA

        if "u" in grupo.columns:
            row["u"] = "; ".join(grupo["u"].dropna().astype(str).unique()[:8])
        if "v" in grupo.columns:
            row["v"] = "; ".join(grupo["v"].dropna().astype(str).unique()[:8])
        if "key" in grupo.columns:
            row["key"] = "; ".join(grupo["key"].dropna().astype(str).unique()[:8])
        registros.append(row)

    agregado = pd.DataFrame(registros)
    if recalcular_indice and not agregado.empty:
        agregado = calcular_indice_impacto_operacional(agregado)
    elif "betweenness_aresta" in agregado.columns:
        agregado = agregado.sort_values("betweenness_aresta", ascending=False).reset_index(drop=True)
        agregado["posicao_centralidade"] = range(1, len(agregado) + 1)

    if "indice_impacto_operacional" in agregado.columns:
        agregado = agregado.sort_values("indice_impacto_operacional", ascending=False).reset_index(drop=True)
        agregado["posicao_impacto_operacional"] = range(1, len(agregado) + 1)
        agregado["classe_impacto"] = agregado["indice_impacto_operacional"].apply(classificar_impacto)
        agregado["principais_fatores"] = agregado.apply(_fatores_impacto, axis=1)
    return agregado


def resumir_correcoes_sentido(caminho_csv: str | Path = CORRECOES_SENTIDO_PADRAO) -> pd.DataFrame:
    """Resume as correcoes de sentido aplicadas na rede."""
    df = carregar_csv_seguro(caminho_csv)
    if df.empty or "acao" not in df.columns:
        return pd.DataFrame(
            [
                {
                    "total_correcoes": 0,
                    "vias_mao_unica": 0,
                    "vias_mao_dupla": 0,
                    "sentidos_removidos": 0,
                    "sentidos_invertidos": 0,
                }
            ]
        )

    acoes = df["acao"].fillna("").astype(str)
    return pd.DataFrame(
        [
            {
                "total_correcoes": int(len(df)),
                "vias_mao_unica": int(acoes.str.contains("mao_unica", case=False, regex=False).sum()),
                "vias_mao_dupla": int(acoes.str.contains("mao_dupla", case=False, regex=False).sum()),
                "sentidos_removidos": int(acoes.str.contains("remover", case=False, regex=False).sum()),
                "sentidos_invertidos": int(acoes.str.contains("inverter", case=False, regex=False).sum()),
            }
        ]
    )


def carregar_metricas_rede(output_dir: str | Path = OUTPUT_DIR_PADRAO, G: nx.Graph | None = None) -> dict[str, Any]:
    """Carrega metricas de rede do CSV ou calcula metricas basicas do grafo."""
    output_dir = Path(output_dir)
    resumo = carregar_csv_seguro(output_dir / "resumo_rede_original.csv")
    metricas: dict[str, Any] = {}
    if not resumo.empty:
        row = resumo.iloc[0]
        metricas.update(
            {
                "numero_nos": _valor_linha(row, ["numero_nos"]),
                "numero_arestas": _valor_linha(row, ["numero_arestas"]),
                "comprimento_total_km": _valor_linha(row, ["comprimento_total_km"]),
                "numero_componentes": _valor_linha(row, ["numero_componentes"]),
                "tempo_medio_min_amostral": _valor_linha(row, ["tempo_medio_min_amostral"]),
                "distancia_media_m_amostral": _valor_linha(row, ["distancia_media_m_amostral"]),
            }
        )
    elif G is not None:
        compr_m = sum(float(data.get("length", 0.0) or 0.0) for _, _, data in G.edges(data=True))
        componente_fn = nx.weakly_connected_components if G.is_directed() else nx.connected_components
        metricas.update(
            {
                "numero_nos": G.number_of_nodes(),
                "numero_arestas": G.number_of_edges(),
                "comprimento_total_km": compr_m / 1000,
                "numero_componentes": nx.number_weakly_connected_components(G)
                if G.is_directed()
                else nx.number_connected_components(G),
                "tempo_medio_min_amostral": None,
                "distancia_media_m_amostral": None,
                "tamanho_maior_componente": len(max(componente_fn(G), key=len)) if G.number_of_nodes() else 0,
            }
        )

    metricas["quantidade_correcoes_sentido"] = int(resumir_correcoes_sentido().iloc[0]["total_correcoes"])
    bloqueios = carregar_csv_seguro(output_dir / "resultados_bloqueios.csv")
    obras = carregar_csv_seguro(output_dir / "resultados_cenarios_obras.csv")
    metricas["quantidade_cenarios_bloqueio"] = int(len(bloqueios) + len(obras))
    return metricas


def classificar_impacto(valor: Any) -> str:
    """Classifica indice integrado em linguagem executiva."""
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return "nao avaliado"
    if numero < 0.25:
        return "baixo impacto"
    if numero < 0.50:
        return "impacto moderado"
    if numero < 0.75:
        return "alto impacto"
    return "impacto critico"


def _fatores_impacto(row: pd.Series) -> str:
    candidatos = {
        "fragmentacao": ["score_operacional_fragmentacao", "score_componentes", "aumento_componentes"],
        "tempo": ["score_operacional_tempo", "score_tempo", "variacao_tempo_medio_pct"],
        "distancia": ["score_operacional_distancia", "score_distancia", "variacao_distancia_media_pct"],
        "acessibilidade": ["score_operacional_acessibilidade", "perda_acessibilidade_pct"],
        "saturacao": ["score_operacional_saturacao", "delta_saturacao", "delta_saturacao_media"],
        "redundancia": ["score_operacional_redundancia", "penalidade_redundancia"],
    }
    valores = []
    for nome, colunas in candidatos.items():
        valor = _valor_linha(row, colunas, 0)
        try:
            valores.append((nome, float(valor or 0)))
        except (TypeError, ValueError):
            continue
    principais = [nome for nome, _ in sorted(valores, key=lambda item: item[1], reverse=True)[:3]]
    return ", ".join(principais) if principais else "nao informado"


def _carregar_ranking_operacional(output_dir: Path) -> pd.DataFrame:
    componentes_operacionais = [
        "variacao_tempo_acesso_pct",
        "variacao_tempo_medio_pct",
        "variacao_tempo_pct",
        "variacao_distancia_acesso_pct",
        "variacao_distancia_media_pct",
        "variacao_distancia_pct",
        "perda_acessibilidade_pct",
        "percentual_origens_sem_rota_pos_bloqueio",
        "penalidade_redundancia",
        "delta_saturacao",
        "delta_saturacao_media",
        "aumento_componentes",
        "numero_componentes_pos_bloqueio",
        "nos_fora_do_maior_componente",
    ]
    ranking = carregar_csv_seguro(output_dir / "ranking_impacto_operacional.csv")
    if ranking.empty:
        base = carregar_csv_seguro(output_dir / "ranking_vulnerabilidade.csv")
        if base.empty:
            base = carregar_csv_seguro(output_dir / "resultados_bloqueios.csv")
        if not base.empty:
            ranking = agregar_por_via(base, recalcular_indice=True)
    if ranking.empty:
        return ranking

    if "indice_impacto_operacional" not in ranking.columns and "indice_impacto" in ranking.columns:
        ranking["indice_impacto_operacional"] = ranking["indice_impacto"]
    deve_recalcular = any(coluna in ranking.columns for coluna in componentes_operacionais)
    ranking = agregar_por_via(ranking, recalcular_indice=deve_recalcular)
    if "posicao_impacto_operacional" not in ranking.columns:
        ranking = ranking.sort_values("indice_impacto_operacional", ascending=False).reset_index(drop=True)
        ranking["posicao_impacto_operacional"] = range(1, len(ranking) + 1)
    ranking["classe_impacto"] = ranking["indice_impacto_operacional"].apply(classificar_impacto)
    ranking["principais_fatores"] = ranking.apply(_fatores_impacto, axis=1)
    return ranking


def _comparar_rankings_por_via(ranking_topologico: pd.DataFrame, ranking_operacional: pd.DataFrame) -> pd.DataFrame:
    if ranking_topologico.empty or ranking_operacional.empty:
        return pd.DataFrame()

    topo = agregar_por_via(ranking_topologico)
    oper = ranking_operacional.copy()
    if "posicao_centralidade" not in topo.columns and "betweenness_aresta" in topo.columns:
        topo = topo.sort_values("betweenness_aresta", ascending=False).reset_index(drop=True)
        topo["posicao_centralidade"] = range(1, len(topo) + 1)
    if "posicao_impacto_operacional" not in oper.columns:
        oper = oper.sort_values("indice_impacto_operacional", ascending=False).reset_index(drop=True)
        oper["posicao_impacto_operacional"] = range(1, len(oper) + 1)

    comparacao = topo[["via", "posicao_centralidade"]].merge(
        oper[["via", "posicao_impacto_operacional", "indice_impacto_operacional"]],
        on="via",
        how="outer",
    )
    comparacao["diferenca_posicoes"] = (
        comparacao["posicao_centralidade"] - comparacao["posicao_impacto_operacional"]
    )

    topo_limite = comparacao["posicao_centralidade"].quantile(0.35)
    oper_limite = comparacao["posicao_impacto_operacional"].quantile(0.35)
    topo_baixo = comparacao["posicao_centralidade"].quantile(0.65)
    oper_baixo = comparacao["posicao_impacto_operacional"].quantile(0.65)
    comparacao["diagnostico"] = "criticidade coerente"
    comparacao.loc[
        (comparacao["posicao_centralidade"] <= topo_limite)
        & (comparacao["posicao_impacto_operacional"] >= oper_baixo),
        "diagnostico",
    ] = "muito central, mas baixo impacto operacional"
    comparacao.loc[
        (comparacao["posicao_centralidade"] >= topo_baixo)
        & (comparacao["posicao_impacto_operacional"] <= oper_limite),
        "diagnostico",
    ] = "menos central, mas alto impacto operacional"
    return comparacao.sort_values("posicao_impacto_operacional").reset_index(drop=True)


def _mostrar_metricas(metricas: dict[str, Any]) -> None:
    itens = [
        ("Nos", metricas.get("numero_nos")),
        ("Arestas", metricas.get("numero_arestas")),
        ("Extensao total", metricas.get("comprimento_total_km"), " km"),
        ("Componentes", metricas.get("numero_componentes")),
        ("Tempo medio amostral", metricas.get("tempo_medio_min_amostral"), " min"),
        ("Distancia media amostral", metricas.get("distancia_media_m_amostral"), " m"),
        ("Correcoes de sentido", metricas.get("quantidade_correcoes_sentido")),
        ("Cenarios analisados", metricas.get("quantidade_cenarios_bloqueio")),
    ]
    for bloco in [itens[:4], itens[4:]]:
        cols = st.columns(4)
        for col, item in zip(cols, bloco):
            label, valor, *sufixo = item
            col.metric(label, _formatar_numero(valor, sufixo[0] if sufixo else ""))


def _mostrar_tabela(df: pd.DataFrame, colunas: dict[str, list[str]], aviso: str, limite: int | None = None) -> None:
    if df.empty:
        st.warning(aviso)
        return
    tabela = _normalizar_colunas(df, colunas)
    if limite:
        tabela = tabela.head(limite)
    st.dataframe(tabela, use_container_width=True, hide_index=True)


def _adicionar_linhas(mapa: folium.Map, gdf: gpd.GeoDataFrame, nome: str, cor: str, peso: int, show: bool) -> None:
    if gdf.empty or "geometry" not in gdf:
        return
    gdf_wgs = gdf.set_geometry("geometry")
    if gdf_wgs.crs:
        gdf_wgs = gdf_wgs.to_crs(epsg=4326)
    popup_cols = [col for col in ["nome_via", "via", "cenario", "classe_impacto", "betweenness_aresta"] if col in gdf_wgs.columns]
    tooltip = folium.GeoJsonTooltip(fields=popup_cols) if popup_cols else None
    folium.GeoJson(
        gdf_wgs,
        name=nome,
        show=show,
        style_function=lambda _feature, cor=cor, peso=peso: {"color": cor, "weight": peso, "opacity": 0.82},
        tooltip=tooltip,
    ).add_to(mapa)


def _adicionar_pontos(mapa: folium.Map, pontos: pd.DataFrame) -> None:
    if pontos.empty:
        return
    col_lat = _primeira_coluna(pontos, ["latitude", "lat"])
    col_lon = _primeira_coluna(pontos, ["longitude", "lon", "lng"])
    if not col_lat or not col_lon:
        return
    cores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#8c564b"]
    tipos = sorted(pontos.get("tipo", pd.Series(["servico"])).fillna("servico").astype(str).unique())
    cor_por_tipo = {tipo: cores[i % len(cores)] for i, tipo in enumerate(tipos)}
    layer = folium.FeatureGroup(name="Pontos essenciais", show=True)
    for row in pontos.itertuples(index=False):
        lat = pd.to_numeric(getattr(row, col_lat), errors="coerce")
        lon = pd.to_numeric(getattr(row, col_lon), errors="coerce")
        if pd.isna(lat) or pd.isna(lon):
            continue
        tipo = str(getattr(row, "tipo", "servico") or "servico")
        nome = str(getattr(row, "nome", "Ponto essencial") or "Ponto essencial")
        folium.CircleMarker(
            location=[float(lat), float(lon)],
            radius=5,
            color=cor_por_tipo.get(tipo, "#1f77b4"),
            fill=True,
            fill_opacity=0.9,
            tooltip=f"{nome} ({tipo})",
        ).add_to(layer)
    layer.add_to(mapa)


def criar_mapa_gestores(
    output_dir: str | Path = OUTPUT_DIR_PADRAO,
    G: nx.Graph | None = None,
    edges_gdf: gpd.GeoDataFrame | None = None,
    pontos_essenciais: pd.DataFrame | None = None,
) -> folium.Map:
    """Cria mapa integrado com camadas acionaveis para tomada de decisao."""
    output_dir = Path(output_dir)
    centro = [-21.1304, -42.3668]
    if edges_gdf is not None and not edges_gdf.empty:
        edges_wgs = edges_gdf.to_crs(epsg=4326) if edges_gdf.crs else edges_gdf
        centro = [float(edges_wgs.geometry.centroid.y.mean()), float(edges_wgs.geometry.centroid.x.mean())]
    elif G is not None and G.number_of_nodes():
        xs = [data.get("x") for _, data in G.nodes(data=True) if data.get("x") is not None]
        ys = [data.get("y") for _, data in G.nodes(data=True) if data.get("y") is not None]
        if xs and ys:
            centro = [float(pd.Series(ys).mean()), float(pd.Series(xs).mean())]

    mapa = folium.Map(location=centro, zoom_start=13, tiles="CartoDB positron", control_scale=True)

    if edges_gdf is not None and not edges_gdf.empty:
        _adicionar_linhas(mapa, edges_gdf.reset_index(), "Rede viaria", "#7f8c8d", 1, True)

    criticas = _carregar_gpkg_seguro(output_dir / "arestas_criticas.gpkg")
    _adicionar_linhas(mapa, criticas, "Trechos criticos por betweenness", "#d73027", 5, True)

    ranking_operacional = _carregar_ranking_operacional(output_dir)
    if not ranking_operacional.empty and not criticas.empty:
        col_via_criticas = _coluna_via(criticas)
        col_via_ranking = _coluna_via(ranking_operacional)
        if col_via_criticas and col_via_ranking:
            criticas_oper = criticas.copy()
            ranking_oper = ranking_operacional.copy()
            criticas_oper["_via_merge"] = criticas_oper[col_via_criticas].apply(_normalizar_nome_via)
            ranking_oper["_via_merge"] = ranking_oper[col_via_ranking].apply(_normalizar_nome_via)
            cols_ranking = ["_via_merge", "indice_impacto_operacional", "classe_impacto"]
            cols_ranking = [col for col in cols_ranking if col in ranking_oper.columns]
            oper_gdf = criticas_oper.merge(
                ranking_oper[cols_ranking].drop_duplicates("_via_merge"),
                on="_via_merge",
                how="inner",
            )
            oper_gdf = oper_gdf.drop(columns=["_via_merge"], errors="ignore")
            _adicionar_linhas(mapa, oper_gdf, "Trechos criticos por impacto operacional", "#54278f", 6, False)

    _adicionar_linhas(mapa, _carregar_gpkg_seguro(output_dir / "arestas_bloqueadas_obras.gpkg"), "Trechos bloqueados", "#fdae61", 5, False)
    _adicionar_linhas(mapa, _carregar_gpkg_seguro(output_dir / "rotas_alternativas_obras.gpkg"), "Rotas alternativas", "#2b8cbe", 4, False)

    if pontos_essenciais is not None:
        _adicionar_pontos(mapa, pontos_essenciais)

    folium.LayerControl(collapsed=False).add_to(mapa)
    return mapa


def _localizar_pontos_essenciais(output_dir: Path) -> tuple[Path | None, pd.DataFrame]:
    candidatos = [
        Path("pontos_essenciais_muriae.csv"),
        output_dir / "pontos_essenciais_muriae.csv",
        Path("pontos_essenciais.csv"),
        output_dir / "pontos_essenciais.csv",
    ]
    for caminho in candidatos:
        df = carregar_csv_seguro(caminho)
        if not df.empty:
            return caminho, df
    return None, pd.DataFrame()


def _download_csv(label: str, caminho: Path, file_name: str | None = None) -> None:
    if not caminho.exists():
        st.button(label, disabled=True, use_container_width=True, help=f"Arquivo pendente: {caminho.name}")
        return
    st.download_button(
        label,
        data=caminho.read_bytes(),
        file_name=file_name or caminho.name,
        mime="text/csv",
        use_container_width=True,
    )


def _download_dataframe_csv(label: str, df: pd.DataFrame, file_name: str) -> None:
    if df.empty:
        st.button(label, disabled=True, use_container_width=True, help="Tabela consolidada ainda nao disponivel.")
        return
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        use_container_width=True,
    )


def renderizar_aba_gestores(
    output_dir: str | Path = OUTPUT_DIR_PADRAO,
    G: nx.Graph | None = None,
    edges_gdf: gpd.GeoDataFrame | None = None,
) -> None:
    """Renderiza a aba 'Analise para Gestores'."""
    output_dir = Path(output_dir)
    st.title("Analise para Gestores")
    st.caption("Versao executiva dos resultados de resiliencia operacional da rede viaria de Muriae/MG.")

    st.subheader("Sintese executiva da rede")
    _mostrar_metricas(carregar_metricas_rede(output_dir, G))

    st.subheader("Validacao operacional da rede")
    st.write(
        "Antes das simulacoes, a rede do OpenStreetMap foi conferida e corrigida quando necessario. "
        "Isso reduz o risco de analisar rotas sobre sentidos de circulacao incorretos."
    )
    resumo_correcoes = resumir_correcoes_sentido(CORRECOES_SENTIDO_PADRAO)
    st.dataframe(resumo_correcoes, use_container_width=True, hide_index=True)
    correcoes = carregar_csv_seguro(CORRECOES_SENTIDO_PADRAO)
    if correcoes.empty:
        st.warning("Arquivo correcoes_sentido_vias.csv nao encontrado ou vazio.")
    else:
        _mostrar_tabela(
            correcoes,
            {
                "nome da via": ["nome_via"],
                "acao": ["acao"],
                "observacao": ["observacao"],
                "u": ["u"],
                "v": ["v"],
                "key": ["key"],
            },
            "Nao ha correcoes cadastradas.",
        )

    st.subheader("Ranking de criticidade topologica")
    ranking_topologico = carregar_csv_seguro(output_dir / "ranking_arestas_criticas.csv")
    ranking_topologico_vias = agregar_por_via(ranking_topologico)
    if not ranking_topologico.empty:
        st.caption("Tabela consolidada por nome de via; segmentos com o mesmo nome foram somados.")
    _mostrar_tabela(
        ranking_topologico_vias,
        {
            "posicao": ["posicao_centralidade", "posicao"],
            "nome da via": ["nome_via", "via"],
            "trechos consolidados": ["quantidade_trechos"],
            "comprimento (m)": ["comprimento_m"],
            "tempo de viagem (min)": ["tempo_viagem_min", "travel_time_min", "tempo_min"],
            "betweenness": ["betweenness_aresta", "edge_betweenness"],
            "tipo da via": ["highway", "tipo_via"],
        },
        "Ranking topologico ainda nao encontrado. Execute o main.py para gerar ranking_arestas_criticas.csv.",
        limite=30,
    )

    st.subheader("Impactos dos bloqueios")
    bloqueios = carregar_csv_seguro(output_dir / "resultados_bloqueios.csv")
    obras = carregar_csv_seguro(output_dir / "resultados_cenarios_obras.csv")
    impactos_base = agregar_por_via(bloqueios, recalcular_indice=True) if not bloqueios.empty else agregar_por_via(obras)
    if impactos_base.empty:
        st.warning("Resultados de bloqueios ainda nao encontrados.")
    else:
        st.caption("Resultados consolidados por via; os trechos de uma mesma via foram agrupados.")
        impacto_col = _primeira_coluna(impactos_base, ["indice_impacto_operacional", "indice_impacto_obras", "indice_impacto"])
        tabela_impactos = _normalizar_colunas(
            impactos_base,
            {
                "via ou cenario bloqueado": ["cenario", "nome_via", "vias_informadas"],
                "trechos consolidados": ["quantidade_trechos", "arestas_bloqueadas"],
                "componentes pos-bloqueio": ["numero_componentes_pos_bloqueio"],
                "perda de nos no maior componente": ["perda_nos_maior_componente", "nos_fora_do_maior_componente"],
                "variacao distancia media (%)": ["variacao_distancia_media_pct"],
                "variacao tempo medio (%)": ["variacao_tempo_medio_pct"],
                "indice de impacto": ["indice_impacto_operacional", "indice_impacto_obras", "indice_impacto"],
            },
        )
        st.dataframe(tabela_impactos, use_container_width=True, hide_index=True)
        if impacto_col:
            piores = impactos_base.sort_values(impacto_col, ascending=False).head(3)
        else:
            col_ordem = _primeira_coluna(impactos_base, ["variacao_tempo_medio_pct", "variacao_distancia_media_pct"])
            piores = impactos_base.sort_values(col_ordem, ascending=False).head(3) if col_ordem else impactos_base.head(3)
        cols = st.columns(3)
        for col, (_, row) in zip(cols, piores.iterrows()):
            nome = _valor_linha(row, ["cenario", "nome_via", "vias_informadas"], "Cenario")
            valor = _valor_linha(row, ["indice_impacto_operacional", "indice_impacto_obras", "indice_impacto"], None)
            col.warning(f"**{nome}**\n\nIndice: {_formatar_numero(valor)}")

    st.subheader("Acessibilidade aos equipamentos urbanos")
    caminho_pontos, pontos = _localizar_pontos_essenciais(output_dir)
    if pontos.empty:
        st.warning("Arquivo de pontos essenciais nao encontrado. Use pontos_essenciais_muriae.csv ou pontos_essenciais.csv.")
    else:
        st.caption(f"Pontos carregados de {caminho_pontos}.")
        _mostrar_tabela(
            pontos,
            {
                "id_ponto": ["id_ponto"],
                "nome": ["nome"],
                "tipo": ["tipo"],
                "latitude": ["latitude", "lat"],
                "longitude": ["longitude", "lon", "lng"],
            },
            "Nao ha pontos essenciais cadastrados.",
        )

    acessibilidade_base = carregar_csv_seguro(output_dir / "acessibilidade_base.csv")
    acessibilidade_pos = carregar_csv_seguro(output_dir / "acessibilidade_pos_bloqueios.csv")
    comparacao_acesso = carregar_csv_seguro(output_dir / "comparacao_acessibilidade.csv")
    if acessibilidade_base.empty or acessibilidade_pos.empty or comparacao_acesso.empty:
        st.warning(
            "A analise de acessibilidade ainda nao foi executada. Para esta secao, gere "
            "acessibilidade_base.csv, acessibilidade_pos_bloqueios.csv e comparacao_acessibilidade.csv."
        )
    else:
        _mostrar_tabela(
            comparacao_acesso,
            {
                "cenario": ["cenario", "id_cenario"],
                "tempo medio antes": ["tempo_medio_essenciais_base_min", "tempo_medio_base_min"],
                "tempo medio depois": ["tempo_medio_essenciais_pos_bloqueio_min", "tempo_medio_pos_bloqueio_min"],
                "variacao percentual": ["variacao_tempo_acesso_pct", "variacao_tempo_pct"],
                "pontos que perderam acesso": ["pontos_sem_rota_pos_bloqueio", "origens_sem_rota_pos_bloqueio"],
                "tipo de servico mais afetado": ["tipo_servico_mais_afetado", "tipo_mais_afetado"],
            },
            "Comparacao de acessibilidade vazia.",
        )

    st.subheader("Redundancia de rotas")
    redundancia = carregar_csv_seguro(output_dir / "redundancia_rotas.csv")
    _mostrar_tabela(
        redundancia,
        {
            "cenario": ["cenario", "id_cenario"],
            "origem": ["origem", "origem_no"],
            "destino": ["destino", "destino_no"],
            "numero de rotas alternativas": ["numero_rotas_alternativas_viaveis", "numero_rotas_alternativas"],
            "tempo da rota original": ["tempo_rota_original_min", "custo_original"],
            "tempo da melhor alternativa": ["tempo_melhor_alternativa_min", "custo_melhor_rota"],
            "penalidade percentual": ["penalidade_percentual", "penalidade_redundancia"],
            "classificacao da redundancia": ["classificacao_redundancia", "classe_redundancia"],
        },
        "Arquivo redundancia_rotas.csv ainda nao encontrado. Estrutura esperada: cenario, origem, destino, numero de rotas alternativas, tempos, penalidade e classificacao.",
    )

    st.subheader("Indice Integrado de Impacto Operacional")
    ranking_operacional = _carregar_ranking_operacional(output_dir)
    if not ranking_operacional.empty:
        st.caption("Ranking consolidado por via; o indice foi recalculado apos agrupar os trechos.")
    _mostrar_tabela(
        ranking_operacional,
        {
            "posicao": ["posicao_impacto_operacional"],
            "via": ["nome_via", "via", "cenario"],
            "trechos consolidados": ["quantidade_trechos"],
            "indice integrado": ["indice_impacto_operacional"],
            "classe de impacto": ["classe_impacto"],
            "principais fatores": ["principais_fatores"],
        },
        "Ranking de impacto operacional ainda nao encontrado. Quando possivel, ele sera calculado a partir dos resultados de bloqueio.",
        limite=30,
    )

    st.subheader("Comparacao entre abordagem topologica e abordagem operacional")
    st.write(
        "A analise indica que a criticidade operacional de uma via nao pode ser explicada apenas por sua centralidade topologica. "
        "A integracao entre tempo, distancia, acessibilidade, saturacao e redundancia permite identificar impactos nao capturados pela analise tradicional."
    )
    comparacao = _comparar_rankings_por_via(ranking_topologico, ranking_operacional)
    if comparacao.empty:
        comparacao = agregar_por_via(carregar_csv_seguro(output_dir / "comparacao_ranking_topologico_operacional.csv"))
    _mostrar_tabela(
        comparacao,
        {
            "via": ["nome_via", "via"],
            "posicao topologica": ["posicao_centralidade", "posicao_topologica"],
            "posicao operacional": ["posicao_impacto_operacional", "posicao_operacional"],
            "diferenca entre posicoes": ["diferenca_posicoes"],
            "interpretacao": ["diagnostico", "interpretacao"],
        },
        "Comparacao dos rankings ainda nao encontrada. Gere comparacao_ranking_topologico_operacional.csv para esta leitura.",
        limite=40,
    )
    if not comparacao.empty:
        diag_col = _primeira_coluna(comparacao, ["diagnostico", "interpretacao"])
        if diag_col:
            destaques = comparacao[comparacao[diag_col].astype(str).str.lower().ne("criticidade coerente")]
            if not destaques.empty:
                st.info("Casos que merecem leitura cuidadosa: vias cujo impacto operacional diverge da centralidade topologica.")
                st.dataframe(destaques.head(10), use_container_width=True, hide_index=True)

    st.subheader("Mapa integrado para gestores")
    mapa = criar_mapa_gestores(output_dir, G=G, edges_gdf=edges_gdf, pontos_essenciais=pontos)
    st_folium(mapa, height=620, use_container_width=True, returned_objects=[])

    st.subheader("Exportacao")
    downloads_agregados = [
        ("Ranking topologico por via", ranking_topologico_vias, "ranking_topologico_por_via.csv"),
        ("Impactos dos bloqueios por via", impactos_base, "impactos_bloqueios_por_via.csv"),
        ("Ranking operacional por via", ranking_operacional, "ranking_impacto_operacional_por_via.csv"),
        ("Comparacao por via", comparacao, "comparacao_topologica_operacional_por_via.csv"),
    ]
    for linha in range(0, len(downloads_agregados), 2):
        cols = st.columns(2)
        for col, (label, df, file_name) in zip(cols, downloads_agregados[linha : linha + 2]):
            with col:
                _download_dataframe_csv(label, df, file_name)

    st.caption("Arquivos complementares gerados pelo projeto.")
    downloads_arquivos = [
        ("Pontos essenciais", caminho_pontos if caminho_pontos else output_dir / "pontos_essenciais_muriae.csv"),
        ("Acessibilidade", output_dir / "comparacao_acessibilidade.csv"),
        ("Redundancia", output_dir / "redundancia_rotas.csv"),
    ]
    for linha in range(0, len(downloads_arquivos), 3):
        cols = st.columns(3)
        for col, (label, caminho) in zip(cols, downloads_arquivos[linha : linha + 3]):
            with col:
                _download_csv(label, Path(caminho))
