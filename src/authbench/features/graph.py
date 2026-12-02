"""F5: authentication-graph features (`authbench[graph]` extra).

The user-machine graph is rebuilt per day from the strictly trailing `window_days` (one global
graph would leak future edges); no event contributes to its own day's graph. The graph is
bipartite, so clustering is Latapy, Magnien and Del Vecchio (2008) and no common-neighbour score.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

try:
    import networkx as nx
    from networkx.algorithms import bipartite
except ImportError:  # pragma: no cover - optional `authbench[graph]` dependency
    nx = None
    bipartite = None


@dataclass(frozen=True)
class GraphFeatureConfig:
    window_days: int = 7
    node2vec_dim: int = 64
    node2vec_walk_length: int = 40
    node2vec_num_walks: int = 10
    seed: int = 42


@dataclass
class DailyGraphFeatures:
    day: int
    degree: dict[str, int]
    pagerank: dict[str, float]
    clustering: dict[str, float]
    community: dict[str, int]
    embeddings: dict[str, list[float]]


GRAPH_FEATURE_COLUMNS = (
    "graph_user_degree",
    "graph_host_degree",
    "graph_user_pagerank",
    "graph_host_pagerank",
    "graph_user_clustering",
    "graph_user_community",
    "graph_user_embedding",
)


def _require_networkx() -> None:
    if nx is None:
        raise ImportError(
            "F5 graph features require the optional 'graph' extra: `uv sync --extra graph`."
        )


def build_daily_graph(events: pl.DataFrame) -> nx.Graph:
    """Bipartite graph with nodes `u:<user>` and `m:<machine>`, edges weighted by event count."""
    _require_networkx()
    graph = nx.Graph()
    pairs = events.group_by(["src_user", "dst_computer"]).agg(pl.len().alias("weight"))
    for user, machine, weight in pairs.iter_rows():
        graph.add_edge(f"u:{user}", f"m:{machine}", weight=int(weight))
    return graph


def compute_daily_graph_features(
    graph: nx.Graph, day: int, config: GraphFeatureConfig
) -> DailyGraphFeatures:
    """Per node: degree, weighted PageRank, bipartite clustering, Louvain community, node2vec."""
    _require_networkx()
    # An empty trailing window (first day of a split) has nothing to embed; node2vec would raise.
    if not graph.number_of_edges():
        return DailyGraphFeatures(day, {}, {}, {}, {}, {})

    from networkx.algorithms.community import louvain_communities
    from node2vec import Node2Vec

    communities = louvain_communities(graph, weight="weight", seed=config.seed)
    n2v = Node2Vec(
        graph,
        dimensions=config.node2vec_dim,
        walk_length=config.node2vec_walk_length,
        num_walks=config.node2vec_num_walks,
        seed=config.seed,
        workers=1,
        quiet=True,
    )
    model = n2v.fit(seed=config.seed, workers=1, min_count=1)
    return DailyGraphFeatures(
        day=day,
        degree=dict(graph.degree()),
        pagerank=nx.pagerank(graph, weight="weight"),
        clustering={node: float(c) for node, c in bipartite.clustering(graph).items()},
        community={node: index for index, members in enumerate(communities) for node in members},
        embeddings={node: model.wv[node].tolist() for node in graph.nodes()},
    )


def _lookup(
    table: dict[str, float] | dict[str, int], prefix: str, default: float
) -> Callable[[str], float]:
    return lambda key: float(table.get(f"{prefix}{key}", default))


def _embedding(table: dict[str, list[float]], default: list[float]) -> Callable[[str], list[float]]:
    return lambda key: table.get(f"u:{key}", default)


def attach_graph_features(
    events: pl.LazyFrame, all_events: pl.LazyFrame, config: GraphFeatureConfig
) -> pl.LazyFrame:
    """For each day D of `events`, join graph features of `all_events` on [D - window_days, D - 1].

    `all_events` must not extend beyond the current split's horizon. Unseen nodes get isolated-node
    values: degree, PageRank and clustering 0, community -1, zero embedding.
    """
    _require_networkx()
    days = sorted(events.select("day").unique().collect()["day"].to_list())
    zero_embedding = [0.0] * config.node2vec_dim
    per_day: list[pl.DataFrame] = []
    for day in days:
        window = (
            all_events.filter(pl.col("day").is_between(day - config.window_days, day - 1))
            .select(["src_user", "dst_computer"])
            .collect()
        )
        feats = compute_daily_graph_features(build_daily_graph(window), day, config)
        user = pl.col("src_user").cast(pl.String)
        host = pl.col("dst_computer").cast(pl.String)
        per_day.append(
            events.filter(pl.col("day") == day)
            .collect()
            .with_columns(
                user.map_elements(_lookup(feats.degree, "u:", 0), return_dtype=pl.Float64)
                .cast(pl.Int64)
                .alias("graph_user_degree"),
                host.map_elements(_lookup(feats.degree, "m:", 0), return_dtype=pl.Float64)
                .cast(pl.Int64)
                .alias("graph_host_degree"),
                user.map_elements(
                    _lookup(feats.pagerank, "u:", 0.0), return_dtype=pl.Float64
                ).alias("graph_user_pagerank"),
                host.map_elements(
                    _lookup(feats.pagerank, "m:", 0.0), return_dtype=pl.Float64
                ).alias("graph_host_pagerank"),
                user.map_elements(
                    _lookup(feats.clustering, "u:", 0.0), return_dtype=pl.Float64
                ).alias("graph_user_clustering"),
                user.map_elements(_lookup(feats.community, "u:", -1), return_dtype=pl.Float64)
                .cast(pl.Int64)
                .alias("graph_user_community"),
                user.map_elements(
                    _embedding(feats.embeddings, zero_embedding),
                    return_dtype=pl.List(pl.Float64),
                ).alias("graph_user_embedding"),
            )
        )
    return pl.concat(per_day).lazy() if per_day else events
