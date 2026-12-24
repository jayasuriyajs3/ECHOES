"""Modality-isolated clustering for potentially unfamiliar wildlife observations."""

from __future__ import annotations

from typing import Any

import numpy as np

from echoes.investigation.schemas import (
    UnfamiliarClusterSummary,
    UnfamiliarObservationItem,
)


def _average_linkage_cluster_np(dist_matrix: np.ndarray, dist_thresh: float) -> np.ndarray:
    """Pure-NumPy UPGMA average-linkage clustering fallback when scikit-learn is absent."""
    n = dist_matrix.shape[0]
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    while len(clusters) > 1:
        keys = list(clusters.keys())
        best_dist = float("inf")
        best_pair: tuple[int, int] | None = None
        for idx_a in range(len(keys)):
            ka = keys[idx_a]
            ia = clusters[ka]
            for idx_b in range(idx_a + 1, len(keys)):
                kb = keys[idx_b]
                ib = clusters[kb]
                d = float(dist_matrix[np.ix_(ia, ib)].mean())
                if d < best_dist:
                    best_dist = d
                    best_pair = (ka, kb)
        if best_pair is None or best_dist > dist_thresh:
            break
        ka, kb = best_pair
        clusters[ka].extend(clusters.pop(kb))
    labels = np.zeros(n, dtype=int)
    for cid, idxs in enumerate(clusters.values()):
        for idx in idxs:
            labels[idx] = cid
    return labels


def _cluster_single_modality(
    items: list[UnfamiliarObservationItem],
    modality: str,
    similarity_threshold: float,
    min_recurring_size: int = 2,
) -> list[UnfamiliarClusterSummary]:
    """Cluster normalized embeddings strictly within one modality using cosine similarity."""
    if not items:
        return []

    n = len(items)
    mat = np.array([it.embedding for it in items], dtype=np.float64)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    unit_mat = mat / norms
    sim_matrix = np.clip(unit_mat @ unit_mat.T, -1.0, 1.0)
    dist_matrix = np.maximum(0.0, 1.0 - sim_matrix)

    if n == 1:
        labels = np.array([0], dtype=int)
    else:
        dist_thresh = max(1e-4, 1.0 - float(similarity_threshold))
        try:
            from sklearn.cluster import AgglomerativeClustering

            clustering = AgglomerativeClustering(
                n_clusters=None,
                metric="precomputed",
                linkage="average",
                distance_threshold=dist_thresh,
            )
            labels = clustering.fit_predict(dist_matrix)
        except ImportError:
            labels = _average_linkage_cluster_np(dist_matrix, dist_thresh)

    # Sort clusters largest-first, deterministic by first observation_id
    grouped: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        grouped.setdefault(int(lbl), []).append(idx)

    ordered_groups = sorted(
        grouped.values(),
        key=lambda idxs: (-len(idxs), items[idxs[0]].observation_id),
    )

    summaries: list[UnfamiliarClusterSummary] = []
    for c_num, idxs in enumerate(ordered_groups, start=1):
        sub_sims = sim_matrix[np.ix_(idxs, idxs)]
        if len(idxs) > 1:
            tri = sub_sims[np.triu_indices(len(idxs), k=1)]
            mean_sim = float(tri.mean())
            min_sim = float(tri.min())
            # Medoid representative maximizes mean similarity to group members
            rep_local = int(np.argmax(sub_sims.mean(axis=1)))
        else:
            mean_sim = 1.0
            min_sim = 1.0
            rep_local = 0

        rep_item = items[idxs[rep_local]]
        obs_ids = [items[i].observation_id for i in idxs]
        timestamps = [items[i].timestamp for i in idxs]
        is_recurring = len(idxs) >= min_recurring_size

        if is_recurring:
            rec_msg = (
                f"Recurring {modality} cluster of {len(idxs)} potentially unfamiliar observations "
                f"(mean cosine similarity={mean_sim:.3f}); prioritize taxonomic/expert verification and bioacoustic/image comparison."
            )
        else:
            rec_msg = (
                f"Isolated singleton unfamiliar {modality} observation; monitor for future similar detections before field deployment."
            )

        summaries.append(
            UnfamiliarClusterSummary(
                cluster_id=f"{modality}_cluster_{c_num:03d}",
                modality=modality,  # type: ignore[arg-type]
                num_related_observations=len(idxs),
                is_recurring_group=is_recurring,
                mean_cosine_similarity=round(mean_sim, 4),
                min_pairwise_cosine_similarity=round(min_sim, 4),
                observation_ids=obs_ids,
                representative_observation_id=rep_item.observation_id,
                timestamps=timestamps,
                similarity_evidence=(
                    f"Average-linkage cosine clustering (threshold>={similarity_threshold:.2f}) in 1280-D {modality} embedding space; "
                    f"mean pairwise sim={mean_sim:.4f}, min pairwise sim={min_sim:.4f}."
                ),
                investigation_recommendation=rec_msg,
            )
        )
    return summaries


def cluster_unfamiliar_observations(
    observations: list[UnfamiliarObservationItem | dict[str, Any]],
    image_similarity_threshold: float = 0.78,
    audio_similarity_threshold: float = 0.85,
    min_recurring_size: int = 2,
) -> list[UnfamiliarClusterSummary]:
    """Cluster potentially unfamiliar observations separately by modality using cosine similarity.

    Image and audio embeddings reside in independent 1280-D spaces and are never mixed.
    """
    parsed = [
        obs if isinstance(obs, UnfamiliarObservationItem) else UnfamiliarObservationItem(**obs)
        for obs in observations
    ]
    img_items = [it for it in parsed if it.modality == "image"]
    aud_items = [it for it in parsed if it.modality == "audio"]

    clusters: list[UnfamiliarClusterSummary] = []
    clusters.extend(
        _cluster_single_modality(
            img_items,
            modality="image",
            similarity_threshold=image_similarity_threshold,
            min_recurring_size=min_recurring_size,
        )
    )
    clusters.extend(
        _cluster_single_modality(
            aud_items,
            modality="audio",
            similarity_threshold=audio_similarity_threshold,
            min_recurring_size=min_recurring_size,
        )
    )
    return clusters
