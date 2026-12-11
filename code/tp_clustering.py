from dataclasses import dataclass

import numpy as np


def tp_similarity(query_tp, tp_matrix):
    min_sum = np.sum(np.minimum(tp_matrix, query_tp), axis=1)
    max_sum = np.sum(np.maximum(tp_matrix, query_tp), axis=1)
    max_sum = np.where(max_sum == 0, 1e-6, max_sum)
    return min_sum / max_sum


def tp_distances_to(query_tp, tp_matrix):
    return 1.0 - tp_similarity(query_tp, tp_matrix)


def pairwise_tp_distances(vectors, progress=None):
    vectors = np.asarray(vectors, dtype=np.float32)
    if (vectors.ndim != 2 or len(vectors) == 0 or
            not np.isfinite(vectors).all() or np.any(vectors < 0) or
            np.any(np.max(vectors, axis=1) == 0)):
        raise ValueError('TP cần là ma trận hữu hạn, không âm và mỗi ảnh có TP khác 0.')
    distances = np.empty((len(vectors), len(vectors)), dtype=np.float32)
    for row, vector in enumerate(vectors):
        distances[row] = tp_distances_to(vector, vectors)
    np.fill_diagonal(distances, 0)
    return distances


@dataclass
class ClusterModel:
    medoid_rows: np.ndarray
    labels: np.ndarray
    cost: float
    iterations: int


def assign_clusters(distances, medoid_rows):
    labels = np.argmin(distances[:, medoid_rows], axis=1)
    labels[medoid_rows] = np.arange(len(medoid_rows))
    return labels


def fit_kmedoids(distances, n_clusters, seed=0, max_iter=100, initial=None):
    n = len(distances)
    if initial is None:
        medoids = np.random.default_rng(seed).choice(n, n_clusters, replace=False)
    else:
        medoids = np.asarray(initial, dtype=np.int64).copy()

    for iteration in range(1, max_iter + 1):
        labels = assign_clusters(distances, medoids)
        updated = medoids.copy()
        for cluster in range(n_clusters):
            members = np.flatnonzero(labels == cluster)
            totals = distances[np.ix_(members, members)].sum(axis=1, dtype=np.float64)
            best = totals.min()
            old_position = np.flatnonzero(members == medoids[cluster])[0]
            if totals[old_position] > best + 1e-12:
                updated[cluster] = members[np.argmin(totals)]
        if np.array_equal(updated, medoids):
            break
        medoids = updated

    labels = assign_clusters(distances, medoids)
    cost = float(distances[np.arange(n), medoids[labels]].sum(dtype=np.float64))
    return ClusterModel(medoids, labels, cost, iteration)


def extend_medoids(distances, medoids, n_clusters):
    chosen = list(map(int, medoids))
    while len(chosen) < n_clusters:
        nearest = distances[:, chosen].min(axis=1)
        nearest[chosen] = -1
        chosen.append(int(np.argmax(nearest)))
    return np.asarray(chosen, dtype=np.int64)


def locate_elbow(cluster_counts, costs, minimum_strength=0.05):
    ks = np.asarray(cluster_counts, dtype=float)
    values = np.asarray(costs, dtype=float)
    if len(ks) < 3 or values[0] - values[-1] <= 1e-12:
        return None, 0.0
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (values - values[-1]) / (values[0] - values[-1])
    gap = 1 - x - y
    position = int(np.argmax(gap))
    strength = float(gap[position])
    if position in (0, len(ks) - 1) or strength < minimum_strength:
        return None, strength
    return int(ks[position]), strength


@dataclass
class TPClusterIndex:
    image_ids: np.ndarray
    labels: np.ndarray
    medoid_ids: np.ndarray
    representatives: np.ndarray

    def __post_init__(self):
        k = len(self.medoid_ids)
        self.cluster_sizes = np.bincount(self.labels, minlength=k)
        self.cluster_by_image = dict(zip(map(int, self.image_ids), map(int, self.labels)))

    def select_clusters(self, query_tp, minimum=100, excluded_ids=()):
        sizes = self.cluster_sizes.copy()
        for image_id in set(excluded_ids):
            cluster = self.cluster_by_image.get(image_id)
            if cluster is not None:
                sizes[cluster] -= 1
        target = min(minimum, int(sizes.sum()))
        order = np.argsort(tp_distances_to(query_tp, self.representatives), kind='stable')
        selected, total = [], 0
        for cluster in order:
            if total >= target:
                break
            if sizes[cluster] == 0:
                continue
            selected.append(int(cluster))
            total += int(sizes[cluster])
        return selected

def cluster_tp(vectors, settings, progress=print):
    k = min(settings['n_clusters'], len(vectors))
    progress(f'Phân cụm TP: K={k}, {len(vectors)} ảnh...')
    distances = pairwise_tp_distances(vectors)
    return fit_kmedoids(distances, k, settings['seed'], settings['max_iter'])


def load_tp_index(database):
    members, medoids = database.load_cluster_data()
    if (not members or not medoids
            or any(row['cluster_id'] is None for row in members)
            or [row['cluster_id'] for row in medoids] != list(range(len(medoids)))):
        raise ValueError('Chưa có đủ dữ liệu cụm. Hãy chạy cap_nhat_du_lieu.bat.')
    return TPClusterIndex(
        np.array([row['id'] for row in members], dtype=np.int64),
        np.array([row['cluster_id'] for row in members], dtype=np.int64),
        np.array([row['id'] for row in medoids], dtype=np.int64),
        np.stack([np.frombuffer(row['tp_blob'], dtype=np.float32) for row in medoids]))
