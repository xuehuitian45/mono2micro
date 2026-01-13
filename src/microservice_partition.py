import numpy as np
from typing import List, Dict, Tuple
from sklearn.cluster import AgglomerativeClustering

class Mono2MicroClustering:
    def __init__(self, similarity_matrix: np.ndarray):
        self.sim_matrix = similarity_matrix
        self.num_classes = similarity_matrix.shape[0]
        self.clusters: Dict[int, List[int]] = {i: [i] for i in range(self.num_classes)}
        self.current_cluster_ids = list(self.clusters.keys())

    def _calculate_cluster_similarity(self, cluster1_id: int, cluster2_id: int) -> float:
        cluster1 = self.clusters[cluster1_id]
        cluster2 = self.clusters[cluster2_id]

        total_sim = 0.0
        for c_im in cluster1:
            for c_jn in cluster2:
                total_sim += self.sim_matrix[c_im, c_jn]

        cluster_size_product = len(cluster1) * len(cluster2)
        return total_sim / cluster_size_product if cluster_size_product != 0 else 0.0

    def _find_most_similar_clusters(self) -> Tuple[int, int]:
        max_sim = -1.0
        target_pair = (0, 0)

        cluster_ids = self.current_cluster_ids
        for i in range(len(cluster_ids)):
            for j in range(i + 1, len(cluster_ids)):
                cluster_a_id = cluster_ids[i]
                cluster_b_id = cluster_ids[j]
                current_sim = self._calculate_cluster_similarity(cluster_a_id, cluster_b_id)

                if current_sim > max_sim:
                    max_sim = current_sim
                    target_pair = (cluster_a_id, cluster_b_id)

        return target_pair

    def cluster(self, target_num_clusters: int) -> Tuple[Dict[int, List[int]], List[int]]:
        self.clusters: Dict[int, List[int]] = {i: [i] for i in range(self.num_classes)}
        self.current_cluster_ids = list(self.clusters.keys())
        if target_num_clusters == self.num_classes:
            cluster_mapping = [cid for cid in range(self.num_classes)]
            return self.clusters.copy(), cluster_mapping

        while len(self.current_cluster_ids) > target_num_clusters:
            cluster_a_id, cluster_b_id = self._find_most_similar_clusters()

            cluster_a = self.clusters[cluster_a_id]
            cluster_b = self.clusters[cluster_b_id]
            cluster_a.extend(cluster_b)
            self.clusters[cluster_a_id] = cluster_a

            del self.clusters[cluster_b_id]
            self.current_cluster_ids.remove(cluster_b_id)

        cluster_mapping = [0] * self.num_classes
        for cluster_id, class_indices in self.clusters.items():
            for cls_idx in class_indices:
                cluster_mapping[cls_idx] = cluster_id

        return self.clusters.copy(), cluster_mapping


class KMeansPartition:
    def __init__(self, similarity_matrix: np.array):
        self.sim_matrix = (similarity_matrix - np.min(similarity_matrix)) / (np.max(similarity_matrix) - np.min(similarity_matrix))
        self.sim_matrix = ( self.sim_matrix +  self.sim_matrix.T) / 2
        self.sim_matrix = 1 - self.sim_matrix
        np.fill_diagonal(self.sim_matrix, 0)

    def cluster(self, target_num_clusters: int) -> Tuple[Dict[int, List[int]], List[int]]:
        cluster = AgglomerativeClustering(
            n_clusters=target_num_clusters,
            metric='precomputed',
            linkage='average'
        )
        labels = cluster.fit_predict(self.sim_matrix)
        clusters = {}
        for i in range(target_num_clusters):
            clusters[i] = np.where(labels == i)[0].tolist()

        return clusters, labels.tolist()