from src import generate_context_traces, generate_runtime_call_volume, generate_bcs_per_class, generate_causal_relation, \
    generate_correlation_relations
from src.calculate_matrices import MatrixCalculator
from src.config import Config
import numpy as np
import json

from src.microservice_partition import Mono2MicroClustering


def load_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(json_path, data):
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def generate_data(config):
    generate_context_traces.main(config.data_folder, config.context_trace_path)
    generate_runtime_call_volume.main(config.data_folder, config.runtime_call_volume_path)
    generate_bcs_per_class.main(config.context_trace_path, config.bcs_per_path)
    generate_causal_relation.main(config.context_trace_path, config.causal_relations_path)
    generate_correlation_relations.main(config.context_trace_path, config.correlation_path)


def calculate_matrices(config):
    if config.load_existing_numpy:
        return np.load(config.final_matrix_path), load_json(config.id_to_class_map_path)
    matrix_calculator = MatrixCalculator(config)
    dcr_matrix, icr_matrix, dcp_matrix, icp_matrix, final_matrix, id_to_class_map = matrix_calculator.calculate_matrices()
    np.save(config.dcr_matrix_path, dcr_matrix)
    np.save(config.icr_matrix_path, icr_matrix)
    np.save(config.dcp_matrix_path, dcp_matrix)
    np.save(config.icp_matrix_path, icp_matrix)
    np.save(config.final_matrix_path, final_matrix)
    save_json(config.id_to_class_map_path, id_to_class_map)
    return final_matrix, id_to_class_map


def calculate_partition(config, sim_matrix, id_to_class_map):
    clustering = Mono2MicroClustering(similarity_matrix=sim_matrix)
    for i in range(3, 16, 2):
        clusters, class_to_cluster = clustering.cluster(target_num_clusters=i)
        result = {}
        current = 0
        for _, class_indices in clusters.items():
            result[current] = []
            for class_index in class_indices:
                result[current].append(id_to_class_map[str(class_index)])
            current += 1

        print(result)


def main():
    config = Config()
    generate_data(config)
    matrix, id_to_class_map = calculate_matrices(config)
    calculate_partition(config, matrix, id_to_class_map)


if __name__ == "__main__":
    main()
