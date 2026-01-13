import os

class Config:
    data_folder = r"C:\Users\13069\Desktop\Mono2Micro\data\daytrader\mono2micro_input"
    result_folder = r"C:\Users\13069\Desktop\Mono2Micro\data\daytrader\my_mono2micro_output"
    context_trace_path = os.path.join(result_folder, "context_trace.json")
    bcs_per_path = os.path.join(result_folder, "bcs_per_class.json")
    causal_relations_path = os.path.join(result_folder, "causal_relations.json")
    correlation_path = os.path.join(result_folder, "correlations_relations.json")
    runtime_call_volume_path = os.path.join(result_folder, "runtime_call_volume.json")

    final_matrix_path = os.path.join(result_folder, "final_matrix.npy")
    icp_matrix_path = os.path.join(result_folder, "icp_matrix.npy")
    icr_matrix_path = os.path.join(result_folder, "icr_matrix.npy")
    dcp_matrix_path = os.path.join(result_folder, "dcp_matrix.npy")
    dcr_matrix_path = os.path.join(result_folder, "dcr_matrix.npy")
    id_to_class_map_path = os.path.join(result_folder, "id_to_class_map.json")

    load_existing_numpy = False