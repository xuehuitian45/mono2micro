import json
import os


def load_context_trace(trace_path):
    with open(trace_path) as f:
        return json.load(f)


def calculate_bcs(trace_path):
    data = load_context_trace(trace_path)
    bcs_result = {}
    for use_case_name, chains in data.items():
        for chain in chains:
            for chain_node in chain:
                if chain_node not in bcs_result:
                    bcs_result[chain_node] = set()

                bcs_result[chain_node].add(use_case_name)
        if 'Root' not in bcs_result:
            bcs_result['Root'] = set()
        bcs_result['Root'].add(use_case_name)

    return {key: list(value) for key, value in bcs_result.items()}


def main(trace_path, result_path):
    bcs_result = calculate_bcs(trace_path)

    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(bcs_result, f, indent=4)


if __name__ == '__main__':
    main(r"C:\Users\13069\Desktop\Mono2Micro\mono2micro_output\context_traces.json", r"C:\Users\13069\Desktop\Mono2Micro\mono2micro_output\bcs_per_class.json")