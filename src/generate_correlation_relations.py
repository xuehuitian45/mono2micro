import json
import os


def load_context_trace(trace_path):
    with open(trace_path) as f:
        return json.load(f)


def calculate_correlation_relations(trace_path):
    data = load_context_trace(trace_path)
    result = {}
    for use_case_name, chains in data.items():
        result[use_case_name] = set()
        for chain in chains:
            for i in range(len(chain)):
                for j in range(i+1, len(chain)):
                    result[use_case_name].add((chain[i], chain[j]))
                    result[use_case_name].add((chain[j], chain[i]))

    return {use_case_name: list(relation) for use_case_name, relation in result.items()}


def main(trace_path, result_path):
    correlation = calculate_correlation_relations(trace_path)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(correlation, f, indent=4)


if __name__ == '__main__':
    main(r'C:\Users\13069\Desktop\Mono2Micro\mono2micro_output\context_traces.json',
         r'C:\Users\13069\Desktop\Mono2Micro\mono2micro_output\correlation_relations.json')
