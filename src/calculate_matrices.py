import json
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.config import Config


def load_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_dcr_row(i, classes, bcs_per_class, causal_relations):
    n = len(classes)
    row = np.zeros(n)

    for j in range(n):
        if i == j:
            continue

        cnt = 0
        for _, relations in causal_relations.items():
            for relation in relations:
                if relation[0] == classes[i] and relation[1] == classes[j]:
                    cnt += 1
                    break

        union_list = set(bcs_per_class[classes[i]]) | set(bcs_per_class[classes[j]])
        row[j] = cnt / len(union_list) if union_list else 0

    return i, row


def compute_icr_row(i, classes, bcs_per_class, correlation_relations):
    n = len(classes)
    row = np.zeros(n)

    for j in range(n):
        if i == j:
            continue

        cnt = 0
        for _, relations in correlation_relations.items():
            for relation in relations:
                if relation[0] == classes[i] and relation[1] == classes[j]:
                    cnt += 1
                    break

        union_list = set(bcs_per_class[classes[i]]) | set(bcs_per_class[classes[j]])
        row[j] = cnt / len(union_list) if union_list else 0

    return i, row


def compute_dcp_row(i, classes, causal_relations):
    n = len(classes)
    row = np.zeros(n)

    for j in range(n):
        if i == j:
            continue

        cnt = 0
        for k in range(n):
            if k == i or k == j:
                continue

            for _, relations in causal_relations.items():
                flag1 = flag2 = False
                for relation in relations:
                    if relation[0] == classes[i] and relation[1] == classes[k]:
                        flag1 = True
                    if relation[0] == classes[j] and relation[1] == classes[k]:
                        flag2 = True
                    if flag1 and flag2:
                        cnt += 1
                        break
                if flag1 and flag2:
                    break

        denom = (n - 2) * len(causal_relations)
        row[j] = cnt / denom if denom > 0 else 0

    return i, row


def compute_icp_row(i, classes, correlation_relations):
    n = len(classes)
    row = np.zeros(n)

    for j in range(n):
        if i == j:
            continue

        cnt = 0
        for k in range(n):
            if k == i or k == j:
                continue

            for _, relations in correlation_relations.items():
                flag1 = flag2 = False
                for relation in relations:
                    if relation[0] == classes[i] and relation[1] == classes[k]:
                        flag1 = True
                    if relation[0] == classes[j] and relation[1] == classes[k]:
                        flag2 = True
                    if flag1 and flag2:
                        cnt += 1
                        break
                if flag1 and flag2:
                    break

        denom = (n - 2) * len(correlation_relations)
        row[j] = cnt / denom if denom > 0 else 0

    return i, row


class MatrixCalculator:

    def __init__(self, config: Config):
        self.bcs_per_class = load_json(config.bcs_per_path)
        self.causal_relations = load_json(config.causal_relations_path)
        self.context_trace_path = load_json(config.context_trace_path)
        self.correlations_relations = load_json(config.correlation_path)
        self.runtime_call_volume = load_json(config.runtime_call_volume_path)

        self.classes = list(set(self.bcs_per_class.keys()))
        self.id_class_map = {i: c for i, c in enumerate(self.classes)}
        self.class_id_map = {c: i for i, c in enumerate(self.classes)}

        self.dcr_matrix = None
        self.icr_matrix = None
        self.dcp_matrix = None
        self.icp_matrix = None
        self.final_matrix = None

    def _parallel_matrix(self, row_func, *args):
        n = len(self.classes)
        matrix = np.zeros((n, n))

        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = [
                executor.submit(row_func, i, *args)
                for i in range(n)
            ]

            for future in as_completed(futures):
                i, row = future.result()
                matrix[i] = row

        return matrix

    def calculate_dcr_matrix(self):
        return self._parallel_matrix(
            compute_dcr_row,
            self.classes,
            self.bcs_per_class,
            self.causal_relations
        )

    def calculate_icr_matrix(self):
        return self._parallel_matrix(
            compute_icr_row,
            self.classes,
            self.bcs_per_class,
            self.correlations_relations
        )

    def calculate_dcp_matrix(self):
        return self._parallel_matrix(
            compute_dcp_row,
            self.classes,
            self.causal_relations
        )

    def calculate_icp_matrix(self):
        return self._parallel_matrix(
            compute_icp_row,
            self.classes,
            self.correlations_relations
        )

    def calculate_matrices(self):
        self.dcr_matrix = self.calculate_dcr_matrix()
        print("Finish DCR Calculation")
        self.icr_matrix = self.calculate_icr_matrix()
        print("Finish ICR Calculation")
        self.dcp_matrix = self.calculate_dcp_matrix()
        print("Finish DCP Calculation")
        self.icp_matrix = self.calculate_icp_matrix()
        print("Finish ICP Calculation")

        self.final_matrix = (
                self.dcr_matrix
                + self.icr_matrix
                + self.dcp_matrix
                + self.icp_matrix
        )

        return (
            self.dcr_matrix,
            self.icr_matrix,
            self.dcp_matrix,
            self.icp_matrix,
            self.final_matrix,
            self.id_class_map
        )
