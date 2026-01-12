import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.config import Config


def load_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


class MatrixCalculator:
    def __init__(self, config: Config):
        self.dcp_matrix = None
        self.dcr_matrix = None
        self.icr_matrix = None
        self.icp_matrix = None
        self.final_matrix = None
        self.bcs_per_class = load_json(config.bcs_per_path)
        self.causal_relations = load_json(config.causal_relations_path)
        self.context_trace_path = load_json(config.context_trace_path)
        self.correlations_relations = load_json(config.correlation_path)
        self.runtime_call_volume = load_json(config.runtime_call_volume_path)
        self.classes = list(set(self.bcs_per_class.keys()))
        self.id_class_map = {index: class_name for index, class_name in enumerate(self.classes)}
        self.class_id_map = {class_name: index for index, class_name in enumerate(self.classes)}
        
        # 预处理数据结构以提高查找效率
        self._preprocess_data()
    
    def _preprocess_data(self):
        """预处理数据为更高效的数据结构"""
        # 将因果关系转换为集合，便于快速查找
        self.causal_relation_set = set()
        for relations in self.causal_relations.values():
            for relation in relations:
                self.causal_relation_set.add((relation[0], relation[1]))
        
        # 将相关关系转换为集合
        self.correlation_relation_set = set()
        for relations in self.correlations_relations.values():
            for relation in relations:
                self.correlation_relation_set.add((relation[0], relation[1]))
        
        # 预计算每个类的 BCs 集合
        self.bcs_sets = {cls: set(self.bcs_per_class[cls]) for cls in self.classes}

    def calculate_matrices(self):
        """并行计算所有矩阵"""
        # 准备共享数据用于并行处理
        shared_data = {
            'classes': self.classes,
            'class_id_map': self.class_id_map,
            'bcs_sets': self.bcs_sets,
            'causal_relation_set': self.causal_relation_set,
            'correlation_relation_set': self.correlation_relation_set,
            'causal_relations': self.causal_relations,
            'correlations_relations': self.correlations_relations,
        }
        
        # 并行计算四个矩阵
        with ProcessPoolExecutor() as executor:
            futures = {
                executor.submit(_calculate_dcr_matrix_parallel, shared_data): 'dcr',
                executor.submit(_calculate_icr_matrix_parallel, shared_data): 'icr',
                executor.submit(_calculate_dcp_matrix_parallel, shared_data): 'dcp',
                executor.submit(_calculate_icp_matrix_parallel, shared_data): 'icp',
            }
            
            results = {}
            for future in as_completed(futures):
                matrix_type = futures[future]
                results[matrix_type] = future.result()
                print(f"完成 {matrix_type.upper()} 矩阵计算")
        
        self.dcr_matrix = results['dcr']
        self.icr_matrix = results['icr']
        self.dcp_matrix = results['dcp']
        self.icp_matrix = results['icp']
        self.final_matrix = self.dcr_matrix + self.icr_matrix + self.dcp_matrix + self.icp_matrix
        return self.dcr_matrix, self.icr_matrix, self.dcp_matrix, self.icp_matrix, self.final_matrix, self.id_class_map

    def calculate_dcr_matrix(self):
        """计算 DCR 矩阵（保留原方法以兼容）"""
        return _calculate_dcr_matrix_parallel({
            'classes': self.classes,
            'class_id_map': self.class_id_map,
            'bcs_sets': self.bcs_sets,
            'causal_relation_set': self.causal_relation_set,
            'correlation_relation_set': self.correlation_relation_set,
            'causal_relations': self.causal_relations,
            'correlations_relations': self.correlations_relations,
        })

    def calculate_icr_matrix(self):
        """计算 ICR 矩阵（保留原方法以兼容）"""
        return _calculate_icr_matrix_parallel({
            'classes': self.classes,
            'class_id_map': self.class_id_map,
            'bcs_sets': self.bcs_sets,
            'causal_relation_set': self.causal_relation_set,
            'correlation_relation_set': self.correlation_relation_set,
            'causal_relations': self.causal_relations,
            'correlations_relations': self.correlations_relations,
        })

    def calculate_dcp_matrix(self):
        """计算 DCP 矩阵（保留原方法以兼容）"""
        return _calculate_dcp_matrix_parallel({
            'classes': self.classes,
            'class_id_map': self.class_id_map,
            'bcs_sets': self.bcs_sets,
            'causal_relation_set': self.causal_relation_set,
            'correlation_relation_set': self.correlation_relation_set,
            'causal_relations': self.causal_relations,
            'correlations_relations': self.correlations_relations,
        })

    def calculate_icp_matrix(self):
        """计算 ICP 矩阵（保留原方法以兼容）"""
        return _calculate_icp_matrix_parallel({
            'classes': self.classes,
            'class_id_map': self.class_id_map,
            'bcs_sets': self.bcs_sets,
            'causal_relation_set': self.causal_relation_set,
            'correlation_relation_set': self.correlation_relation_set,
            'causal_relations': self.causal_relations,
            'correlations_relations': self.correlations_relations,
        })


def _calculate_dcr_matrix_row(args):
    """计算 DCR 矩阵的一行（用于并行处理）"""
    i, classes, causal_relations, bcs_sets = args
    n = len(classes)
    row = np.zeros(n)
    
    for j in range(n):
        if i == j:
            continue
        class_i, class_j = classes[i], classes[j]
        
        # 统计有多少个 trace 包含 (i->j) 的关系
        cnt = 0
        for relations in causal_relations.values():
            for relation in relations:
                if relation[0] == class_i and relation[1] == class_j:
                    cnt += 1
                    break
        
        # 计算并集
        union_size = len(bcs_sets[class_i] | bcs_sets[class_j])
        row[j] = cnt / union_size if union_size > 0 else 0
    
    return i, row


def _calculate_dcr_matrix_parallel(shared_data):
    """并行计算 DCR 矩阵"""
    classes = shared_data['classes']
    causal_relations = shared_data['causal_relations']
    bcs_sets = shared_data['bcs_sets']
    n = len(classes)
    
    dcr_matrix = np.zeros((n, n))
    
    # 并行计算每一行
    with ProcessPoolExecutor() as executor:
        args_list = [(i, classes, causal_relations, bcs_sets) for i in range(n)]
        futures = {executor.submit(_calculate_dcr_matrix_row, args): args[0] for args in args_list}
        
        for future in as_completed(futures):
            i, row = future.result()
            dcr_matrix[i] = row
    
    return dcr_matrix


def _calculate_icr_matrix_row(args):
    """计算 ICR 矩阵的一行（用于并行处理）"""
    i, classes, correlations_relations, bcs_sets = args
    n = len(classes)
    row = np.zeros(n)
    
    for j in range(n):
        if i == j:
            continue
        class_i, class_j = classes[i], classes[j]
        
        # 统计有多少个 trace 包含 (i->j) 的相关关系
        cnt = 0
        for relations in correlations_relations.values():
            for relation in relations:
                if relation[0] == class_i and relation[1] == class_j:
                    cnt += 1
                    break
        
        # 计算并集
        union_size = len(bcs_sets[class_i] | bcs_sets[class_j])
        row[j] = cnt / union_size if union_size > 0 else 0
    
    return i, row


def _calculate_icr_matrix_parallel(shared_data):
    """并行计算 ICR 矩阵"""
    classes = shared_data['classes']
    correlations_relations = shared_data['correlations_relations']
    bcs_sets = shared_data['bcs_sets']
    n = len(classes)
    
    icr_matrix = np.zeros((n, n))
    
    # 并行计算每一行
    with ProcessPoolExecutor() as executor:
        args_list = [(i, classes, correlations_relations, bcs_sets) for i in range(n)]
        futures = {executor.submit(_calculate_icr_matrix_row, args): args[0] for args in args_list}
        
        for future in as_completed(futures):
            i, row = future.result()
            icr_matrix[i] = row
    
    return icr_matrix


def _calculate_dcp_matrix_row(args):
    """计算 DCP 矩阵的一行（用于并行处理）"""
    i, classes, causal_relations, num_classes, num_traces = args
    n = len(classes)
    row = np.zeros(n)
    
    for j in range(n):
        if i == j:
            continue
        
        cnt = 0
        for k in range(num_classes):
            if i == k or j == k:
                continue
            
            # 对于每个 trace，检查是否同时存在 (i->k) 和 (j->k) 的关系
            for relations in causal_relations.values():
                flag1 = False
                flag2 = False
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
        
        denominator = (num_classes - 2) * num_traces
        row[j] = cnt / denominator if denominator > 0 else 0.0
    
    return i, row


def _calculate_dcp_matrix_parallel(shared_data):
    """并行计算 DCP 矩阵"""
    classes = shared_data['classes']
    causal_relations = shared_data['causal_relations']
    n = len(classes)
    num_traces = len(causal_relations.keys())
    
    dcp_matrix = np.zeros((n, n))
    
    # 并行计算每一行
    with ProcessPoolExecutor() as executor:
        args_list = [(i, classes, causal_relations, n, num_traces) for i in range(n)]
        futures = {executor.submit(_calculate_dcp_matrix_row, args): args[0] for args in args_list}
        
        for future in as_completed(futures):
            i, row = future.result()
            dcp_matrix[i] = row
    
    return dcp_matrix


def _calculate_icp_matrix_row(args):
    """计算 ICP 矩阵的一行（用于并行处理）"""
    i, classes, correlations_relations, num_classes, num_traces = args
    n = len(classes)
    row = np.zeros(n)
    
    for j in range(n):
        if i == j:
            continue
        
        cnt = 0
        for k in range(num_classes):
            if i == k or j == k:
                continue
            
            # 对于每个 trace，检查是否同时存在 (i->k) 和 (j->k) 的相关关系
            for relations in correlations_relations.values():
                flag1 = False
                flag2 = False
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
        
        denominator = (num_classes - 2) * num_traces
        row[j] = cnt / denominator if denominator > 0 else 0.0
    
    return i, row


def _calculate_icp_matrix_parallel(shared_data):
    """并行计算 ICP 矩阵"""
    classes = shared_data['classes']
    correlations_relations = shared_data['correlations_relations']
    n = len(classes)
    num_traces = len(correlations_relations.keys())
    
    icp_matrix = np.zeros((n, n))
    
    # 并行计算每一行
    with ProcessPoolExecutor() as executor:
        args_list = [(i, classes, correlations_relations, n, num_traces) for i in range(n)]
        futures = {executor.submit(_calculate_icp_matrix_row, args): args[0] for args in args_list}
        
        for future in as_completed(futures):
            i, row = future.result()
            icp_matrix[i] = row
    
    return icp_matrix
