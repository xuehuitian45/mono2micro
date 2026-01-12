import json
import re
import os

class CallTreeNode:
    """函数调用树节点类（仅保留函数名）"""

    def __init__(self, func_name):
        self.value = func_name  # 仅存储函数名作为节点值
        self.children = []  # 子节点列表

    def add_child(self, child_node):
        """添加子节点"""
        self.children.append(child_node)

    def __repr__(self):
        """便于调试的节点打印格式"""
        return f"CallTreeNode('{self.value}')"


def build_call_tree(log_lines):
    """
    从日志行列表构建函数调用树
    :param log_lines: 日志行列表（每行是一条调用日志）
    :return: 构建好的根节点（Root）
    """
    # 初始化根节点和调用栈（栈顶始终是当前正在执行的函数节点）
    root = CallTreeNode("Root")
    call_stack = [root]

    for line in log_lines:
        line = line.strip()
        if not line:
            continue

        parts = line.split(',')
        if len(parts) < 3:
            continue
        action_desc = parts[2]

        if "calls" in action_desc:
            match = re.match(r"(.+?) calls (.+)", action_desc)
            if match:
                # 提取调用方和被调用方函数名
                caller_name = match.group(1).strip()
                callee_name = match.group(2).strip()

                if call_stack[-1].value == caller_name:
                    callee_node = CallTreeNode(callee_name)
                    call_stack[-1].add_child(callee_node)
                    call_stack.append(callee_node)

        # 处理 "A returns to B" 动作（函数返回）
        elif "returns to" in action_desc:
            match = re.match(r"(.+?) returns to (.+)", action_desc)
            if match:
                returner_name = match.group(1).strip()
                caller_name = match.group(2).strip()

                if call_stack and call_stack[-1].value == returner_name:
                    call_stack.pop()

    return root


def find_all_call_chains(node, current_chain, all_chains):
    """
    递归遍历所有根到叶子的调用链
    :param node: 当前节点
    :param current_chain: 当前调用链（列表）
    :param all_chains: 存储所有调用链的列表
    """
    if node is None:
        return

    current_chain.append(node.value)

    if not node.children:
        all_chains.append(current_chain.copy())
    else:
        for child in node.children:
            find_all_call_chains(child, current_chain, all_chains)

    current_chain.pop()


def deduplicate_call_chains(all_chains):
    """
    对调用链进行去重，并移除每个调用链开头的 'Root'
    :param all_chains: 原始调用链列表（列表的列表）
    :return: 去重且移除开头Root的调用链列表
    """
    # 第一步：去重
    unique_chains_set = set(tuple(chain) for chain in all_chains)
    unique_chains = [list(chain) for chain in unique_chains_set]

    # 第二步：移除每个调用链开头的 'Root'
    processed_chains = []
    for chain in unique_chains:
        # 判断第一个元素是否是 'Root'，如果是则删除
        if chain and chain[0] == 'Root':
            processed_chain = chain[1:]  # 从第二个元素开始保留
        else:
            processed_chain = chain  # 没有Root则保持原样
        processed_chains.append(processed_chain)

    # 第三步：排序（按长度升序，再按内容字典序）
    processed_chains.sort(key=lambda x: (len(x), x))
    return processed_chains


def analyze_single_file(file_path):
    with open(file_path) as f:
        log_lines = f.readlines()

    root_node = build_call_tree(log_lines)

    all_call_chains = []
    find_all_call_chains(root_node, [], all_call_chains)
    all_call_chains = deduplicate_call_chains(all_call_chains)
    use_case_name = log_lines[0].strip().split(',')[1]
    return use_case_name, all_call_chains


def main(folder_path, result_path):
    results = {}
    for file_path in os.listdir(folder_path):
        if file_path.endswith(".txt"):
            use_case_name, call_chains = analyze_single_file(os.path.join(folder_path, file_path))
            if use_case_name == 'Unknown':
                continue
            if use_case_name not in results:
                results[use_case_name] = []
            results[use_case_name].extend(call_chains)

    for key, value in results.items():
        unique_value = deduplicate_call_chains(value)
        results[key] = unique_value

    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main(r"/data/daytrader/mono2micro_input", "./mono2micro_output/context_traces.json")