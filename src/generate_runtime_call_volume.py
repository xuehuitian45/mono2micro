import json
import os
import re


def parse_single_file(file_path, result):
    with open(file_path, "r", encoding="utf-8") as f:
        file_lines = f.readlines()

    use_case_name = file_lines[0].strip().split(',')[1]

    if use_case_name == 'Unknown':
        return result

    for line in file_lines:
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
                caller_name = match.group(1).strip()
                callee_name = match.group(2).strip()

                if (caller_name, callee_name) not in result:
                    result[(caller_name, callee_name)] = 0

                result[(caller_name, callee_name)] += 1

def main(folder_path, result_path):
    result = {}
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        if os.path.isfile(file_path):
            parse_single_file(file_path, result)

    os.makedirs(os.path.dirname(result_path), exist_ok=True)

    result = {f"{caller}--{called}": cnt for (caller, called), cnt in result.items()}

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)


if __name__ == "__main__":
    main(r'C:\Users\13069\Desktop\Mono2Micro\data\daytrader\mono2micro_input',
         r'C:\Users\13069\Desktop\Mono2Micro\mono2micro_output\runtime_call_volume.json')



