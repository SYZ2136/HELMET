#!/usr/bin/env python3
"""
收集长文能力评估yaml文件中的配置属性
"""

import os
import yaml
from pathlib import Path
import json

# 目标yaml文件
TARGET_FILES = [
    "cite.yaml", "rag.yaml", "recall.yaml", "rerank.yaml",
    "cite_short.yaml", "rag_short.yaml", "recall_short.yaml", "rerank_short.yaml"
]

# 关注的属性
ATTRIBUTES = ["input_max_length", "datasets", "generation_max_length", "test_files", "demo_files"]


def parse_value(value):
    """将逗号分隔的字符串转换为列表"""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [value]


def collect_yaml_attributes():
    """收集所有yaml文件的属性"""
    config_dir = Path(__file__).parent
    result = {attr: [] for attr in ATTRIBUTES}

    for yaml_file in TARGET_FILES:
        yaml_path = config_dir / yaml_file
        if not yaml_path.exists():
            print(f"Warning: {yaml_file} not found, skipping.")
            continue

        print(f"\nProcessing: {yaml_file}")
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)

        n = -1
        for attr in ATTRIBUTES:
            if attr in data:
                values = parse_value(data[attr])
                n = max(n, len(values))
                if len(values) < n:
                    values = values + [""] * (n - len(values))
                result[attr].extend(values)
                print(f"  {attr}: {values}")

    return result


def main():
    result = collect_yaml_attributes()

    print("\n" + "=" * 80)
    print("汇总结果:")
    print("=" * 80)

    subsets = []
    for i in range(len(result["input_max_length"])):
        if result["input_max_length"][i] in ["8192", "16384"]:
            continue
        try:
            tmp = json.load(open("../"+result["test_files"][i]))
        except:
            tmp = [json.loads(line) for line in open("../"+result["test_files"][i])]
        subsets.append({
            "datasets": result["datasets"][i],
            "input_max_length": int(result["input_max_length"][i]),
            "generation_max_length": int(result["generation_max_length"][i]),
            "test_files": result["test_files"][i],
            "demo_files": result["demo_files"][i],
            "eval_size": len(tmp),
        })

    subsets = sorted(subsets, key=lambda x: (x["input_max_length"], x["datasets"]))
    with open("eval_set.json", "w") as f:
        json.dump(subsets, f, ensure_ascii=False, indent=4)
    # print(len(subsets))
    # for s in subsets:
    #     print(s)


if __name__ == "__main__":
    main()
