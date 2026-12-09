#!/usr/bin/env python3
"""
分析PSOR图中的所有路径，计算每条路径的概率和累积奖励
"""

import os
import json
import argparse
from collections import defaultdict
from itertools import islice
import numpy as np

from dataset import iter_annotations, load_categories


class PSORPathAnalyzer:
    def __init__(self, data, categories):
        self.data = data
        self.categories = categories
        self.annotations = data["annotations"]
        self.image_name = data["image"]

        # 构建树结构
        self.tree = {}
        for sample in data["psor_samples"]:
            condition = tuple(sample["condition"])
            self.tree[condition] = {
                "parent_weight": sample.get("parent_weight", 1.0),
                "max_reward": sample.get("max_reward", 0.0),
                "optimal_index": sample.get("optimal_index", 0),
                "groundtruth": sample["groundtruth"]
            }

        self.all_paths = []
        self.optimal_path = None

    def get_category_name(self, anno_idx):
        """获取对象类别名称"""
        if anno_idx == "end":
            return "END"
        return self.categories[self.annotations[anno_idx]["category_id"]]

    def find_all_paths(self):
        """找到所有从根到END的路径"""
        paths = []

        def dfs(condition, current_path, cumulative_prob, cumulative_reward):
            """深度优先搜索所有路径"""
            if condition not in self.tree:
                return

            node = self.tree[condition]

            for i, child_info in enumerate(node["groundtruth"]):
                anno_idx = child_info["anno_idx"]
                action_reward = child_info["action_reward"]
                weight = child_info.get("weight", 1.0)

                # 计算新的累积值
                new_prob = cumulative_prob * weight
                new_reward = cumulative_reward + action_reward

                # 记录这一步
                step = {
                    "anno_idx": anno_idx,
                    "category": self.get_category_name(anno_idx),
                    "action_reward": action_reward,
                    "weight": weight,
                    "is_optimal": (i == node["optimal_index"])
                }

                new_path = current_path + [step]

                if anno_idx == "end":
                    # 到达终点，记录完整路径
                    paths.append({
                        "path": new_path,
                        "probability": new_prob,
                        "cumulative_reward": new_reward,
                        "length": len(new_path) - 1,  # 不算END
                        "is_optimal": all(s["is_optimal"] for s in new_path)
                    })
                else:
                    # 继续搜索
                    child_condition = condition + (anno_idx,)
                    dfs(child_condition, new_path, new_prob, new_reward)

        # 从根节点开始搜索
        dfs((), [], 1.0, 0.0)

        self.all_paths = sorted(paths, key=lambda x: x["cumulative_reward"], reverse=True)

        # 找到最优路径
        for path in self.all_paths:
            if path["is_optimal"]:
                self.optimal_path = path
                break

        return self.all_paths

    def print_path(self, path_info, index=None):
        """打印单条路径信息"""
        path = path_info["path"]
        prob = path_info["probability"]
        reward = path_info["cumulative_reward"]
        is_optimal = path_info["is_optimal"]

        prefix = f"路径 {index}: " if index is not None else ""
        optimal_mark = " ⭐ [OPTIMAL]" if is_optimal else ""

        print(f"\n{prefix}{'='*60}{optimal_mark}")
        print(f"累积奖励: {reward:.4f}")
        print(f"路径概率: {prob:.6f} ({prob*100:.4f}%)")
        print(f"序列长度: {path_info['length']} 个对象")
        print(f"\n序列:")

        for i, step in enumerate(path):
            if step["anno_idx"] == "end":
                print(f"  └─> {step['category']}")
                print(f"      动作奖励: {step['action_reward']:.4f}, "
                      f"权重: {step['weight']:.4f}")
            else:
                print(f"  {i+1}. {step['category']} (idx: {step['anno_idx']})")
                print(f"      动作奖励: {step['action_reward']:.4f}, "
                      f"权重: {step['weight']:.4f}, "
                      f"{'✓ 最优' if step['is_optimal'] else '  备选'}")

    def print_summary(self):
        """打印路径统计摘要"""
        if not self.all_paths:
            print("没有找到任何路径！")
            return

        print("\n" + "="*70)
        print(f"PSOR路径分析: {self.image_name}")
        print("="*70)

        print(f"\n总路径数: {len(self.all_paths)}")

        # 统计信息
        total_prob = sum(p["probability"] for p in self.all_paths)
        max_reward = max(p["cumulative_reward"] for p in self.all_paths)
        min_reward = min(p["cumulative_reward"] for p in self.all_paths)
        avg_reward = np.mean([p["cumulative_reward"] for p in self.all_paths])

        print(f"\n概率统计:")
        print(f"  总概率和: {total_prob:.6f} (理论上应该=1.0)")
        print(f"  概率归一化: {'✓ 正常' if abs(total_prob - 1.0) < 0.01 else '⚠ 异常'}")

        print(f"\n奖励统计:")
        print(f"  最大累积奖励: {max_reward:.4f}")
        print(f"  最小累积奖励: {min_reward:.4f}")
        print(f"  平均累积奖励: {avg_reward:.4f}")

        if self.optimal_path:
            print(f"\n最优路径:")
            print(f"  累积奖励: {self.optimal_path['cumulative_reward']:.4f}")
            print(f"  概率: {self.optimal_path['probability']:.6f} ({self.optimal_path['probability']*100:.4f}%)")
            print(f"  长度: {self.optimal_path['length']} 个对象")

        # 路径长度分布
        length_dist = defaultdict(int)
        for path in self.all_paths:
            length_dist[path["length"]] += 1

        print(f"\n路径长度分布:")
        for length in sorted(length_dist.keys()):
            count = length_dist[length]
            print(f"  长度 {length}: {count} 条路径 ({count/len(self.all_paths)*100:.2f}%)")

    def print_top_paths(self, n=10):
        """打印奖励最高的N条路径"""
        print(f"\n{'='*70}")
        print(f"Top {min(n, len(self.all_paths))} 路径 (按累积奖励排序)")
        print('='*70)

        for i, path_info in enumerate(self.all_paths[:n], 1):
            self.print_path(path_info, index=i)

    def export_to_json(self, output_path):
        """导出路径分析结果到JSON"""
        export_data = {
            "image_name": self.image_name,
            "total_paths": len(self.all_paths),
            "optimal_path": self.optimal_path,
            "all_paths": self.all_paths
        }

        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)

        print(f"\n✓ 路径分析结果已导出到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="分析PSOR图中的所有路径")
    parser.add_argument(
        "--image_name",
        type=str,
        default="000000000001",
        help="图像名称（不含扩展名）"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="assets/dataset/psor.json",
        help="数据集JSON文件路径"
    )
    parser.add_argument(
        "--categories_path",
        type=str,
        default="assets/dataset/categories.json",
        help="类别JSON文件路径"
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="显示前N条最优路径（默认10）"
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="导出结果到JSON文件"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出数据集中的所有图像"
    )
    parser.add_argument(
        "--show_all",
        action="store_true",
        help="显示所有路径（而不仅仅是top N）"
    )

    args = parser.parse_args()

    # 加载数据集
    print(f"正在加载数据集: {args.dataset_path}")
    dataset = iter_annotations(args.dataset_path)
    categories = load_categories(args.categories_path)

    # 列表模式
    if args.list:
        print("\n数据集中的前20个图像:")
        for i, data in enumerate(islice(dataset, 20)):
            n_nodes = len(data["psor_samples"])
            print(f"  {i}: {data['image']:20s} ({n_nodes:3d} nodes)")
        return

    # 查找图像
    image_data = None
    for data in dataset:
        if data["image"] == args.image_name:
            image_data = data
            break

    if image_data is None:
        print(f"❌ 错误: 未找到图像 '{args.image_name}'")
        print(f"提示: 使用 --list 查看所有可用图像")
        return

    # 分析路径
    print(f"\n正在分析图像: {args.image_name}")
    analyzer = PSORPathAnalyzer(image_data, categories)

    print("正在搜索所有可能的路径...")
    paths = analyzer.find_all_paths()
    print(f"✓ 找到 {len(paths)} 条路径")

    # 打印摘要
    analyzer.print_summary()

    # 打印top路径
    if args.show_all:
        analyzer.print_top_paths(len(paths))
    else:
        analyzer.print_top_paths(args.top_n)

    # 导出结果
    if args.export:
        os.makedirs(os.path.dirname(args.export) if os.path.dirname(args.export) else ".", exist_ok=True)
        analyzer.export_to_json(args.export)


if __name__ == "__main__":
    main()
