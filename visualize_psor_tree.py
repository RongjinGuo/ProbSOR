#!/usr/bin/env python3
"""
可视化完整的PSOR决策树
展示所有可能的分支、奖励和概率
"""

import os
import argparse
from collections import defaultdict
from itertools import islice
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from dataset import iter_annotations, load_categories


def build_tree_structure(psor_samples):
    """构建树结构"""
    tree = {}
    for sample in psor_samples:
        condition = tuple(sample["condition"])
        tree[condition] = {
            "parent_weight": sample.get("parent_weight", 1.0),
            "max_reward": sample.get("max_reward", 0.0),
            "optimal_index": sample.get("optimal_index", 0),
            "groundtruth": sample["groundtruth"]
        }
    return tree


def get_tree_levels(tree):
    """获取树的层级结构"""
    levels = defaultdict(list)

    def traverse(condition, level):
        levels[level].append(condition)
        if condition in tree:
            node = tree[condition]
            for i, child_info in enumerate(node["groundtruth"]):
                anno_idx = child_info["anno_idx"]
                if anno_idx != "end":
                    child_condition = condition + (anno_idx,)
                    if child_condition in tree:
                        traverse(child_condition, level + 1)

    traverse((), 0)
    return levels


def visualize_psor_tree(data, categories, output_path=None, max_depth=4):
    """
    可视化PSOR决策树

    Args:
        data: 数据样本
        categories: 类别字典
        output_path: 输出路径
        max_depth: 最大显示深度
    """
    psor_samples = data["psor_samples"]
    annotations = data["annotations"]
    image_name = data["image"]

    # 构建树结构
    tree = build_tree_structure(psor_samples)
    levels = get_tree_levels(tree)

    # 计算图形大小
    max_level = min(max(levels.keys()), max_depth)
    max_nodes_per_level = max(len(levels[i]) for i in range(max_level + 1))

    fig_width = max(16, max_nodes_per_level * 3)
    fig_height = max(12, (max_level + 1) * 3)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.set_xlim(-1, max_nodes_per_level + 1)
    ax.set_ylim(-1, max_level + 2)
    ax.axis('off')

    # 标题
    plt.title(f'PSOR Decision Tree: {image_name}\n'
              f'(Showing up to depth {max_depth})',
              fontsize=16, fontweight='bold', pad=20)

    # 存储节点位置
    node_positions = {}

    # 绘制每一层
    for level in range(max_level + 1):
        if level not in levels:
            continue

        nodes = levels[level]
        y = max_level - level
        num_nodes = len(nodes)

        for idx, condition in enumerate(nodes):
            if condition not in tree:
                continue

            # 计算x位置
            x = (idx + 1) * (max_nodes_per_level + 1) / (num_nodes + 1)
            node_positions[condition] = (x, y)

            node_data = tree[condition]
            max_reward = node_data["max_reward"]
            optimal_idx = node_data["optimal_index"]

            # 节点信息
            if len(condition) == 0:
                label = "ROOT"
                color = '#FFE5B4'
            else:
                last_anno = condition[-1]
                category = categories[annotations[last_anno]["category_id"]]
                label = f"{category}\n(idx:{last_anno})"
                color = '#B4D7FF'

            # 绘制节点框
            box_width = 1.2
            box_height = 0.6
            box = FancyBboxPatch(
                (x - box_width/2, y - box_height/2),
                box_width, box_height,
                boxstyle="round,pad=0.1",
                edgecolor='black',
                facecolor=color,
                linewidth=2,
                zorder=10
            )
            ax.add_patch(box)

            # 节点文本
            ax.text(x, y + 0.05, label,
                   ha='center', va='center',
                   fontsize=9, fontweight='bold',
                   zorder=11)
            ax.text(x, y - 0.2, f'R={max_reward:.3f}',
                   ha='center', va='center',
                   fontsize=7, color='darkgreen',
                   zorder=11)

            # 绘制到子节点的边
            groundtruth = node_data["groundtruth"]
            for i, child_info in enumerate(groundtruth):
                anno_idx = child_info["anno_idx"]
                action_reward = child_info["action_reward"]
                weight = child_info.get("weight", 1.0)

                is_optimal = (i == optimal_idx)

                if anno_idx == "end":
                    # 终止节点
                    end_x = x + 0.3
                    end_y = y - 0.8

                    # 绘制终止标记
                    circle = plt.Circle((end_x, end_y), 0.15,
                                       color='#FFB4B4' if is_optimal else '#E0E0E0',
                                       ec='red' if is_optimal else 'gray',
                                       linewidth=3 if is_optimal else 1,
                                       zorder=8)
                    ax.add_patch(circle)
                    ax.text(end_x, end_y, 'END',
                           ha='center', va='center',
                           fontsize=7, fontweight='bold',
                           zorder=9)

                    # 绘制边
                    arrow = FancyArrowPatch(
                        (x, y - box_height/2), (end_x, end_y + 0.15),
                        arrowstyle='->' if is_optimal else '->',
                        color='red' if is_optimal else 'gray',
                        linewidth=3 if is_optimal else 1,
                        linestyle='-' if is_optimal else '--',
                        alpha=0.8 if is_optimal else 0.4,
                        zorder=5
                    )
                    ax.add_patch(arrow)

                    # 边标签
                    mid_x = (x + end_x) / 2 + 0.2
                    mid_y = (y - box_height/2 + end_y) / 2
                    ax.text(mid_x, mid_y,
                           f'r={action_reward:.2f}\nw={weight:.2f}',
                           fontsize=6,
                           bbox=dict(boxstyle='round,pad=0.3',
                                    facecolor='yellow' if is_optimal else 'white',
                                    alpha=0.8 if is_optimal else 0.5,
                                    edgecolor='red' if is_optimal else 'gray'),
                           zorder=7)
                else:
                    child_condition = condition + (anno_idx,)
                    if child_condition in node_positions and level < max_level:
                        # 绘制到已存在子节点的边
                        child_x, child_y = node_positions[child_condition]

                        arrow = FancyArrowPatch(
                            (x, y - box_height/2),
                            (child_x, child_y + box_height/2),
                            arrowstyle='->' if is_optimal else '->',
                            color='red' if is_optimal else 'gray',
                            linewidth=3 if is_optimal else 1,
                            linestyle='-' if is_optimal else '--',
                            alpha=0.8 if is_optimal else 0.4,
                            zorder=5
                        )
                        ax.add_patch(arrow)

                        # 边标签
                        mid_x = (x + child_x) / 2
                        mid_y = (y + child_y) / 2
                        ax.text(mid_x, mid_y,
                               f'r={action_reward:.2f}\nw={weight:.2f}',
                               fontsize=6,
                               bbox=dict(boxstyle='round,pad=0.3',
                                        facecolor='yellow' if is_optimal else 'white',
                                        alpha=0.8 if is_optimal else 0.5,
                                        edgecolor='red' if is_optimal else 'gray'),
                               zorder=7)
                    elif level < max_depth:
                        # 绘制到潜在子节点的虚线
                        potential_y = y - 1
                        potential_x = x + (i - len(groundtruth)/2) * 0.3

                        if anno_idx != "end":
                            category = categories[annotations[anno_idx]["category_id"]]
                            ax.plot([x, potential_x],
                                   [y - box_height/2, potential_y],
                                   'gray', linestyle=':', linewidth=1, alpha=0.3)
                            ax.text(potential_x, potential_y,
                                   f'{category[:8]}\nr={action_reward:.2f}',
                                   fontsize=6, ha='center',
                                   alpha=0.5,
                                   bbox=dict(boxstyle='round,pad=0.2',
                                            facecolor='lightgray',
                                            alpha=0.3))

    # 添加图例
    legend_elements = [
        mpatches.Patch(facecolor='#FFE5B4', edgecolor='black', label='Root Node'),
        mpatches.Patch(facecolor='#B4D7FF', edgecolor='black', label='Object Node'),
        mpatches.Patch(facecolor='#FFB4B4', edgecolor='red', label='END Node'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.3, color='red', label='Optimal Path'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.3, color='gray', label='Alternative Path'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    # 添加说明文本
    info_text = (
        f"Legend:\n"
        f"• R = max_reward (maximum cumulative reward from this node)\n"
        f"• r = action_reward (immediate reward for this action)\n"
        f"• w = weight (probability/weight of this action)\n"
        f"• Red paths = optimal strategy\n"
        f"• Gray paths = alternative options"
    )
    ax.text(0.02, 0.98, info_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ PSOR树结构已保存到: {output_path}")
    else:
        plt.show()

    # 打印统计信息
    print(f"\n树结构统计:")
    print(f"  图像: {image_name}")
    print(f"  总节点数: {len(tree)}")
    print(f"  树深度: {max(levels.keys())}")
    for level in sorted(levels.keys())[:max_depth+1]:
        print(f"  第{level}层: {len(levels[level])} 个节点")

    return fig


def main():
    parser = argparse.ArgumentParser(description="可视化完整的PSOR决策树")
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
        "--output",
        type=str,
        default=None,
        help="输出文件路径"
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=10,
        help="最大显示深度（默认4层）"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出数据集中的所有图像"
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

    # 设置输出路径
    if args.output is None:
        args.output = f"out/psor_tree_{args.image_name}.png"

    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

    # 可视化
    print(f"\n正在生成PSOR决策树: {args.image_name}")
    visualize_psor_tree(image_data, categories, args.output, args.max_depth)


if __name__ == "__main__":
    main()
