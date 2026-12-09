"""Restore and score a published attention-shift probability tree."""

import numpy as np
from pycocotools.mask import decode as coco_mask_decode

from utils import BBox


def enc(lst):
    return ",".join(list(map(str, lst)))

def mask_iou(x, y):
    i = (x & y).sum()
    u = (x | y).sum()
    return (i + 1e-6) / (u + 1e-6)

class COCOAnno:
    def __init__(self, anno: dict, categories=None):
        x, y, w, h = anno["box"]
        self.bbox = BBox({"x1": x, "y1": y, "x2": x + w, "y2": y + h})
        self.mask = anno["mask"]

        self.category = (
            anno["category_id"]
            if categories is None
            else categories[anno["category_id"]]
        )

    def __str__(self):
        return str({"category": self.category, "bbox": str(self.bbox), "mask": self.mask})


class PSORGraph:
    def __init__(self, data, categories=None):
        table = dict((enc(x["condition"]), x) for x in data["psor_samples"])
        annos = dict(
            (i, COCOAnno(anno, categories))
            for i, anno in enumerate(data["annotations"])
        )

        self.table = table
        self.annos = annos
        self.matched_threshold = 0.5
        self.name = data["image"]
        self.post_init()

    def post_init(self):
        if "" not in self.table:
            self.table[""] = {
                "condition": [],
                "parent_weight": 1.0,
                "max_reward": 1.0,
                "optimal_index": 0,
                "groundtruth": [
                    {
                        "anno_idx": "end",
                        "weight": 1.0,
                        "action_reward": 1.0,
                        "max_reward": 1.0,
                        "cumulative_reward": 1.0,
                    }
                ],
            }
        self.max_reward = self.table[""]["max_reward"]

    def match(self, obj, state: list, *, evaluate_masks=True):
        """obj: {"bbox": BBox, "category": str}"""
        node_data = self.table.get(enc(state))
        if not node_data or not node_data["groundtruth"]:
            return {"anno_idx": None, "iou": 0.0, "action_reward": 0.0}
        children_data = node_data["groundtruth"]

        iou_scores = []
        for c in children_data:
            anno_idx = c["anno_idx"]
            if (anno_idx == "end") or (obj["category"] == "background"):
                score = 1.0 if (obj["category"] == "background" and anno_idx == "end") else 0.0
            else:
                score = self.annos[anno_idx].bbox.iou(obj["bbox"])
            iou_scores.append(score)

        matched_index = np.argmax(iou_scores)

        if iou_scores[matched_index] >= self.matched_threshold:
            anno_idx = children_data[matched_index]["anno_idx"]

            if not evaluate_masks or anno_idx == "end":
                m_mae = 0.0
                m_iou = float(anno_idx == "end")
            else:
                gt_mask = coco_mask_decode(self.annos[anno_idx].mask)
                pred_mask = obj["mask"] if ("mask" in obj and obj["mask"] is not None ) else np.zeros_like(gt_mask)
                m_mae = np.mean(np.abs(gt_mask - pred_mask))
                m_iou = mask_iou(pred_mask > 0.5, gt_mask > 0.5)

            return {
                "anno_idx": anno_idx,
                "iou": iou_scores[matched_index],
                "mask_iou": m_iou,
                "mask_mae": m_mae,
                "action_reward": children_data[matched_index]["action_reward"],
                "max_action_reward": children_data[node_data["optimal_index"]][
                    "action_reward"
                ],
            }
        else:
            return {
                "anno_idx": None,
                "iou": 0.0,
                "mask_iou": 0.0,
                "mask_mae": 1.0,
                "action_reward": 0.0,
                "max_action_reward": children_data[node_data["optimal_index"]][
                    "action_reward"
                ],
            }

    def get_reward_from_path(self, anno_idx_path):
        """
        根据路径（anno_idx序列）直接计算累积reward

        Args:
            anno_idx_path: List of anno_idx (integers or "end")

        Returns:
            cumulative_reward: float, 累积奖励
            normalized_reward: float, 归一化奖励（除以max_reward）
        """
        state = []
        cumulative_reward = 0.0

        for anno_idx in anno_idx_path:
            if anno_idx == "end":
                # 找到end节点，获取action_reward并结束
                node_key = enc(state)
                if node_key in self.table:
                    node_data = self.table[node_key]
                    for child in node_data["groundtruth"]:
                        if child["anno_idx"] == "end":
                            cumulative_reward += child["action_reward"]
                            break
                break

            # 在当前状态下查找anno_idx对应的action_reward
            node_key = enc(state)
            if node_key not in self.table:
                # 路径不存在于树中，返回0
                return 0.0, 0.0

            node_data = self.table[node_key]
            found = False
            for child in node_data["groundtruth"]:
                if child["anno_idx"] == anno_idx:
                    cumulative_reward += child["action_reward"]
                    state.append(anno_idx)
                    found = True
                    break

            if not found:
                # 路径不存在，返回当前累积的reward
                break

        normalized_reward = cumulative_reward / self.max_reward if self.max_reward > 0 else 0.0
        return cumulative_reward, normalized_reward
