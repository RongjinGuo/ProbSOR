import numpy as np
from pycocotools.mask import decode

from dataset import iter_annotations, load_categories
from psorgraph import PSORGraph
from utils import BBox


class Evaluator:
    def __init__(self, dataset_path, categories_path, image_names):
        categories = load_categories(categories_path)
        remaining = set(image_names)
        self.graphs = {}
        for sample in iter_annotations(dataset_path):
            name = sample["image"]
            if name in remaining:
                self.graphs[name] = PSORGraph(sample, categories)
                remaining.remove(name)
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Predictions contain {len(remaining)} unknown image IDs: {sorted(remaining)[:5]}")
        self.results = []

    def update(self, name, records, *, evaluate_masks=False):
        graph = self.graphs[name]
        ordered = sorted(records, key=lambda obj: obj["rank"])
        objects = [obj for obj in ordered if obj["category"] != "background"]
        state = []
        rewards = []
        bbox_ious = []
        mask_ious = []
        mask_maes = []
        for obj in objects + [{"category": "background"}]:
            matched = graph.match(obj, state, evaluate_masks=evaluate_masks)
            rewards.append(matched["action_reward"])
            anno_idx = matched["anno_idx"]
            if not isinstance(anno_idx, int):
                break
            state.append(anno_idx)
            bbox_ious.append(matched["iou"])
            if evaluate_masks:
                mask_ious.append(matched["mask_iou"])
                mask_maes.append(matched["mask_mae"])

        reward = float(sum(rewards))
        scores = {
            "pa_sor": reward,
            "pa_sor_norm": reward / float(graph.max_reward) if graph.max_reward else 0.0,
            "bbox_iou": float(np.mean(bbox_ious)) if bbox_ious else -1.0,
        }
        if evaluate_masks:
            scores["mask_iou"] = float(np.mean(mask_ious)) if mask_ious else -1.0
            scores["mask_mae"] = float(np.mean(mask_maes)) if mask_maes else -1.0
        self.results.append(scores)

    def average(self):
        if not self.results:
            return {"count": 0}
        return {
            key: float(np.mean([sample[key] for sample in self.results]))
            for key in self.results[0]
        } | {"count": len(self.results)}


def prediction_records(image, *, evaluate_masks=False):
    """Read native inference records or existing COCO-style predictions."""
    native = "records" in image
    source = image["records"] if native else image["annotations"]
    records = []
    for index, record in enumerate(source, start=1):
        category = record.get("category", "unknown")
        if category == "background":
            continue
        if native:
            bbox = BBox(record["bbox"])
        else:
            x, y, w, h = record["box"]
            bbox = BBox({"x1": x, "y1": y, "x2": x + w, "y2": y + h})
        result = {"rank": int(record.get("rank", record.get("salrank", index))), "category": category, "bbox": bbox}
        if evaluate_masks:
            encoded = record.get("mask_rle", record.get("mask"))
            if encoded is None:
                raise ValueError("Mask evaluation requires an RLE mask for each predicted object.")
            result["mask"] = decode(encoded)
        records.append(result)
    return records
