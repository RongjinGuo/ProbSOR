import argparse
import os
import json
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def mask_to_rle(binary_mask):
    """Convert binary mask (H,W 0/1) to COCO RLE with decoded counts."""
    rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def process_single_mask(image_path):
    img = Image.open(image_path).convert("L")
    mask = np.array(img)

    H, W = mask.shape

    # 1. 找出所有非零灰度值（不同灰度 = 不同显著等级）
    unique_vals = np.unique(mask)
    unique_vals = unique_vals[unique_vals > 0]  # 排除背景 0

    objs = []
    for val in unique_vals:
        # 2. 当前灰度对应的整体 mask（可能是多个不相连区域，但都算同一个“对象组”）
        component_mask = (mask == val).astype(np.uint8)

        ys, xs = np.where(component_mask == 1)
        if xs.size == 0:
            continue

        # 3. 该灰度所有像素的整体外接框
        x1, y1 = xs.min(), ys.min()
        x2, y2 = xs.max(), ys.max()
        w = x2 - x1 + 1
        h = y2 - y1 + 1

        # 4. 显著性得分：直接用灰度值本身（越白越显著）
        mean_intensity = float(val)

        # 5. RLE mask（整个图大小）
        rle = mask_to_rle(component_mask)

        objs.append({
            "box": [int(x1), int(y1), int(w), int(h)],
            "mask": {
                "size": [int(H), int(W)],
                "counts": rle["counts"]
            },
            "object_score": mean_intensity,   # 灰度值 = 显著等级
            "gray_value": int(val)            # 方便你以后 debug / 检查
        })

    # 6. 按灰度从高到低排序 → salrank
    objs.sort(key=lambda x: -x["object_score"])

    for i, obj in enumerate(objs):
        obj["salrank"] = i + 1

    return {
        "image": os.path.splitext(os.path.basename(image_path).split("_")[-1])[0],
        "height": H,
        "width": W,
        "annotations": objs
    }


def process_folder(input_dir, output_json="sor_results.json"):
    results = []
    for fname in sorted(os.listdir(input_dir)):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(input_dir, fname)
            print("Processing:", fname)
            result = process_single_mask(path)
            results.append(result)

    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)

    print("Saved:", output_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert grayscale rank maps to COCO RLE annotations.")
    parser.add_argument("input_dir")
    parser.add_argument("output_json")
    args = parser.parse_args()
    process_folder(args.input_dir, args.output_json)
