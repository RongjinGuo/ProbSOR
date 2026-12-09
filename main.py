"""Run ProbSOR bounding-box inference."""

import argparse
import json
from functools import partial
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model_id", required=True)
    parser.add_argument("--pretrained_path", help="Directory or Hub ID of the matching LoRA adapter.")
    parser.add_argument("--ckp", type=int, default=-1, help="Checkpoint number inside a local run directory.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--test_split", default="0,5000", help="start,length or idx:path/to/indices.txt")
    parser.add_argument("--input_width", type=int, default=256)
    parser.add_argument("--input_height", type=int, default=256)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--device", help="PyTorch device, such as cuda:0 or cpu.")
    parser.add_argument("--output", type=Path, default=Path("predictions.json"))
    args = parser.parse_args()
    if min(args.input_width, args.input_height, args.per_device_eval_batch_size, args.max_new_tokens) < 1:
        parser.error("Image dimensions, batch size, and token limit must be positive.")
    if args.ckp != -1 and (args.ckp < 0 or not args.pretrained_path):
        parser.error("--ckp requires a local --pretrained_path and a nonnegative step number.")

    import torch
    from torch.utils.data import DataLoader

    from collate import collate_fn
    from config import PSORConfig
    from dataset import PSORDataset
    from generation import Generation
    from model import PSORModel

    config = PSORConfig(
        base_model_id=args.base_model_id, input_width=args.input_width, input_height=args.input_height
    )
    dataset = PSORDataset(config, args.data_dir / "psor.json", args.data_dir / "images", args.test_split)
    if not len(dataset):
        parser.error("The selected split contains no images.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float32
    if device.type == "cuda":
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = PSORModel(config, dtype=dtype)
    if args.pretrained_path:
        adapter = args.pretrained_path
        if args.ckp != -1:
            adapter = str(Path(adapter) / f"checkpoint-{args.ckp}")
        model.load_adapter(adapter)
    model.to(device).eval()

    batches = DataLoader(
        dataset,
        batch_size=args.per_device_eval_batch_size,
        collate_fn=partial(collate_fn, processor=model.processor),
    )
    generator = Generation(args.max_new_tokens)
    predictions = []
    for inputs, samples in batches:
        predictions.extend(generator.generate(model, inputs, samples))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
