import math

import torch
from transformers import (
    AutoConfig,
    AutoProcessor,
    GenerationMixin,
    PreTrainedModel,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)

from config import PSORConfig


MODEL_CLASSES = {
    "qwen2_vl": Qwen2VLForConditionalGeneration,
    "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
    "qwen3_vl": Qwen3VLForConditionalGeneration,
}


class PSORModel(PreTrainedModel, GenerationMixin):
    config_class = PSORConfig

    def __init__(self, config, dtype=torch.float32):
        super().__init__(config)
        base_config = AutoConfig.from_pretrained(config.base_model_id)
        model_class = MODEL_CLASSES.get(base_config.model_type)
        if model_class is None:
            raise ValueError(f"Unsupported Qwen-VL model type: {base_config.model_type}")
        self.model = model_class.from_pretrained(config.base_model_id, torch_dtype=dtype)
        self.processor = AutoProcessor.from_pretrained(config.base_model_id, use_fast=True)
        self.processor.tokenizer.padding_side = "left"

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def ids_to_records(self, ids, width, height):
        text = self.processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        records = []
        ended = False
        for line in text.splitlines():
            if "|END|" in line:
                ended = True
                break
            parts = line.strip().strip("|").split("|")
            if len(parts) != 3:
                continue
            rank_text, category, coordinates = parts
            try:
                rank = int(rank_text)
                x1, y1, x2, y2 = map(float, coordinates.split(","))
            except ValueError:
                continue
            x_scale = width / self.config.input_width
            y_scale = height / self.config.input_height
            if rank < 1 or not category.strip() or not all(map(math.isfinite, (x1, y1, x2, y2))):
                continue
            x1, x2 = (max(0, min(width, x * x_scale)) for x in (x1, x2))
            y1, y2 = (max(0, min(height, y * y_scale)) for y in (y1, y2))
            if x1 >= x2 or y1 >= y2:
                continue
            records.append({
                "rank": rank,
                "category": category.strip(),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })
        records.sort(key=lambda record: record["rank"])
        return {"records": records, "end_of_detection": ended, "output_text": text}
