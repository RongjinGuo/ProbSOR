"""Load annotations and prepare input images for inference."""

import json
from itertools import islice
from pathlib import Path

import ijson
from PIL import Image


SYSTEM_MESSAGE = """You are a Vision-Language Model (VLM) specialized in Salient Object Ranking (SOR)—the task of modeling how human visual attention dynamically
     shifts among objects within a scene. Given an input image from the user, your goal is to:
    (1) Detect visually salient objects - those most likely to capture human attention first.
    (2) Rank them from most to least salient, where Rank 1 = the object that attracts attention first, Rank 2 = next, and so on.
    (3) Provide a bounding box and mask tokens for each ranked object.
    Output Format:
    |1|{category}|{x1},{y1},{x2},{y2}|
    |2|{category}|{x1},{y1},{x2},{y2}|
    ...
    |N|{category}|{x1},{y1},{x2},{y2}|
    |END|
    Guidelines:
    (1) Most images will contain only a few salient objects - limit output to at most N<=10 objects.
    (2) All bounding boxes must be in absolute pixel coordinates, where:
        a. (x1:int, y1:int) = top-left corner
        b. (x2:int, y2:int) = bottom-right corner
    (3) The final line of output must be |END| to signal the end of detection.
    """


def iter_annotations(dataset_path):
    with open(dataset_path, "rb") as source:
        yield from ijson.items(source, "item", use_float=True)


def load_categories(categories_path):
    with open(categories_path, encoding="utf-8") as source:
        return {entry["id"]: entry["name"] for entry in json.load(source)}


def select_records(dataset_path, split_index):
    records = iter_annotations(dataset_path)
    if split_index.startswith("idx:"):
        indices = [int(line) for line in Path(split_index[4:]).read_text().splitlines() if line.strip()]
        if any(index < 0 for index in indices):
            raise ValueError("Image indices must be nonnegative.")
        requested = set(indices)
        selected = {}
        for index, record in enumerate(records):
            if index in requested:
                selected[index] = record["image"]
                if len(selected) == len(requested):
                    break
        missing = requested.difference(selected)
        if missing:
            raise ValueError(f"Image indices out of range: {sorted(missing)}")
        return [selected[index] for index in indices]

    start, length = map(int, split_index.split(","))
    if start < 0 or length < 1:
        raise ValueError("Use a nonnegative start and a positive length.")
    return [record["image"] for record in islice(records, start, start + length)]


class EvalImageHandler:
    def __init__(self, config):
        self.config = config

    def handle(self, image_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        input_width = self.config.input_width
        input_height = self.config.input_height
        resized = image.resize((input_width, input_height))
        return {
            "name": Path(image_path).stem,
            "width": width,
            "height": height,
            "chat_content": [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": resized},
                        {
                            "type": "text",
                            "text": f"This is the input image with height = {input_height} and width = {input_width}.",
                        },
                    ],
                },
            ],
        }


class PSORDataset:
    def __init__(self, config, dataset_path, image_folder_path, split_index):
        self.image_names = select_records(dataset_path, split_index)
        self.image_folder_path = Path(image_folder_path)
        self.handler = EvalImageHandler(config)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        return self.handler.handle(self.image_folder_path / (self.image_names[index] + ".jpg"))
