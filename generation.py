import torch


class Generation:
    def __init__(self, max_new_tokens=1024):
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def generate(self, model, inputs, samples):
        inputs = inputs.to(model.device)
        prompt_length = inputs["input_ids"].size(1)
        sequences = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return [
            {
                "name": sample["name"],
                "width": sample["width"],
                "height": sample["height"],
            } | model.ids_to_records(sequence[prompt_length:], sample["width"], sample["height"])
            for sample, sequence in zip(samples, sequences, strict=True)
        ]
