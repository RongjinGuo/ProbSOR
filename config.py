from transformers import PretrainedConfig


class PSORConfig(PretrainedConfig):
    model_type = "PSOR"

    def __init__(self, base_model_id="", input_width=256, input_height=256, **kwargs):
        super().__init__(**kwargs)
        self.base_model_id = base_model_id
        self.input_width = input_width
        self.input_height = input_height
