from qwen_vl_utils import process_vision_info


def collate_fn(samples, processor):
    messages = [sample["chat_content"] for sample in samples]
    texts = [
        processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        for chat in messages
    ]
    images = [process_vision_info(chat)[0] for chat in messages]
    return processor(text=texts, images=images, return_tensors="pt", padding=True), samples
