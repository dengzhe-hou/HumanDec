"""Local Qwen3.5 / Intern-Decision readout matching the preserved training implementation."""
import importlib.util
import sys
from pathlib import Path


def load_compiler():
    path = Path(__file__).resolve().parents[1] / "reference_training/pilot/vendor/intern_inference.py"
    spec = importlib.util.spec_from_file_location("hudec_intern_readout_compiler", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compile_prompt(processor, compiler, row):
    compiled = compiler.compile_row(compiler.validate_request(row["request"]))
    messages = compiled.messages
    messages[1] = {"role": "user", "content": [
        {"type": "image"} if part["type"] == "image_url" else part
        for part in messages[1]["content"]]}
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         enable_thinking=False, add_vision_id=True)
    if text.count(compiler.DECISION_TOKEN) != 1:
        raise ValueError("Expected exactly one native decision marker")
    symbols = compiled.symbols["category"]
    token_ids = [processor.tokenizer.encode(symbol, add_special_tokens=False) for symbol in symbols]
    if any(len(tokens) != 1 for tokens in token_ids):
        raise ValueError("The existing readout requires one token per option symbol")
    return text.split(compiler.DECISION_TOKEN)[0], [tokens[0] for tokens in token_ids]


class Adapter:
    metadata = {"execution": "live_local_model", "live_model_inference": True,
                "readout": "native decision prefix, last-position 16 candidate symbols",
                "precision": "bfloat16", "attention": "sdpa",
                "images": "unchanged checkpoint processor"}

    def __init__(self, model_path, device):
        import torch
        from transformers import AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.torch, self.device = torch, device
        self.compiler = load_compiler()
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa").to(device).eval()

    def score(self, row):
        from PIL import Image
        if len(row["request"]["images"]) != 1:
            raise ValueError("This group-choice adapter accepts one image per request")
        text, token_ids = compile_prompt(self.processor, self.compiler, row)
        with Image.open(row["request"]["images"][0]) as image:
            batch = self.processor(text=[text], images=[image.convert("RGB")],
                                   return_tensors="pt", padding=False).to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            return self.torch.log_softmax(logits[token_ids], dim=-1).cpu().numpy()
