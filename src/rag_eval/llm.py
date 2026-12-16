"""Local language-model wrapper (Mistral-7B-Instruct, optionally 4-bit quantised)."""
from __future__ import annotations

import logging
from typing import Callable

logger = logging.getLogger(__name__)

#: A generator maps (prompt, max_new_tokens) to the model's reply text.
Generator = Callable[[str, int], str]


class LocalLLM:
    """Greedy-decoding chat model loaded through Hugging Face Transformers."""

    def __init__(self, model_name: str, load_in_4bit: bool = True, do_sample: bool = False) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        logger.info("Loading %s (4-bit=%s)", model_name, load_in_4bit)
        self._torch = torch
        self.do_sample = do_sample
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        quant = None
        if load_in_4bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quant, device_map="auto"
        )

    def __call__(self, prompt: str, max_new_tokens: int = 250) -> str:
        """Generate a reply to a single user prompt."""
        chat = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        # Newer Transformers versions return a BatchEncoding, older ones a tensor.
        input_ids = inputs.input_ids if hasattr(inputs, "input_ids") else inputs
        output = self.model.generate(
            input_ids, max_new_tokens=max_new_tokens, do_sample=self.do_sample
        )
        text = self.tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
        return text.strip()
