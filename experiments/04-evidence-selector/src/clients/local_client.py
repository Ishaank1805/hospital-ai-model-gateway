"""
Local Hugging Face / PyTorch Inference Client for On-Premises GPUs.
"""

import time
import torch
from typing import Dict, Any, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalModelClient:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        device: Optional[str] = None,
        lazy_load: bool = False
    ):
        self.model_name = model_name
        if device is None:
            self.device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device_str = device
        self.device = torch.device(self.device_str)
        self.tokenizer = None
        self.model = None
        self.load_error = None

        if not lazy_load:
            self._load_model()

    def _load_model(self) -> bool:
        """Loads tokenizer and weights onto targeted device."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            is_cuda = (torch.cuda.is_available() and self.device.type == "cuda")
            dtype = torch.float16 if is_cuda else torch.float32

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map={"": self.device} if is_cuda else None,
                torch_dtype=dtype,
                trust_remote_code=True
            )
            if not is_cuda:
                self.model.to(self.device)
            self.model.eval()
            self.load_error = None
            return True
        except Exception as e:
            self.load_error = str(e)
            self.model = None
            self.tokenizer = None
            return False

    def is_available(self) -> bool:
        """Checks if local model is loaded and operational."""
        return self.model is not None and self.tokenizer is not None

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = "You are a clinical decision support assistant.",
        max_tokens: int = 256,
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """
        Executes local generation on on-premise hardware.
        """
        if self.model is None or self.tokenizer is None:
            success = self._load_model()
            if not success or self.model is None:
                return {
                    "text": f"[Local model execution unavailable: {self.load_error or 'Initialization failed'}]",
                    "model": self.model_name,
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost": 0.0,
                    "status": "error",
                    "error": self.load_error
                }

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            formatted = f"{system_prompt}\n\n{prompt}\n\nResponse:" if system_prompt else f"{prompt}\n\nResponse:"

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        in_tokens = inputs.input_ids.shape[1]

        t0 = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=(temperature > 0.0),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        dur = time.time() - t0
        gen_tokens = outputs.shape[1] - in_tokens
        text = self.tokenizer.decode(outputs[0][in_tokens:], skip_special_tokens=True).strip()

        return {
            "text": text,
            "model": self.model_name,
            "latency_ms": round(dur * 1000.0, 2),
            "prompt_tokens": in_tokens,
            "completion_tokens": gen_tokens,
            "cost": 0.0,
            "status": "success"
        }
