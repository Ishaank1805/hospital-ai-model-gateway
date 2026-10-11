"""
Local Hugging Face / PyTorch Inference Client for On-Premises GPUs.
"""

import time
import torch
from typing import Dict, Any, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer

class LocalModelClient:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct", device: str = "cuda:0"):
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": self.device} if torch.cuda.is_available() else None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True
        )
        self.model.eval()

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
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
