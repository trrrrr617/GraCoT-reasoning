"""Lazy Qwen/LoRA backend; heavy dependencies are imported only when instantiated."""

from __future__ import annotations

from collections.abc import Sequence

from .llm import ChatMessage, GenerationConfig


class QwenBackend:
    """Run a local Qwen causal LM, optionally with one frozen LoRA adapter."""

    def __init__(
        self,
        base_model: str,
        adapter_path: str | None = None,
        generation: GenerationConfig | None = None,
        load_in_4bit: bool = True,
    ) -> None:
        self.generation = generation or GenerationConfig()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The local model backend requires the 'model' extra: "
                "pip install -e '.[model]'"
            ) from exc

        self._torch = torch
        torch.manual_seed(self.generation.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.generation.seed)

        use_cuda = torch.cuda.is_available()
        dtype = (
            torch.bfloat16
            if use_cuda and torch.cuda.is_bf16_supported()
            else torch.float16 if use_cuda else torch.float32
        )
        model_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
        }
        if use_cuda:
            model_kwargs["device_map"] = "auto"
            if load_in_4bit:
                model_kwargs["load_in_4bit"] = True

        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_path or base_model, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Loading a LoRA adapter requires peft.") from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def generate(
        self, prompt: str, history: Sequence[ChatMessage] | None = None
    ) -> str:
        messages = list(history) if history is not None else [
            {"role": "system", "content": "You are a helpful assistant."}
        ]
        messages.append({"role": "user", "content": prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generation_kwargs = {
            "max_new_tokens": self.generation.max_new_tokens,
            "do_sample": self.generation.do_sample,
        }
        if self.generation.do_sample:
            generation_kwargs.update(
                temperature=self.generation.temperature,
                top_p=self.generation.top_p,
            )
        with self._torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)
        generated = outputs[0][inputs.input_ids.shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
