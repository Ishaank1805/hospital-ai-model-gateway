import transformers
try:
    from awq import AutoAWQForCausalLM
    _orig = transformers.AutoModelForCausalLM.from_pretrained
    def _awq_from_pretrained(source, *args, **kwargs):
        if "awq" in str(source).lower() or kwargs.get("quantization_config") is not None:
            m = AutoAWQForCausalLM.from_quantized(source, fuse_layers=False)
            return getattr(m, "model", m)
        return _orig(source, *args, **kwargs)
    transformers.AutoModelForCausalLM.from_pretrained = _awq_from_pretrained
except Exception:
    pass
