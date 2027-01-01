"""Turn the trained add-on from Kaggle into the file format llama-server reads.

    python training/adapter_to_gguf.py qwen-judge llm_models/qwen-judge.gguf        # needs: pip install gguf safetensors

llama-server then loads it next to the normal Qwen file:
    llama-server -m Qwen3-4B-Q4_K_M.gguf --lora-scaled qwen-judge.gguf:0
and a request switches it on with  "lora": [{"id": 0, "scale": 1.0}]  (without it, the chat model is unchanged).
Don't use --lora with --lora-init-without-apply: requests that say nothing about it then still get the add-on.
"""
import json
import re
import sys
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
KEY = re.compile(r"layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.lora_([AB])\.weight$")


def main(folder, target):
    folder = Path(folder)
    settings = json.loads((folder / "adapter_config.json").read_text())
    assert not settings.get("use_dora") and not settings.get("use_rslora"), "only plain LoRA is supported"
    writer = gguf.GGUFWriter(target, "qwen3")
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(settings["lora_alpha"]))
    weights, seen = load_file(folder / "adapter_model.safetensors"), 0
    for name, value in sorted(weights.items()):
        match = KEY.search(name)
        assert match, f"unexpected part: {name}"
        assert np.isfinite(value).all(), f"broken numbers in {name}"
        writer.add_tensor(f"blk.{match[1]}.{NAMES[match[2]]}.weight.lora_{match[3].lower()}", value.astype(np.float32))
        seen += 1
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{seen} parts written to {target}, {Path(target).stat().st_size // 1_000_000} MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
