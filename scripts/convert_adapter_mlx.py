"""Turn the trained add-on into the form the Mac model library (mlx-lm) reads.

The add-on was trained on the rented GPU and saved by the PEFT library
(adapters/promise_v1). The numbers stay exactly the same here. Only two things change:

  1. the names: PEFT calls a piece
         base_model.model.model.layers.3.mlp.up_proj.lora_A.weight
     and mlx-lm calls the same piece
         language_model.model.layers.3.mlp.up_proj.lora_a
  2. the layout: PEFT stores each table as (rows = outputs, columns = inputs),
     mlx-lm the other way round, so every table is flipped (transposed).

Run once from the project folder:
    .venv/bin/python scripts/convert_adapter_mlx.py

Result: adapters/promise_v1_mlx/ with adapters.safetensors and adapter_config.json.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^base_model\.model\.model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="adapters/promise_v1", help="the add-on as PEFT saved it")
    ap.add_argument("--out", default="adapters/promise_v1_mlx", help="where the Mac version goes")
    args = ap.parse_args()

    import mlx.core as mx

    src, out = ROOT / args.src, ROOT / args.out
    config = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or config.get("use_dora") or config.get("use_rslora"):
        raise SystemExit("this script only knows the plain LoRA add-on")
    rank, alpha = config["r"], config["lora_alpha"]

    weights = mx.load(str(src / "adapter_model.safetensors"))
    converted, kinds = {}, set()
    for name, table in weights.items():
        m = NAME.match(name)
        if not m:
            raise SystemExit(f"unexpected name in the add-on: {name}")
        layer, part, side = m.groups()
        kinds.add(part)
        converted[f"language_model.model.layers.{layer}.{part}.lora_{side.lower()}"] = table.T
    if len(converted) != len(weights):
        raise SystemExit("two pieces of the add-on ended up with the same name")

    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), converted)
    mlx_config = {
        "fine_tune_type": "lora",
        "num_layers": -1,                       # every layer of the model
        "lora_parameters": {
            "rank": rank,
            "scale": alpha / rank,              # PEFT multiplies the add-on by alpha / rank
            "dropout": 0.0,
            "keys": sorted(kinds),              # only the kinds of layer that were trained
        },
        "base_model": config.get("base_model_name_or_path"),
        "converted_from": args.src,
    }
    (out / "adapter_config.json").write_text(json.dumps(mlx_config, indent=2) + "\n", encoding="utf-8")
    print(f"{len(converted)} tables written to {out}")
    print(f"rank {rank}, scale {alpha / rank}, layer kinds: {', '.join(sorted(kinds))}")


if __name__ == "__main__":
    main()
