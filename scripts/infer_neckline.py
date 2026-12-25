"""Score a Fashionpedia crop or rescore the archived confirmation predictions."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import torch
from safetensors.torch import load_file

CONFIG = Path(__file__).resolve().parents[1] / "configs/siglip2_lora_matched_head_development_v2_bf16.json"
SPEC = json.loads(CONFIG.read_text(encoding="utf-8"))
IDS = SPEC["target_attribute_ids"]


def rescore(archive):
    with zipfile.ZipFile(archive) as z:
        for arm in ("frozen_head", "lora"):
            path = f"evidence/runs/fashionpedia_neckline_final_confirmation_v2/{arm}/confirmation_predictions.csv"
            rows = csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig")))
            pairs = [(int(row["true_attribute_id"]), int(row["raw_predicted_attribute_id"])) for row in rows]
            values = []
            for tag in IDS:
                hits = sum(y == p == tag for y, p in pairs)
                total = sum(y == tag for y, _ in pairs) + sum(p == tag for _, p in pairs)
                values.append(2 * hits / total if total else 0.0)
            print(f"{arm} n={len(pairs)} macro-F1={sum(values) / len(values):.6f}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--arm", choices=["lora", "frozen"], default="lora")
    parser.add_argument("--base", type=Path, help="Local SigLIP2 base and processor directory")
    parser.add_argument("--crop", type=Path, help="Prepared object crop")
    parser.add_argument("--evidence", type=Path, help="Original local-evidence ZIP")
    args = parser.parse_args()
    if args.evidence:
        rescore(args.evidence)
        return
    if bool(args.base) != bool(args.crop):
        parser.error("provide --base and --crop together")
    head = torch.nn.Linear(768, len(IDS)).eval()
    head.load_state_dict(load_file(args.weights / f"{args.arm}_head.safetensors"))
    if not args.base:
        probe = torch.linspace(-1, 1, 768).unsqueeze(0)
        values = head(probe)
        if not torch.isfinite(values).all():
            raise ValueError("invalid head output")
        print("Synthetic embedding, head logits:", values[0].tolist())
        return
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(args.base, use_fast=False, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.base, local_files_only=True)
    if args.arm == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(encoder, str(args.weights), is_trainable=False,
                                          autocast_adapter_dtype=False, local_files_only=True)
        encoder = model.get_base_model()
    with Image.open(args.crop) as source:
        pixels = processor(images=source.convert("RGB"), return_tensors="pt")
    features = encoder.eval().get_image_features(**pixels)
    if not torch.is_tensor(features):
        features = features.pooler_output
    probs = head(features.float()).softmax(1)[0]
    print(json.dumps({SPEC["target_attribute_names"][str(i)]: float(p) for i, p in zip(IDS, probs)},
                     allow_nan=False))


if __name__ == "__main__":
    main()
