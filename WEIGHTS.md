# Fashionpedia neckline classifier and vision LoRA

Download the two seven-class heads and the 589,824-parameter vision LoRA adapter used for the matched Fashionpedia comparison. The SigLIP2 encoder is obtained separately.

## Files and integrity

The source archive SHA-256 is `00d2e1b056c41373fff32d27471a72d9fe76bf94cde5c53598595fe145853b03`. The frozen and LoRA heads are the selected epoch 6 and epoch 5 state dictionaries in safetensors format. The adapter includes 96 tensors and its PEFT configuration. Use [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) for both arms. Raw images, annotations and base weights are excluded.

Download [fashionpedia-neckline-weights-v1.zip](https://github.com/ReviveCoding/visual-attribute-reliability/releases/download/neckline-weights-v1/fashionpedia-neckline-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/visual-attribute-reliability/releases/download/neckline-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/fashionpedia-neckline-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use the [SigLIP2 environment](requirements-siglip2-lora.txt) with PyTorch, Pillow and safetensors. The first command checks a 768-dimensional synthetic embedding. For image inference, supply the local base checkpoint and processor, and one object crop prepared with the [study configuration](configs/siglip2_lora_matched_head_development_v2_bf16.json). The output contains raw softmax probabilities in the seven-class task.

~~~sh
python scripts/infer_neckline.py weights --arm frozen
python scripts/infer_neckline.py weights --arm lora --base /path/to/siglip2 --crop crop.png
python scripts/infer_neckline.py weights --arm frozen --base /path/to/siglip2 --crop crop.png
~~~

To recompute both Macro-F1 scores offline, download the [original evidence ZIP](https://github.com/ReviveCoding/visual-attribute-reliability/releases/tag/v1.0.0-local-evidence) and run `python scripts/infer_neckline.py weights --evidence /path/to/fashionpedia-neckline-attribute-reliability-v1.0.0-local-evidence.zip`. This compares the recorded raw predictions to the reference attribute IDs. For image-level confirmation follow [the full protocol](scripts/final_confirmation_fashionpedia_neckline_v1.py) with the original evidence tree, official annotations, images and registered bfloat16 environment.

## Verification scope

Rescoring 654 archived confirmation predictions per arm reproduced Macro-F1 of 0.579770 for the matched frozen encoder and 0.668109 for LoRA. Both heads passed a synthetic embedding check. The release check did not run image encoding or refit either arm.
