# Adapting visual attention for neckline classification

Technical report · visual-attribute-reliability

This Fashionpedia study asks how much a small trainable change inside the vision encoder adds beyond fitting a classifier on frozen features. Both arms use the same SigLIP2 image encoder family and a 5,383-parameter classification head.

## Eligibility and separation

Category 33 instances must have positive box area and exactly one of the seven target neckline attributes. Zero-target and multiple-target instances fall outside this single-label task. The rule was determined from source training data. Group by image before splitting to prevent two instances from the same photograph entering different partitions.

The source manifest contains 16,635 training and 4,165 development instances. The adaptation arm adds 589,824 trainable parameters across 48 vision-attention projection modules. Development selected epoch six for the frozen control and epoch five for LoRA. Both choices preceded the official validation comparison.

## Confirmation on 654 instances

| Metric | Frozen | Attention LoRA |
| --- | ---: | ---: |
| Macro-F1 | 0.579770 | 0.668109 |
| Raw top-label ECE | 0.083956 | 0.065230 |

The 644 validation images have no overlap with the source partitions. Macro-F1 rose by 8.83 percentage points. In the saved predictions, LoRA repaired 93 errors and introduced 42. Both arms missed 164 instances, leaving 355 correct under both. The net 51 additional successes imply a 7.80 percentage point accuracy gain. Macro-F1 differs because it averages class-level F1 rather than instance outcomes.

## Verification

Run `python -B scripts/validate_documentation.py` and the fixture contract tests for the public evidence. The transition analysis uses saved predictions without selecting another epoch. The raw calibration comparison does not establish an advantage after calibration. The study covers this seven-class subset, with no independent replication on another catalog.

## Source record

- [Project documentation at 496ef5863](https://github.com/ReviveCoding/visual-attribute-reliability/blob/496ef5863eca0f809d2de07e9b2c4b5bc4efe6f9/README.md)
- [docs/EVIDENCE.md](https://github.com/ReviveCoding/visual-attribute-reliability/blob/496ef5863eca0f809d2de07e9b2c4b5bc4efe6f9/docs/EVIDENCE.md)
- [docs/FORENSICS.md](https://github.com/ReviveCoding/visual-attribute-reliability/blob/496ef5863eca0f809d2de07e9b2c4b5bc4efe6f9/docs/FORENSICS.md)
- [docs/LOCAL_EVIDENCE_RELEASE.md](https://github.com/ReviveCoding/visual-attribute-reliability/blob/496ef5863eca0f809d2de07e9b2c4b5bc4efe6f9/docs/LOCAL_EVIDENCE_RELEASE.md)
- [docs/REPRODUCIBILITY.md](https://github.com/ReviveCoding/visual-attribute-reliability/blob/496ef5863eca0f809d2de07e9b2c4b5bc4efe6f9/docs/REPRODUCIBILITY.md)
