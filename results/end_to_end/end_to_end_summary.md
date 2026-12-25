# End-to-End Evaluation: Two-Sided Tempo -> One-Sided Reduction -> Game-of-Arrows Recovery

| Architecture | Dataset | Matrices | Original Model Acc (%) | Bridged Two->One->GoA Acc (%) | Native One-Sided GoA Acc (%) |
| --- | --- | --- | --- | --- | --- |
| bert | sst2 | 72 | 91.86 | 91.17 | 91.17 |
| bert | qnli | 72 | 90.61 | 90.98 | 90.96 |
| bert | mnli | 72 | 83.91 | 83.47 | 83.53 |
| bert | qqp | 72 | 90.80 | 90.49 | 90.51 |
| gpt2 | sst2 | 48 | 91.28 | 90.48 | 90.37 |
| gpt2 | qnli | 48 | 86.69 | 85.63 | 85.56 |
| gpt2 | mnli | 48 | 81.15 | 80.83 | 80.85 |
| gpt2 | qqp | 48 | 87.27 | 86.66 | 86.65 |
| gpt2-xl | sst2 | 192 | 94.38 | 94.50 | 94.50 |
| vit | cifar_10 | 48 | 98.77 | 97.46 | 97.46 |
| vit | cifar_100 | 48 | 92.42 | 86.99 | 86.12 |
| vit | food101 | 48 | 88.64 | 82.51 | 82.03 |
