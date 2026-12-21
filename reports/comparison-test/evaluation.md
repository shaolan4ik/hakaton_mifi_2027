# Model comparison (test, full)

Shared windows: 1567666; symbols: 227.

| Model | Macro F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| majority | 0.197997 | 0.422467 | 0.333333 |
| rule | 0.321783 | 0.404853 | 0.351665 |
| lightgbm | 0.405512 | 0.420492 | 0.406362 |
| cnn65 | 0.400466 | 0.480001 | 0.427194 |

Limitations:
- October test was previously viewed; this is not a pristine independent holdout.
- Models have different historical selection pipelines; common evaluation keys do not imply identical training sets.
- Symbols without train CNN normalization are excluded; no test warmup fitting.
- Switch delays are conditional on matching same class transition within +/-3 minutes; not turn-detection or financial performance.
- Feature batch parity sampled at first/middle/last shared window per symbol; float tolerances recorded.
