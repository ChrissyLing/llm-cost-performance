# Source checks

The analysis uses revision `5e04088c7c89ed5b3f82786a67802255835c6b60` of
[econ_eval](https://huggingface.co/datasets/anonymous-noname/econ_eval).
The CSV's latest price snapshot is April 1, 2026. This is the cutoff used here;
it does not establish that the source has complete market coverage on that date.

The dataset card identifies Epoch AI as the evaluation source and Artificial
Analysis as the historical price source. It describes an accompanying anonymous
submission. Publication or peer-review status has not been independently established.

## Score spot-checks, December 7, 2026

[Epoch AI's published comparison table](https://epoch.ai/data-insights/self-reported-gpqa)
reports the following independently evaluated GPQA scores:

| Configuration label in this project | Project score | Epoch score | Result |
|---|---:|---:|---|
| Llama 4 Maverick | 67.0% | 67.0% | Same reported score |
| Qwen3 235B A22B (Reasoning) | 70.7% | 70.7% | Same reported score under Epoch's `qwen3-235b-a22b` label |

These are two score checks, not a validation of every evaluation setting or price.
They do not independently verify provider matching, historical prices, token counts,
or full-run normalization. The raw CSV does not include all normalization denominators.

## Inconsistent record

The GPQA row `gpt-5.2-2025-12-11_medium` reports 2,650,000 reasoning tokens,
2,688 output tokens, and `Reasoning In Output=True`. The analysis excludes this
internally inconsistent row without estimating replacement values.

If included, its reported price ($0.120613) and score (87.88%) place it on the
frontier and dominate six former frontier points, listed in
`output/tables/frontier_points_lost.csv` after running `analysis.py`. Thus the count changes from 14 to
`14 + 1 - 6 = 9`. This describes the supplied values; it does not prove which
individual field is erroneous.
