"""Synthetic checks only. No changes to v1.6 inference."""

import json
from math import exp

from scripts.generate_paper_artifacts import clopper_pearson_ci, cluster_bootstrap_ci


def check():
    g = 80
    c = cluster_bootstrap_ci({i: [0.01] for i in range(g)})
    return {
        "synthetic_mean_null": {
            "positive": 0.01,
            "negative": -0.99,
            "prob_positive": 0.99,
            "clusters": g,
            "prob_all_positive": 0.99**g,
            "all_positive_frozen": max(c["bootstrap_p"], c["wilcoxon_p"]),
            "hoeffding_sensitivity": exp(-g * 0.01**2 / 2),
        },
        "zero_upper": {
            str(n): clopper_pearson_ci(0, n)[1]
            for n in [0, 10, 20, 25, 30, 35, 36, 80, 200]
        },
        "minimum_for_10pct": {
            str(k): next(
                n for n in range(max(1, k), 500) if clopper_pearson_ci(k, n)[1] <= 0.1
            )
            for k in (0, 1)
        },
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
