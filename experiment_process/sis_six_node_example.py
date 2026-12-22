"""Recompute the six equally likely cases in manuscript Figure 1."""

from collections import Counter
from fractions import Fraction
from math import log2
import json

import numpy as np


EDGES = {
    "pairs": ((0, 1), (2, 3), (4, 5)),
    "star": ((0, 1), (0, 2), (0, 3)),
    "triangle": ((0, 1), (1, 2), (0, 2)),
}


def mutual_information(explanatory, labels):
    x_count, y_count = Counter(explanatory), Counter(labels)
    n = len(labels)
    return sum(count / n * log2(n * count / (x_count[x] * y_count[y]))
               for (x, y), count in Counter(zip(explanatory, labels)).items())


def calculate():
    cases = []
    for network, edges in EDGES.items():
        adjacency = np.zeros((6, 6), dtype=int)
        for first, second in edges:
            adjacency[first, second] = adjacency[second, first] = 1
        degrees = adjacency.sum(axis=1)
        radius = float(np.linalg.eigvalsh(adjacency)[-1])
        for recovery in (Fraction(3, 2), Fraction(19, 10)):
            growth = tuple(Fraction(int(degree), 2) - recovery for degree in degrees)
            mean = sum(growth) / len(growth)
            deviations = tuple(sorted(rate - mean for rate in growth))
            cases.append((network, recovery, mean, deviations, int(radius > recovery)))
    labels = [case[4] for case in cases]
    mutual_information_bits = {
        "T": mutual_information([case[2] for case in cases], labels),
        "S": mutual_information([case[3] for case in cases], labels),
        "T_and_S": mutual_information([case[2:4] for case in cases], labels),
    }
    return cases, mutual_information_bits


if __name__ == "__main__":
    cases, information = calculate()
    print(json.dumps({"labels": [case[4] for case in cases], "mutual_information_bits": information}))
