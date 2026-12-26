"""Exercise the notebook functions without downloading data or training."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def notebook_functions():
    notebook = json.loads(Path(__file__).with_name("recommender.ipynb").read_text())
    namespace = dict(np=np, Bounds=Bounds, LinearConstraint=LinearConstraint, milp=milp)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in {"ndcg5", "choose_feed"}:
                    exec(compile(ast.Module([node], []), "notebook", "exec"), namespace)
    return namespace["ndcg5"], namespace["choose_feed"]


ndcg5, choose_feed = notebook_functions()


class RankingTests(unittest.TestCase):
    def test_rank_discount(self):
        self.assertEqual(ndcg5([1, 0, 0, 0, 0]), 1)
        self.assertAlmostEqual(ndcg5([0, 1, 0, 0, 0]), 1 / np.log2(3))
        self.assertEqual(ndcg5([0] * 5 + [1]), 0)

    def test_topic_constraint(self):
        scores = [7, 6, 5, 4, 3, 2, 1]
        topics = list("AAAAABC")
        self.assertEqual(set(choose_feed(scores, topics, 1)), {0, 1, 2, 3, 4})
        self.assertEqual(set(choose_feed(scores, topics, 3)), {0, 1, 2, 5, 6})
        self.assertIsNone(choose_feed(scores, topics, 4))
