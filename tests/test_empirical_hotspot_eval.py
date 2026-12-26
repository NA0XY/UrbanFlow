import ast
import unittest
from pathlib import Path


class EmpiricalHotspotEvalScriptTest(unittest.TestCase):
    def test_main_does_not_shadow_score_years_function(self):
        script_path = Path(__file__).resolve().parents[1] / "empirical_hotspot_eval.py"
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        assigned_names = {
            node.id
            for node in ast.walk(main)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        self.assertNotIn("score_years", assigned_names)


if __name__ == "__main__":
    unittest.main()
