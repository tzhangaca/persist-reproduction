"""Toy analytic and parity tests (synthetic only). Run from folder with env var CS_REPO=<research repo>:
python -I -B -m unittest discover -s tests -v"""
import importlib.util, os, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("pr", ROOT / "persistence_run.py"); PR = importlib.util.module_from_spec(spec); spec.loader.exec_module(PR)
REPO = Path(os.environ.get("CS_REPO", ""))


class ToyAnalytic(unittest.TestCase):
    def test_single_stratum_all_flags_fixed(self):
        # one stratum where every row is flagged -> every reallocation identical -> reference == observed
        s = pd.Series(["a"] * 6); flags = np.ones(6, dtype=np.int64); codes = np.array([0, 0, 1, 1, 2, 2])
        out = PR.kernel_reference(s, flags, codes, 3, {"all": np.array([True, True, True])}, replicates=50, seed=1)
        self.assertTrue(np.all(out["all"] == 1.0))

    def test_exact_hypergeometric_expectation(self):
        # 2 entities x 2 rows, one stratum, 2 flags: P(one entity gets both) = 2 / C(4,2) = 1/3 -> E[share] = (1/3 * 1) / 2 entities... share = (#repeat)/2
        s = pd.Series(["a"] * 4); flags = np.array([1, 1, 0, 0]); codes = np.array([0, 0, 1, 1])
        out = PR.kernel_reference(s, flags, codes, 2, {"all": np.array([True, True])}, replicates=20000, seed=3)
        self.assertAlmostEqual(out["all"].mean(), (1 / 3) * 0.5, delta=0.01)


@unittest.skipUnless(REPO.is_dir(), "CS_REPO not set")
class FrozenParityToy(unittest.TestCase):
    def test_kernel_equals_frozen_simulate(self):
        sys.path.insert(0, str(ROOT))
        from frozen_import import materialise
        with tempfile.TemporaryDirectory() as td:
            materialise(REPO, Path(td) / "pkg"); sys.path.insert(0, str(Path(td) / "pkg"))
            from fp_persistence.null_reference import simulate_context_reference
            from fp_persistence.persistence import compute_repeat_fp_by_entity, compute_persistence_summary
            rng = np.random.default_rng(0); n = 600
            tx = pd.DataFrame({"payer_id": rng.integers(0, 80, n), "event_id": np.arange(n), "legitimate": True,
                               "false_positive": (rng.random(n) < 0.1).astype("int8"), "final_stratum_id": rng.choice(["x", "y", "z", "w"], n)})
            stat = lambda c: compute_persistence_summary(compute_repeat_fp_by_entity(c, entity_column="payer_id", legitimate_column="legitimate",
                                                         false_positive_column="false_positive", exposure_min=5, exposure_max=19)).proportion
            fr = simulate_context_reference(tx, stratum_column="final_stratum_id", false_positive_column="false_positive", statistic=stat, replicates=200, rng_seed=7)
            codes, uniq = pd.factorize(tx["payer_id"], sort=True); expo = np.bincount(codes)
            kr = PR.kernel_reference(tx["final_stratum_id"], tx["false_positive"].to_numpy().astype(np.int64), codes, len(uniq),
                                     {"p": (expo >= 5) & (expo <= 19)}, replicates=200, seed=7)["p"]
            self.assertTrue(np.array_equal(np.asarray(fr.replicates), kr))


if __name__ == "__main__":
    unittest.main()
