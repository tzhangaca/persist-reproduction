"""Synthetic fixture tests for the recount tool (no real data)."""
import csv, importlib.util, sys, tempfile, unittest
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("cnt", Path(__file__).resolve().parents[1] / "tools/count_audit_entity_exposure.py"); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)

def days(n, start=1):  # 2020-01-01 .. distinct days
    import datetime as dt
    return [(dt.date(2020, 1, 1) + dt.timedelta(d)).isoformat() for d in range(start - 1, start - 1 + n)]

class Buckets(unittest.TestCase):
    def test_boundaries_and_zero(self):
        exp = {"a": 1, "b": 2, "c": 4, "d": 5, "e": 19, "f": 20, "g": 33}
        s = C.summarize(exp, set(exp) | {"z"}, 100, sum(exp.values()), ["d1"], Counter())
        self.assertEqual((s["n_0"], s["n_1"], s["n_2_4"], s["n_5_19"], s["n_20_plus"]), (1, 1, 2, 2, 2))
        self.assertEqual(s["total_all_audit_entities"], 8); self.assertEqual(s["total_entities_with_legit_audit"], 7); self.assertTrue(s["reconciles"])
    def test_audit_window_last_31(self):
        d = set(days(40)); self.assertEqual(C.audit_days_from(d), sorted(d)[-31:])
        with self.assertRaises(ValueError): C.audit_days_from(set(days(30)))

class StreamedB(unittest.TestCase):
    def _sparkov(self, rows):
        td = tempfile.TemporaryDirectory(); p = Path(td.name) / "fraudTrain.csv"
        with p.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["", "trans_date_trans_time", "cc_num", "is_fraud", "amt", "trans_num"])
            for i, (d, e, lab) in enumerate(rows): w.writerow([i, d + " 12:00:00", e, lab, 1.0, f"t{i}"])
        return td, p
    def test_cross_window_zero_legit_and_label_semantics(self):
        ds = days(40); rows = [(ds[0], "OLD", 0)] * 3                    # pre-audit only -> excluded
        rows += [(ds[-1], "FRAUDONLY", 1)]                                # audit entity, 0 legit
        rows += [(ds[-2], "ONE", 0)] + [(d, "TWENTY", 0) for d in ds[-20:]] + [(ds[-5], "FIVE", 0)] * 5
        rows += [(d, "FILL", 1) for d in ds]                              # make all 40 days present
        td, p = self._sparkov(rows)
        s, _ = C.impl_b("sparkov", [p])
        self.assertEqual(s["n_0"], 2)   # FRAUDONLY and FILL (fraud-only in audit)
        self.assertEqual((s["n_1"], s["n_5_19"], s["n_20_plus"]), (1, 1, 1)); self.assertTrue(s["reconciles"]); td.cleanup()
    def test_missing_id_rejected(self):
        ds = days(31); td, p = self._sparkov([(d, "", 0) for d in ds])
        with self.assertRaises(ValueError): C.impl_b("sparkov", [p]); 
        td.cleanup()
    def test_reversed_label_encoding_rejected(self):
        ds = days(31); td, p = self._sparkov([(d, "A", "No") for d in ds])
        with self.assertRaises(ValueError): C.impl_b("sparkov", [p])
        td.cleanup()
    def test_ibm_labels_and_tuple_entity(self):
        td = tempfile.TemporaryDirectory(); p = Path(td.name) / "card_transaction.v1.csv"
        import datetime as dt
        with p.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Is Fraud?"])
            for k in range(35):
                d = dt.date(2019, 1, 1) + dt.timedelta(k); w.writerow([1, 0, d.year, d.month, d.day, "10:00", "$1.00", "No"])
            d = dt.date(2019, 2, 4); w.writerow([1, 1, d.year, d.month, d.day, "10:00", "$1.00", "Yes"]); w.writerow([10, 0, d.year, d.month, d.day, "11:00", "$1.00", " No "])
        s, _ = C.impl_b("ibm", [p])
        self.assertEqual(s["total_all_audit_entities"], 3); self.assertEqual(s["n_20_plus"], 1); self.assertEqual(s["n_0"], 1); self.assertEqual(s["n_1"], 1)
        self.assertEqual(s["audit_label_counts"], {"fraud": 1, "legit": 32}); td.cleanup()
    def test_duplicate_rows_counted_as_rows(self):
        ds = days(31); td, p = self._sparkov([(d, "A", 0) for d in ds] + [(ds[0], "A", 0)])
        s, _ = C.impl_b("sparkov", [p]); self.assertEqual(s["legitimate_audit_rows"], 32); td.cleanup()

if __name__ == "__main__": unittest.main()
