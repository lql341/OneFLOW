import importlib.util
import pathlib
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "nantrace", pathlib.Path(__file__).with_name("summarize-nan-trace.py"))
nantrace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nantrace)


class QSumCompareTest(unittest.TestCase):
    def test_parse_prefixed_qsum_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "trace-lines.txt"
            path.write_text(
                "cpu: TRACE_QSUM step=1 inner=1 rank=0 zid=0 nCells=4 "
                "eq0_sum=1.0 eq0_abs=1.0 eq0_max=1.0\n"
                "hip: TRACE_QSUM step=1 inner=1 rank=0 zid=0 nCells=4 "
                "eq0_sum=1.0 eq0_abs=1.0 eq0_max=1.0\n"
                "noise without an arm prefix\n")
            rows, sick, qsums, arms = nantrace.parse(str(path))
            self.assertEqual(arms, {"cpu", "hip"})
            self.assertEqual(rows, {})
            self.assertEqual(sick, [])
            self.assertEqual(qsums[("cpu", 1, 0)]["eq0_sum"], "1.0")
            self.assertEqual(qsums[("hip", 1, 0)]["eq0_abs"], "1.0")

    def test_identical_pairs_are_same(self):
        fields = {"0_sum": "1.0", "0_abs": "1.0", "0_max": "1.0"}
        qsums = {("cpu", 1, 0): dict(fields), ("hip", 1, 0): dict(fields)}
        report = nantrace.compare_qsums(qsums)
        self.assertEqual(report["pairs"][0]["verdict"], "same")
        self.assertIsNone(report["first_difference"])
        self.assertEqual(report["equation_counts"], {})
        self.assertEqual(report["missing"], [])

    def test_differing_equation_reported_with_magnitude(self):
        qsums = {
            ("cpu", 1, 3): {"eq3_sum": "1.0", "eq3_max": "2.0"},
            ("hip", 1, 3): {"eq3_sum": "1.000000000000087", "eq3_max": "2.0"},
        }
        report = nantrace.compare_qsums(qsums)
        first = report["first_difference"]
        self.assertEqual((first["step"], first["rank"]), (1, 3))
        self.assertEqual(first["fields"], ["eq3_sum"])
        self.assertAlmostEqual(first["magnitudes"]["eq3_sum"], 8.7e-14)
        self.assertEqual(report["equation_counts"], {"eq3": 1})

    def test_unpaired_records_reported(self):
        qsums = {
            ("cpu", 1, 0): {"0_sum": "1.0"},
            ("hip", 2, 0): {"0_sum": "1.0"},
        }
        report = nantrace.compare_qsums(qsums)
        self.assertEqual(
            report["missing"], [("hip", 1, 0), ("cpu", 2, 0)])
        self.assertEqual(report["pairs"], [])
        self.assertIsNone(report["first_difference"])


if __name__ == "__main__":
    unittest.main()
