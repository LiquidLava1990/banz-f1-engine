import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from route_budget import summarize


class RouteBudgetTest(unittest.TestCase):
    def test_ids_resolve_width_between_sampled_sizes(self):
        # Five identical users require a fifth slot to read each weight once.
        digest = 14695981039346656037
        ids = []
        for layer in range(42):
            row = list(range(8))*5
            ids.append(f"ROUTE_IDS,5,4,{layer}," + ",".join(map(str, row)))
            for expert in row:
                digest = ((digest ^ expert)*1099511628211) % 2**64
        samples = [f"ROUTE_SAMPLE,{r},5,4,42,336,672,{digest}" for r in range(4)]
        groups = [f"ROUTE_GROUPS,{r},5,4,672,672,336,336,{digest}" for r in range(4)]
        rows = samples+groups+ids
        self.assertEqual(summarize(rows, "glm53", 5, 1, 3)["stream90_first_fitting_width"], 8)
        verified = summarize(rows, "glm53", 5, 1, 3, verify_ids=True)
        self.assertEqual(verified["stream90_first_fitting_width"], 5)
        self.assertEqual(verified["max_expert_rows"], 5)
        slow = summarize(rows, "glm53", 5, 1, 3, verify_ids=True, stream_gbps=2000)
        self.assertEqual(slow["stream90_first_fitting_width"], 0)
        self.assertGreater(slow["stream90_deficit_GB"], 0)

    def test_recount_all_layers_and_reject_stale_or_missing_ids(self):
        for model, depth, ranks in (("qwen4", 40, 1), ("glm53", 42, 4)):
            digest = 14695981039346656037
            ids = []
            for layer in range(depth):
                row = list(range(8)) * 2
                ids.append(f"ROUTE_IDS,2,4,{layer}," + ",".join(map(str, row)))
                for expert in row:
                    digest = ((digest ^ expert)*1099511628211) % 2**64
            n = 8*depth
            samples = [f"ROUTE_SAMPLE,{r},2,4,{depth},{n},{n},{digest}" for r in range(ranks)]
            groups = [f"ROUTE_GROUPS,{r},2,4,{n},{n},{n},{n},{digest}" for r in range(ranks)]
            def verify(records):
                return summarize(records, model, 2, 1, 3, verify_ids=True)
            self.assertEqual(verify(samples+groups+ids[::-1])["ids_per_layer"], 8)
            for invalid in (ids[:-1], ids+ids[:1], [],
                            [ids[0].replace(",0,1,2,", ",1,0,2,")]+ids[1:],
                            [ids[0].replace(",0,1,2,", ",1,1,2,")]+ids[1:]):
                with self.assertRaises(ValueError):
                    verify(samples+groups+invalid)
            with self.assertRaises(ValueError):
                verify(samples+ids)

    def test_reuse_is_limited_to_the_optimized_projection(self):
        one = summarize(["ROUTE_SAMPLE,0,1,3,40,320,0,42"], "qwen4", 1, 1, 2)
        self.assertEqual(one["down_pair_max_GB"], 0)
        self.assertEqual(one["gu_pair_ceiling_pct"], one["per_route_ceiling_pct"])
        self.assertEqual(one["down_full_reuse_ceiling_pct"], one["per_route_ceiling_pct"])
        rows = [f"ROUTE_SAMPLE,{r},4,4,42,336,672,42" for r in range(4)]
        result = summarize(rows, "glm53", 4, 1, 3, stream_gbps=2000)
        saved = 672 * 4096 * 512 / 1e9
        self.assertAlmostEqual(result["gu_pair_max_GB"], 2*saved)
        self.assertAlmostEqual(result["gu_pair_stream_ms"], saved)
        useful = result["useful_GB"]
        base = useful + result["state_write_GB"]
        # Four identical rows per expert need two gate/up loads each and
        # four down loads. Five redundant matrices remain per expert.
        matrix = 336 * 4096 * 512 / 1e9
        self.assertAlmostEqual(result["gu_pair_ceiling_pct"], 100*useful/(base+5*matrix))
        self.assertAlmostEqual(result["gu_full_reuse_ceiling_pct"], 100*useful/(base+3*matrix))
        self.assertAlmostEqual(result["down_pair_max_GB"], saved)
        self.assertAlmostEqual(result["down_pair_stream_ms"], saved/2)
        self.assertLess(result["per_route_ceiling_pct"], result["down_pair_ceiling_pct"])
        self.assertLess(result["down_pair_ceiling_pct"], result["down_full_reuse_ceiling_pct"])
        self.assertLess(result["down_full_reuse_ceiling_pct"], result["paired_ceiling_pct"])

    def test_mixed_traffic_constraints(self):
        rows = ["ROUTE_SAMPLE,0,4,3,40,320,640,42", "ROUTE_GROUPS,0,4,3,640,320,320,320,42"]
        ref = summarize(rows, "qwen4", 4, 1, 2)
        peak = summarize(rows, "qwen4", 4, 1, 2, stream_gbps=2450)
        self.assertEqual(ref["useful_GB"], peak["useful_GB"])
        self.assertLess(ref["stream90_slack_us"], 0)
        self.assertEqual(ref["stream90_first_fitting_width"], 0)
        self.assertEqual(peak["stream90_first_fitting_width"], 4)
        self.assertAlmostEqual(peak["stream_mixed_ms"], ref["peak_mixed_floor_ms"])
        self.assertAlmostEqual(peak["stream90_slack_us"]*0.00245, peak["peak90_slack_GB"])
        for bad in (0, -1, float("nan"), float("inf"), 2451):
            with self.assertRaises(ValueError):
                summarize(rows, "qwen4", 4, 1, 2, stream_gbps=bad)

    def test_group_counts_and_matched_time(self):
        # Four identical rows per expert, one pass at width four.
        sample = "ROUTE_SAMPLE,0,4,3,40,320,640,42"
        groups = "ROUTE_GROUPS,0,4,3,640,320,320,320,42"
        r = summarize([groups, sample], "qwen4", 4, 1, 2, step_ms=10)
        self.assertEqual(r["group4_extra_GB"], 0)
        self.assertEqual(r["group4_ceiling_pct"], r["read_ceiling_pct"])
        self.assertAlmostEqual(r["group3_ceiling_pct"], r["paired_ceiling_pct"])
        self.assertAlmostEqual(r["modeled_useful_pct"], 100*r["useful_GB"]/24.5)
        self.assertAlmostEqual(r["gap90_ms"], 10-r["target90_ms"])
        for bad in [groups+"1", groups.replace("640", "300"), groups.replace("320", "321")]:
            with self.assertRaises(ValueError):
                summarize([sample, bad], "qwen4", 4, 1, 2)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                summarize([sample], "qwen4", 4, 1, 2, step_ms=bad)

    def test_missing_and_inconsistent_group_records(self):
        rows = [f"ROUTE_SAMPLE,{i},16,4,42,1344,2016,123" for i in range(4)]
        groups = [f"ROUTE_GROUPS,{i},16,4,2688,1344,1344,1344,123" for i in range(4)]
        for invalid in (groups[:3], groups+[groups[0]], groups[:3]+[groups[3].replace("2688","2000")]):
            with self.assertRaises(ValueError):
                summarize(rows+invalid, "glm53", 16, 1, 3)
        with self.assertRaises(ValueError):
            summarize(["ROUTE_SAMPLE,0,4,3,40,320,0,42"], "qwen4", 4, 1, 2)

    def test_qwen_single(self):
        row = ["ROUTE_SAMPLE,0,1,3,40,320,0,42"]
        result = summarize(row, "qwen4", 1, 1, 2)
        self.assertEqual(result["ids_per_layer"], 8)
        self.assertAlmostEqual(result["useful_GB"], 5.6769, places=4)
        self.assertEqual(result["per_route_extra_GB"], 0)
        self.assertEqual(result["per_route_ceiling_pct"], result["read_ceiling_pct"])

    def test_tp4_32_repeated_reads(self):
        rows = [f"ROUTE_SAMPLE,{rank},32,4,42,5376,5376,123" for rank in range(4)]
        result = summarize(rows, "glm53", 32, 1, 3)
        self.assertEqual(result["per_route_extra_GB"], 42*128*4096*512*3/1e9)
        self.assertLess(result["per_route_ceiling_pct"], 70)
        self.assertGreater(result["per_route_excess70_GB"], 0)
        self.assertGreater(result["per_route_excess90_GB"], result["per_route_excess70_GB"])
        with self.assertRaises(ValueError):
            summarize(rows, "glm53", 32, 0, 3)

    def test_tp_replicated_routes(self):
        rows = [f"ROUTE_SAMPLE,{rank},16,4,42,1344,2016,123" for rank in range(4)]
        self.assertEqual(summarize(rows, "glm53", 16, 1, 3)["ids_per_layer"], 32)
        for bad in (rows[:-1], rows + rows[:1], rows[:3] + [rows[3]+"4"]):
            with self.assertRaises(ValueError):
                summarize(bad, "glm53", 16, 1, 3)


if __name__ == "__main__":
    unittest.main()
