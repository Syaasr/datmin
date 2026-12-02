"""Tier 1 Feature Coverage E2E tests (75 cases, F01-F15)."""

from __future__ import annotations

import ast
import base64
import math
import re
import tracemalloc
import unittest

import pandas as pd

from tests.helpers import (
    AMBIGUOUS_ITEMS,
    BENCHMARK_CSV_PATH,
    BENCHMARK_SUPPORTS,
    BUNDLE_ITEM_SELECTOR,
    DATA_CSV_PATH,
    DATA_JS_PATH,
    DESIGN_MD_PATH,
    FORBIDDEN_MINING_LIBS,
    INDEX_HTML_PATH,
    ONEHOT_CSV_PATH,
    README_MD_PATH,
    REQUIREMENTS_TXT_PATH,
    RULES_CSV_PATH,
    STYLE_CSS_PATH,
    APP_JS_PATH,
    BlockForbiddenImports,
    EphemeralHTTPServer,
    PlaywrightDashboardTestCase,
    compute_expected_top10_bundles,
    contrast_ratio,
    find_cells,
    get_notebook_baskets,
    get_png_outputs,
    invoke_make_rules,
    invoke_measure_memory,
    invoke_mining_algo,
    load_embedded_data_js,
    load_notebook,
    make_custom_rules_csv,
    measure_element_contrast,
    parse_css_color,
    parse_notebook_imports,
    read_csv_dicts,
    resolve_css_custom_color,
    run_notebook_fast,
    run_notebook_full,
)


class TestTier1NotebookMethodology(unittest.TestCase):
    """Tier 1 tests for notebook cleanup, methodology, algorithms, and exports (F01-F08)."""

    # F01: Sel 3 Cleanup
    def test_t1_f01_01_random_state_removed(self) -> None:
        nb = load_notebook()
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        self.assertGreaterEqual(len(code_cells), 2)
        early_sources = "\n".join(c.source for c in nb.cells[:6])
        self.assertNotIn("RANDOM_STATE", early_sources, "Unused RANDOM_STATE must be removed from setup cells")
        all_code = "\n".join(c.source for c in code_cells)
        self.assertNotIn("RANDOM_STATE", all_code)

    def test_t1_f01_02_tracemalloc_imported(self) -> None:
        nb = load_notebook()
        imports = parse_notebook_imports(nb)
        self.assertIn("tracemalloc", imports, "Notebook must import tracemalloc")

    def test_t1_f01_03_pure_python_imports_only(self) -> None:
        imports = parse_notebook_imports()
        lowered = {m.lower() for m in imports}
        for forbidden in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(forbidden, lowered, f"Forbidden mining library {forbidden!r} imported")

    def test_t1_f01_04_all_code_cells_valid_syntax(self) -> None:
        nb = load_notebook()
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code" or not cell.source.strip():
                continue
            cleaned = "\n".join(
                ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("%", "!"))
            )
            try:
                ast.parse(cleaned)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in notebook cell {idx}: {exc}")

    def test_t1_f01_05_deterministic_mining_without_seed(self) -> None:
        res = run_notebook_fast()
        baskets = get_notebook_baskets(res.namespace)
        for algo in ("apriori", "fpgrowth", "eclat"):
            run_a = invoke_mining_algo(res.namespace, algo, baskets, 0.01)
            run_b = invoke_mining_algo(res.namespace, algo, baskets, 0.01)
            self.assertEqual(set(run_a.keys()), set(run_b.keys()), f"{algo} itemsets not deterministic")

    # F02: Sel 7 NON_PRODUCT Audit
    def test_t1_f02_01_non_product_criteria_documented(self) -> None:
        nb = load_notebook()
        matches = find_cells(nb, pattern=r"NON_PRODUCT")
        self.assertTrue(matches, "Notebook must document NON_PRODUCT exclusion logic")
        combined = "\n".join(c.source for _, c in matches).lower()
        criteria_tokens = ("adjustment", "non", "event", "kriteria", "exclude", "eksklusi", "bukan")
        self.assertTrue(
            any(tok in combined for tok in criteria_tokens),
            "NON_PRODUCT cells must document exclusion criteria",
        )

    def test_t1_f02_02_ambiguous_items_reviewed(self) -> None:
        nb = load_notebook()
        full_text = "\n".join(c.source for c in nb.cells).lower()
        missing = [item for item in AMBIGUOUS_ITEMS if item.lower() not in full_text]
        self.assertEqual(missing, [], f"Ambiguous items not documented in notebook audit: {missing}")

    def test_t1_f02_03_full_population_9423_preserved(self) -> None:
        res = run_notebook_full()
        ns = res.namespace
        found_9423 = False
        for k, v in ns.items():
            if hasattr(v, "__len__") and not isinstance(v, (str, bytes, dict)):
                try:
                    if len(v) == 9423:
                        found_9423 = True
                        break
                except TypeError:
                    pass
        if not found_9423:
            self.assertIn("9,423", res.stdout.replace("9.423", "9,423"))
        self.assertTrue(
            found_9423 or "9423" in res.stdout or "9,423" in res.stdout or "9.423" in res.stdout,
            "Cleaned full population of 9,423 transactions must be preserved",
        )

    def test_t1_f02_04_multi_item_shape_5495_by_81(self) -> None:
        df = pd.read_csv(ONEHOT_CSV_PATH)
        item_cols = [c for c in df.columns if c.lower() not in {"transaction", "unnamed: 0"}]
        self.assertEqual(len(df), 5495)
        self.assertEqual(len(item_cols), 81)

    def test_t1_f02_05_non_product_excluded_from_onehot(self) -> None:
        df = pd.read_csv(ONEHOT_CSV_PATH)
        cols = set(df.columns)
        res = run_notebook_fast()
        non_product = res.namespace.get("NON_PRODUCT", set())
        self.assertTrue(non_product, "NON_PRODUCT set must be defined in notebook")
        leaked = cols.intersection(set(non_product))
        self.assertEqual(leaked, set(), f"NON_PRODUCT items leaked into basket_onehot.csv: {leaked}")

    # F03: Sel 8 Conditional Narrative & Comparison
    def test_t1_f03_01_conditional_metric_narrative(self) -> None:
        nb = load_notebook()
        md_text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown").lower()
        self.assertTrue(
            ("bersyarat" in md_text or "conditional" in md_text) and ("multi-item" in md_text or "multi item" in md_text),
            "Notebook markdown must explicitly state metrics are conditional on multi-item baskets",
        )

    def test_t1_f03_02_population_comparison_cell_exists(self) -> None:
        nb = load_notebook()
        comp_cells = [
            (i, c)
            for i, c in enumerate(nb.cells)
            if ("9423" in c.source or "9,423" in c.source or "9.423" in c.source)
            and ("5495" in c.source or "5,495" in c.source or "5.495" in c.source)
        ]
        if not comp_cells:
            # Also check cell outputs or executed stdout for comparison between full and multi-item populations
            res = run_notebook_full()
            out_norm = res.stdout.replace(".", "").replace(",", "")
            self.assertIn("9423", out_norm)
            self.assertIn("5495", out_norm)
            self.assertIn("3928", out_norm)
        else:
            self.assertGreaterEqual(len(comp_cells), 1)

    def test_t1_f03_03_retention_and_single_item_delta(self) -> None:
        res = run_notebook_full()
        norm_out = res.stdout.replace(".", "").replace(",", "")
        has_delta = "3928" in norm_out
        has_share = ("58.3" in res.stdout or "58,3" in res.stdout or "0.583" in res.stdout)
        self.assertTrue(
            has_delta or has_share,
            "Comparison output must report single-item delta (3,928) or multi-item share (~58.3%)",
        )

    def test_t1_f03_04_support_sensitivity_note_quantitative(self) -> None:
        nb = load_notebook()
        res = run_notebook_full()
        combined = "\n".join(c.source for c in nb.cells) + "\n" + res.stdout
        has_support_comp = (
            ("support" in combined.lower())
            and ("9423" in combined.replace(".", "").replace(",", ""))
            and ("5495" in combined.replace(".", "").replace(",", ""))
        )
        self.assertTrue(has_support_comp, "Comparison must report quantitative support shift between 9,423 and 5,495")

    def test_t1_f03_05_embedded_rules_meta_population_counts(self) -> None:
        data = load_embedded_data_js()
        meta = data.get("EMBEDDED_RULES_META")
        self.assertIsInstance(meta, dict, "window.EMBEDDED_RULES_META must exist in dashboard/data.js")
        self.assertEqual(meta.get("n_transactions_full"), 9423)
        self.assertEqual(meta.get("n_transactions_multi"), 5495)
        self.assertEqual(meta.get("n_items"), 81)

    # F04: Sel 18 fpgrowth() Threshold Parity
    def test_t1_f04_01_fpgrowth_division_threshold_parity(self) -> None:
        nb = load_notebook()
        fp_cells = find_cells(nb, cell_type="code", pattern=r"def\s+fpgrowth\s*\(|def\s+_build_fptree")
        self.assertTrue(fp_cells, "Could not locate fpgrowth definition cell")
        src = "\n".join(c.source for _, c in fp_cells)
        self.assertRegex(
            src,
            r"/\s*n_trx\s*>=\s*min_support|/\s*len\([^)]+\)\s*>=\s*min_support",
            "fpgrowth must use division threshold cnt / n_trx >= min_support matching apriori and eclat",
        )

    def test_t1_f04_02_fpgrowth_matches_apriori_at_005(self) -> None:
        res = run_notebook_fast()
        baskets = get_notebook_baskets(res.namespace)
        ap = invoke_mining_algo(res.namespace, "apriori", baskets, 0.005)
        fp = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.005)
        self.assertEqual(set(ap.keys()), set(fp.keys()), "fpgrowth itemsets differ from apriori at 0.005")
        for k in ap:
            self.assertAlmostEqual(ap[k], fp[k], places=12)

    def test_t1_f04_03_all_three_algos_parity_across_7_supports(self) -> None:
        res = run_notebook_fast()
        baskets = get_notebook_baskets(res.namespace)
        _, bench_rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        expected_counts = {float(r["min_support"]): int(r["itemsets"]) for r in bench_rows}
        for sup in BENCHMARK_SUPPORTS:
            ap = invoke_mining_algo(res.namespace, "apriori", baskets, sup)
            fp = invoke_mining_algo(res.namespace, "fpgrowth", baskets, sup)
            ec = invoke_mining_algo(res.namespace, "eclat", baskets, sup)
            self.assertEqual(set(ap.keys()), set(fp.keys()), f"apriori vs fpgrowth mismatch at {sup}")
            self.assertEqual(set(ap.keys()), set(ec.keys()), f"apriori vs eclat mismatch at {sup}")
            if sup in expected_counts:
                self.assertEqual(len(ap), expected_counts[sup], f"count mismatch vs CSV at {sup}")

    def test_t1_f04_04_algos_run_with_mlxtend_blocked(self) -> None:
        res = run_notebook_fast()
        sample = [{"Coffee", "Bread"}, {"Coffee", "Cake"}, {"Bread", "Cake"}, {"Coffee", "Bread"}]
        with BlockForbiddenImports():
            ap = invoke_mining_algo(res.namespace, "apriori", sample, 0.5)
            fp = invoke_mining_algo(res.namespace, "fpgrowth", sample, 0.5)
            ec = invoke_mining_algo(res.namespace, "eclat", sample, 0.5)
        self.assertEqual(set(ap.keys()), set(fp.keys()))
        self.assertEqual(set(ap.keys()), set(ec.keys()))

    def test_t1_f04_05_embedded_benchmark_meta_identical_all(self) -> None:
        data = load_embedded_data_js()
        meta = data.get("EMBEDDED_BENCHMARK_META")
        self.assertIsInstance(meta, dict)
        self.assertIs(meta.get("identical_all"), True)

    # F05: tracemalloc Memory Benchmark
    def test_t1_f05_01_measure_memory_helper_separate_from_timed(self) -> None:
        nb = load_notebook()
        mm_cells = find_cells(nb, cell_type="code", pattern=r"def\s+measure_memory\s*\(")
        self.assertTrue(mm_cells, "Notebook must define measure_memory()")
        mm_src = mm_cells[0][1].source
        self.assertIn("tracemalloc", mm_src)
        self.assertIn("get_traced_memory", mm_src)
        timed_cells = find_cells(nb, cell_type="code", pattern=r"def\s+timed\s*\(")
        if timed_cells:
            for _, cell in timed_cells:
                tree = ast.parse(cell.source)
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name == "timed":
                        seg = ast.get_source_segment(cell.source, node) or ""
                        self.assertNotIn("tracemalloc", seg)
                        self.assertNotIn("measure_memory", seg)

    def test_t1_f05_02_benchmark_csv_schema_with_memory_cols(self) -> None:
        headers, _ = read_csv_dicts(BENCHMARK_CSV_PATH)
        expected = [
            "min_support",
            "itemsets",
            "apriori",
            "fpgrowth",
            "eclat",
            "apriori_mem_kb",
            "fpgrowth_mem_kb",
            "eclat_mem_kb",
        ]
        self.assertEqual(headers, expected)

    def test_t1_f05_03_benchmark_csv_7_rows_positive_finite(self) -> None:
        _, rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        self.assertEqual(len(rows), 7)
        supports = [float(r["min_support"]) for r in rows]
        self.assertEqual(supports, BENCHMARK_SUPPORTS)
        for r in rows:
            for col in ("apriori", "fpgrowth", "eclat", "apriori_mem_kb", "fpgrowth_mem_kb", "eclat_mem_kb"):
                val = float(r[col])
                self.assertTrue(math.isfinite(val) and val > 0.0, f"Invalid {col}={val} in {r}")

    def test_t1_f05_04_embedded_benchmark_and_meta_sync(self) -> None:
        data = load_embedded_data_js()
        bench = data.get("EMBEDDED_BENCHMARK")
        meta = data.get("EMBEDDED_BENCHMARK_META")
        _, csv_rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        self.assertIsInstance(bench, list)
        self.assertEqual(len(bench), 7)
        self.assertIsInstance(meta, dict)
        self.assertEqual(meta.get("memory_unit"), "KB")
        self.assertEqual(meta.get("repeat"), 5)
        self.assertEqual(meta.get("n_transactions"), 5495)
        self.assertEqual(meta.get("n_items"), 81)
        for js_row, csv_row in zip(bench, csv_rows):
            self.assertAlmostEqual(float(js_row["min_support"]), float(csv_row["min_support"]), places=9)
            self.assertEqual(int(js_row["itemsets"]), int(csv_row["itemsets"]))
            for col in ("apriori_mem_kb", "fpgrowth_mem_kb", "eclat_mem_kb"):
                self.assertIn(col, js_row)
                self.assertAlmostEqual(float(js_row[col]), float(csv_row[col]), places=4)

    def test_t1_f05_05_measure_memory_runtime_no_trace_leak(self) -> None:
        res = run_notebook_fast()
        sample = [{"A", "B"}, {"A", "C"}, {"B", "C"}, {"A", "B", "C"}] * 10
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        peak_kb = invoke_measure_memory(res.namespace, res.namespace["apriori"], sample, 0.25)
        self.assertIsInstance(peak_kb, (int, float))
        self.assertGreater(float(peak_kb), 0.0)
        self.assertFalse(tracemalloc.is_tracing(), "measure_memory() must stop tracemalloc before returning")

    # F06: conviction and leverage in make_rules()
    def test_t1_f06_01_make_rules_outputs_leverage_and_conviction(self) -> None:
        res = run_notebook_fast()
        baskets = get_notebook_baskets(res.namespace)
        freq = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.005)
        rules = invoke_make_rules(res.namespace, freq, 0.1, n_trx=len(baskets))
        self.assertEqual(len(rules), 200)
        self.assertIn("leverage", rules[0])
        self.assertIn("conviction", rules[0])

    def test_t1_f06_02_leverage_exact_formula(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        df_oh = pd.read_csv(ONEHOT_CSV_PATH)
        n_trx = len(df_oh)
        item_sups = {c: float(df_oh[c].sum()) / n_trx for c in df_oh.columns if c.lower() not in {"transaction", "unnamed: 0"}}
        for r in rows:
            ants = [x.strip() for x in r["antecedents"].split(",")]
            cons = [x.strip() for x in r["consequents"].split(",")]
            if len(ants) == 1 and len(cons) == 1:
                sup_ab = float(r["support"])
                sup_a = item_sups[ants[0]]
                sup_b = item_sups[cons[0]]
                expected_lev = sup_ab - sup_a * sup_b
                self.assertAlmostEqual(float(r["leverage"]), expected_lev, places=5)

    def test_t1_f06_03_conviction_exact_formula(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        df_oh = pd.read_csv(ONEHOT_CSV_PATH)
        n_trx = len(df_oh)
        item_sups = {c: float(df_oh[c].sum()) / n_trx for c in df_oh.columns if c.lower() not in {"transaction", "unnamed: 0"}}
        for r in rows:
            cons = [x.strip() for x in r["consequents"].split(",")]
            conf = float(r["confidence"])
            if len(cons) == 1 and conf < 1.0 - 1e-9:
                sup_b = item_sups[cons[0]]
                expected_conv = (1.0 - sup_b) / (1.0 - conf)
                self.assertAlmostEqual(float(r["conviction"]), expected_conv, places=3)

    def test_t1_f06_04_association_rules_csv_schema_and_200_rows(self) -> None:
        headers, rows = read_csv_dicts(RULES_CSV_PATH)
        self.assertEqual(
            headers,
            ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"],
        )
        self.assertEqual(len(rows), 200)
        for r in rows:
            for col in ("support", "confidence", "lift", "leverage", "conviction"):
                self.assertTrue(math.isfinite(float(r[col])), f"Non-finite {col} in {r}")

    def test_t1_f06_05_notebook_rule_tables_display_new_metrics(self) -> None:
        nb = load_notebook()
        rule_cells = find_cells(nb, cell_type="code", pattern=r"make_rules\(")
        self.assertTrue(rule_cells)
        all_after = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        self.assertIn("leverage", all_after)
        self.assertIn("conviction", all_after)

    # F07: Time Segmentation Analysis
    def test_t1_f07_01_morning_vs_afternoon_segmentation(self) -> None:
        nb = load_notebook()
        all_text = "\n".join(c.source for c in nb.cells).lower()
        self.assertIn("morning", all_text)
        self.assertIn("afternoon", all_text)
        res = run_notebook_full()
        out_low = res.stdout.lower()
        self.assertIn("morning", out_low)
        self.assertIn("afternoon", out_low)

    def test_t1_f07_02_weekday_vs_weekend_segmentation(self) -> None:
        nb = load_notebook()
        all_text = "\n".join(c.source for c in nb.cells).lower()
        self.assertIn("weekday", all_text)
        self.assertIn("weekend", all_text)
        res = run_notebook_full()
        out_low = res.stdout.lower()
        self.assertIn("weekday", out_low)
        self.assertIn("weekend", out_low)

    def test_t1_f07_03_segmentation_uses_cleaned_multi_item_baskets(self) -> None:
        res = run_notebook_full()
        raw_df = pd.read_csv(DATA_CSV_PATH)
        non_product_low = {str(x).strip().lower() for x in res.namespace.get("NON_PRODUCT", set())}
        cleaned = raw_df[~raw_df["Item"].astype(str).str.strip().str.lower().isin(non_product_low)].copy()
        cleaned["Item_norm"] = cleaned["Item"].astype(str).str.strip().str.lower()
        expected_counts = {}
        for slice_col, vals in (("period_day", ("morning", "afternoon")), ("weekday_weekend", ("weekday", "weekend"))):
            for v in vals:
                sub = cleaned[cleaned[slice_col] == v]
                multi_trx = sub.groupby("Transaction")["Item_norm"].nunique()
                expected_counts[v] = int((multi_trx >= 2).sum())
        self.assertEqual(expected_counts["weekday"] + expected_counts["weekend"], 5495)
        out_clean = res.stdout.replace(",", "").replace(".", "")
        for seg, cnt in expected_counts.items():
            self.assertIn(str(cnt), out_clean, f"Expected multi-item segment count {cnt} for {seg} in notebook output")

    def test_t1_f07_04_segmentation_reports_non_empty_insights(self) -> None:
        res = run_notebook_full()
        out_low = res.stdout.lower()
        for seg in ("morning", "afternoon", "weekday", "weekend"):
            self.assertIn(seg, out_low)

    def test_t1_f07_05_segment_rules_satisfy_thresholds(self) -> None:
        res = run_notebook_full()
        raw_df = pd.read_csv(DATA_CSV_PATH)
        non_product_low = {str(x).strip().lower() for x in res.namespace.get("NON_PRODUCT", set())}
        cleaned = raw_df[~raw_df["Item"].astype(str).str.strip().str.lower().isin(non_product_low)].copy()
        cleaned["Item_norm"] = cleaned["Item"].astype(str).str.strip().str.capitalize()
        for slice_col, val in (("period_day", "morning"), ("period_day", "afternoon"), ("weekday_weekend", "weekday"), ("weekday_weekend", "weekend")):
            sub = cleaned[cleaned[slice_col] == val]
            baskets = [set(items) for items in sub.groupby("Transaction")["Item_norm"].unique() if len(items) >= 2]
            freq = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.005)
            rules = invoke_make_rules(res.namespace, freq, 0.2, n_trx=len(baskets))
            self.assertGreater(len(rules), 0, f"Expected rules for {val}")
            for r in rules:
                self.assertGreaterEqual(float(r["support"]), 0.005)
                self.assertGreaterEqual(float(r["confidence"]), 0.2)

    # F08: Synced Exports & PNG Preservation
    def test_t1_f08_01_nine_png_outputs_preserved(self) -> None:
        pngs = get_png_outputs()
        self.assertGreaterEqual(len(pngs), 9, f"Expected >= 9 preserved PNG outputs, got {len(pngs)}")
        for cell_idx, b64, _ in pngs:
            raw = base64.b64decode(b64)
            self.assertGreater(len(raw), 100, f"PNG output in cell {cell_idx} appears empty")

    def test_t1_f08_02_dash_conf_01_vs_best_conf_02(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        self.assertEqual(len(rows), 200)
        confs = [float(r["confidence"]) for r in rows]
        self.assertGreaterEqual(min(confs), 0.1)
        sub_02 = [c for c in confs if 0.1 <= c < 0.2]
        self.assertGreater(len(sub_02), 0, "association_rules.csv must include DASH_CONF [0.1, 0.2) rules")
        nb = load_notebook()
        src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        self.assertRegex(src, r"BEST_CONF\s*=\s*0\.2")
        self.assertRegex(src, r"DASH_CONF\s*=\s*0\.1")

    def test_t1_f08_03_data_js_100_percent_sync_with_csvs(self) -> None:
        data = load_embedded_data_js()
        _, rule_rows = read_csv_dicts(RULES_CSV_PATH)
        _, bench_rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        self.assertEqual(len(data["EMBEDDED_RULES"]), len(rule_rows))
        self.assertEqual(len(data["EMBEDDED_BENCHMARK"]), len(bench_rows))
        for js_r, csv_r in zip(data["EMBEDDED_RULES"], rule_rows):
            self.assertEqual(js_r["antecedents"], csv_r["antecedents"])
            self.assertEqual(js_r["consequents"], csv_r["consequents"])
            for col in ("support", "confidence", "lift", "leverage", "conviction"):
                self.assertAlmostEqual(float(js_r[col]), float(csv_r[col]), places=5)

    def test_t1_f08_04_zero_em_dash_in_notebook(self) -> None:
        nb = load_notebook()
        for idx, cell in enumerate(nb.cells):
            self.assertNotIn("\u2014", cell.source, f"Em-dash found in notebook cell {idx}")

    def test_t1_f08_05_notebook_export_reproduces_csvs(self) -> None:
        res = run_notebook_full()
        self.assertIn("association_rules.csv", res.exported_files)
        self.assertIn("benchmark_results.csv", res.exported_files)
        self.assertIn("dashboard/data.js", res.exported_files)
        iso_rules = pd.read_csv(pd.io.common.StringIO(res.exported_files["association_rules.csv"]))
        disk_rules = pd.read_csv(RULES_CSV_PATH)
        self.assertEqual(list(iso_rules.columns), list(disk_rules.columns))
        self.assertEqual(len(iso_rules), len(disk_rules))
        self.assertEqual(list(iso_rules["antecedents"]), list(disk_rules["antecedents"]))
        self.assertEqual(list(iso_rules["consequents"]), list(disk_rules["consequents"]))
        for col in ("support", "confidence", "lift", "leverage", "conviction"):
            max_diff = (iso_rules[col] - disk_rules[col]).abs().max()
            self.assertLess(max_diff, 1e-6, f"Mismatch in regenerated {col}: max_diff={max_diff}")


class TestTier1DashboardAndDocs(PlaywrightDashboardTestCase):
    """Tier 1 tests for dashboard features (F09-F14) and documentation (F15)."""

    # F09: Bundling Card Click & Top-10 Sync
    def test_t1_f09_01_tab2_renders_10_bundle_cards(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 10)

    def test_t1_f09_02_tab2_matches_notebook_top10_sync(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        expected = compute_expected_top10_bundles(rows, min_conf=0.2)
        self.assertEqual(len(expected), 10)
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 10)
        for idx, exp in enumerate(expected):
            txt = cards.nth(idx).inner_text()
            self.assertIn(exp["triggerItem"], txt, f"Card {idx} missing trigger {exp['triggerItem']}")
            self.assertIn(exp["pairedItem"], txt, f"Card {idx} missing pair {exp['pairedItem']}")
            self.assertIn(f"{exp['lift']:.2f}", txt, f"Card {idx} lift mismatch")

    def test_t1_f09_03_clicking_all_10_bundle_cards_recommends_pair(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        expected = compute_expected_top10_bundles(rows, min_conf=0.2)
        sess = self.open_dashboard(mode="http")
        for idx, exp in enumerate(expected):
            sess.page.locator("#clearCart").click()
            sess.switch_tab("bundling")
            cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
            self.assertEqual(cards.count(), 10, f"Expected 10 bundle cards before clicking card {idx}")
            cards.nth(idx).click()
            sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
            cart_text = sess.page.locator("#cartBox").inner_text()
            self.assertIn(exp["triggerItem"], cart_text, f"Card {idx} did not add triggerItem to cart")
            rec_text = sess.page.locator("#recResults").inner_text()
            self.assertIn(
                exp["pairedItem"],
                rec_text,
                f"Card {idx} ({exp['triggerItem']} -> {exp['pairedItem']}) missing paired recommendation",
            )

    def test_t1_f09_04_trigger_item_matches_highest_lift_antecedent(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        expected = compute_expected_top10_bundles(rows, min_conf=0.2)
        sess = self.open_dashboard(mode="http")
        for idx in (0, 4, 9):
            sess.page.locator("#clearCart").click()
            sess.switch_tab("bundling")
            cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
            self.assertEqual(cards.count(), 10, f"Expected 10 bundle cards before clicking card {idx}")
            cards.nth(idx).click()
            sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
            cart_text = sess.page.locator("#cartBox").inner_text()
            self.assertIn(expected[idx]["triggerItem"], cart_text)

    def test_t1_f09_05_tab2_subtitle_reflects_bundling_threshold(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("bundling")
        subtitle = sess.page.locator("#tab-bundling .panel-header p.muted").inner_text().lower()
        self.assertIn("lift", subtitle)
        self.assertTrue(
            "0,20" in subtitle or "0.20" in subtitle or "0,2" in subtitle or "0.2" in subtitle or "20%" in subtitle,
            f"Tab 2 subtitle must mention confidence >= 0.20 threshold; got: {subtitle!r}",
        )

    # F10: Negative Lift Badge
    def test_t1_f10_01_negative_lift_uses_tag_lift_neg_class(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Bread", "Butter", 0.05, 0.30, 0.75, -0.02, 0.85),
                ("Bread", "Jam", 0.05, 0.40, 2.10, 0.03, 1.40),
            ]
        )
        sess.upload_csv_bytes("neg_lift.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        neg_badges = sess.page.locator("#recResults .tag-lift-neg")
        self.assertEqual(neg_badges.count(), 1, "Expected .tag-lift-neg badge for lift=0.75 rule")

    def test_t1_f10_02_tag_lift_neg_not_positive_green(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Bread", "Butter", 0.05, 0.30, 0.75, -0.02, 0.85),
                ("Bread", "Jam", 0.05, 0.40, 2.10, 0.03, 1.40),
            ]
        )
        sess.upload_csv_bytes("neg_pos.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        neg = sess.page.locator("#recResults .tag-lift-neg")
        self.assertGreater(neg.count(), 0)
        neg_bg = neg.first.evaluate("el => getComputedStyle(el).backgroundColor")
        neg_fg = neg.first.evaluate("el => getComputedStyle(el).color")
        pos = sess.page.locator("#recResults .tag-lift:not(.tag-lift-neg)").first
        pos_bg = pos.evaluate("el => getComputedStyle(el).backgroundColor")
        pos_fg = pos.evaluate("el => getComputedStyle(el).color")
        self.assertNotEqual((neg_fg, neg_bg), (pos_fg, pos_bg), "Negative lift badge must not look identical to positive lift")

    def test_t1_f10_03_tag_lift_neg_wcag_aa_contrast(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Bread", "Butter", 0.05, 0.30, 0.75, -0.02, 0.85)])
        sess.upload_csv_bytes("neg_contrast.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        measurements = measure_element_contrast(sess.page, "#recResults .tag-lift-neg")
        self.assertGreater(len(measurements), 0, "Expected visible .tag-lift-neg badge")
        self.assertGreaterEqual(measurements[0]["ratio"], 4.5)

    def test_t1_f10_04_positive_lift_excludes_tag_lift_neg(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Bread", "Jam", 0.05, 0.40, 2.10, 0.03, 1.40)])
        sess.upload_csv_bytes("pos_only.csv", csv_bytes)
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 0)
        self.assertGreater(sess.page.locator("#recResults .tag-lift").count(), 0)

    def test_t1_f10_05_negative_lift_non_color_label(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Bread", "Butter", 0.05, 0.30, 0.75, -0.02, 0.85)])
        sess.upload_csv_bytes("neg_label.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        neg = sess.page.locator("#recResults .tag-lift-neg")
        self.assertGreater(neg.count(), 0)
        txt = neg.first.inner_text().lower()
        self.assertIn("0.75", txt)

    # F11: Same-File #csvUpload Reset
    def test_t1_f11_01_reupload_same_filename_triggers_reload(self) -> None:
        sess = self.open_dashboard(mode="http")
        v1 = make_custom_rules_csv([("Alpha", "Beta", 0.1, 0.5, 2.0, 0.05, 1.5)])
        v2 = make_custom_rules_csv(
            [
                ("Gamma", "Delta", 0.1, 0.6, 3.0, 0.06, 2.0),
                ("Gamma", "Epsilon", 0.1, 0.4, 1.8, 0.03, 1.3),
            ]
        )
        sess.upload_csv_bytes("custom.csv", v1)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "1")
        sess.upload_csv_bytes("custom.csv", v2)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "2")
        self.assertIn("Gamma", sess.page.locator("#itemPicker").inner_text())

    def test_t1_f11_02_csv_upload_input_value_reset(self) -> None:
        sess = self.open_dashboard(mode="http")
        v1 = make_custom_rules_csv([("Alpha", "Beta", 0.1, 0.5, 2.0, 0.05, 1.5)])
        sess.upload_csv_bytes("reset_check.csv", v1)
        val = sess.page.locator("#csvUpload").evaluate("el => el.value")
        self.assertEqual(val, "", "#csvUpload value must reset to empty string after upload")

    def test_t1_f11_03_upload_different_filenames_sequentially(self) -> None:
        sess = self.open_dashboard(mode="http")
        a = make_custom_rules_csv([("ItemA", "ItemB", 0.1, 0.5, 2.0, 0.05, 1.5)])
        b = make_custom_rules_csv(
            [
                ("ItemC", "ItemD", 0.2, 0.7, 3.1, 0.08, 2.5),
                ("ItemE", "ItemF", 0.2, 0.6, 2.2, 0.05, 1.9),
            ]
        )
        sess.upload_csv_bytes("rules_a.csv", a)
        self.assertIn("rules_a.csv", sess.page.locator("#kpiSource").inner_text())
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "1")
        sess.upload_csv_bytes("rules_b.csv", b)
        self.assertIn("rules_b.csv", sess.page.locator("#kpiSource").inner_text())
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "2")

    def test_t1_f11_04_multi_item_quoted_csv_parsed_cleanly(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Coffee, Bread", "Pastry, Cake", 0.05, 0.45, 2.2, 0.03, 1.6)])
        sess.upload_csv_bytes("quoted.csv", csv_bytes)
        picker_text = sess.page.locator("#itemPicker").inner_text()
        for item in ("Coffee", "Bread", "Pastry", "Cake"):
            self.assertIn(item, picker_text)

    def test_t1_f11_05_upload_updates_kpi_telemetry_bar(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Tea", "Scone", 0.08, 0.50, 3.50, 0.05, 1.8),
                ("Coffee", "Muffin", 0.10, 0.40, 1.90, 0.03, 1.4),
                ("Juice", "Toast", 0.05, 0.25, 0.80, -0.01, 0.9),
            ]
        )
        sess.upload_csv_bytes("three_rules.csv", csv_bytes)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "3")
        self.assertEqual(sess.page.locator("#kpiPositive").inner_text().strip(), "2")
        self.assertEqual(sess.page.locator("#kpiItems").inner_text().strip(), "6")
        self.assertIn("3.50", sess.page.locator("#kpiMaxLift").inner_text())
        self.assertIn("Tea", sess.page.locator("#kpiTopRule").inner_text())

    # F12: Dynamic Slider Ranges
    def test_t1_f12_01_filter_conf_max_adapts_to_csv(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("A", "B", 0.1, 0.96, 2.0, 0.05, 5.0)])
        sess.upload_csv_bytes("high_conf.csv", csv_bytes)
        max_attr = float(sess.page.locator("#filterConf").get_attribute("max") or "0")
        self.assertGreaterEqual(max_attr, 0.96)

    def test_t1_f12_02_filter_lift_max_adapts_to_high_lift_csv(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("A", "B", 0.1, 0.6, 8.4, 0.05, 2.0),
                ("C", "D", 0.1, 0.5, 2.1, 0.02, 1.5),
            ]
        )
        sess.upload_csv_bytes("high_lift.csv", csv_bytes)
        max_attr = float(sess.page.locator("#filterLift").get_attribute("max") or "0")
        self.assertGreaterEqual(max_attr, 8.4)
        sess.switch_tab("rules")
        sess.set_range_value("#filterLift", "5.0")
        self.assertEqual(sess.page.locator("#rulesTableBody tr").count(), 1)

    def test_t1_f12_03_rec_min_lift_max_adapts_to_csv(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("A", "B", 0.1, 0.6, 8.4, 0.05, 2.0)])
        sess.upload_csv_bytes("high_rec_lift.csv", csv_bytes)
        max_attr = float(sess.page.locator("#recMinLift").get_attribute("max") or "0")
        self.assertGreaterEqual(max_attr, 8.4)

    def test_t1_f12_04_slider_values_clamp_on_smaller_csv(self) -> None:
        sess = self.open_dashboard(mode="http")
        high = make_custom_rules_csv([("A", "B", 0.1, 0.8, 8.0, 0.05, 2.0)])
        low = make_custom_rules_csv([("X", "Y", 0.1, 0.3, 1.5, 0.02, 1.2)])
        sess.upload_csv_bytes("high.csv", high)
        sess.switch_tab("rules")
        sess.set_range_value("#filterLift", "5.0")
        sess.upload_csv_bytes("low.csv", low)
        cur_val = float(sess.page.locator("#filterLift").input_value())
        disp_val = float(sess.page.locator("#valLift").inner_text())
        self.assertLessEqual(cur_val, 1.5 + 1e-6)
        self.assertAlmostEqual(cur_val, disp_val, places=2)

    def test_t1_f12_05_default_slider_max_covers_default_rules(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        max_conf = max(float(r["confidence"]) for r in rows)
        max_lift = max(float(r["lift"]) for r in rows)
        sess = self.open_dashboard(mode="http")
        slider_conf_max = float(sess.page.locator("#filterConf").get_attribute("max") or "0")
        slider_lift_max = float(sess.page.locator("#filterLift").get_attribute("max") or "0")
        self.assertGreaterEqual(slider_conf_max, max_conf)
        self.assertGreaterEqual(slider_lift_max, max_lift)

    # F13: .bench-fill min-width & Dynamic Dashboard Metadata
    def test_t1_f13_01_bench_fill_min_width_3px(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("benchmark")
        bars = sess.page.locator("#benchmarkVisual .bench-fill")
        count = bars.count()
        self.assertGreater(count, 0)
        for i in range(count):
            min_w = bars.nth(i).evaluate("el => getComputedStyle(el).minWidth")
            rect_w = bars.nth(i).evaluate("el => el.getBoundingClientRect().width")
            self.assertEqual(min_w, "3px", f"Bar {i} minWidth was {min_w!r}")
            self.assertGreaterEqual(rect_w, 3.0, f"Bar {i} rendered width < 3px")

    def test_t1_f13_02_footer_meta_displays_default_counts(self) -> None:
        sess = self.open_dashboard(mode="http")
        footer_meta = sess.page.locator("#footerMeta")
        self.assertGreater(footer_meta.count(), 0, "Expected #footerMeta element per PROJECT.md Contract 3")
        txt = footer_meta.inner_text()
        self.assertTrue("5.495" in txt or "5,495" in txt or "5495" in txt, f"Unexpected default footerMeta: {txt!r}")

    def test_t1_f13_03_footer_meta_and_rules_subtitle_update_on_csv(self) -> None:
        sess = self.open_dashboard(mode="http")
        footer_meta = sess.page.locator("#footerMeta")
        rules_sub = sess.page.locator("#rulesSubtitle")
        self.assertGreater(footer_meta.count(), 0, "Expected #footerMeta element")
        self.assertGreater(rules_sub.count(), 0, "Expected #rulesSubtitle element")
        csv_bytes = make_custom_rules_csv(
            [
                ("Laptop", "Mouse", 0.02, 0.35, 2.5, 0.01, 1.4),
                ("Monitor", "Cable", 0.04, 0.55, 3.1, 0.02, 1.8),
            ]
        )
        sess.upload_csv_bytes("tech.csv", csv_bytes)
        f_txt = footer_meta.inner_text()
        self.assertNotIn("5.495", f_txt)
        sess.switch_tab("rules")
        s_txt = rules_sub.inner_text()
        self.assertTrue("0,02" in s_txt or "0.02" in s_txt, f"Expected custom min support in #rulesSubtitle, got: {s_txt!r}")
        self.assertTrue("0,35" in s_txt or "0.35" in s_txt, f"Expected custom min conf in #rulesSubtitle, got: {s_txt!r}")

    def test_t1_f13_04_preset_buttons_adapt_dynamically(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Laptop", "Mouse", 0.05, 0.50, 2.0, 0.02, 1.5)])
        sess.upload_csv_bytes("non_bakery.csv", csv_bytes)
        visible_presets = sess.page.locator(".preset-btn:visible")
        self.assertEqual(visible_presets.count(), 0, "Dead bakery preset buttons must be hidden for custom CSV")
        self.assertEqual(sess.page.locator(".preset-bar:visible").count(), 0)

    def test_t1_f13_05_category_buttons_adapt_when_empty(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("WidgetA", "WidgetB", 0.05, 0.50, 2.0, 0.02, 1.5)])
        sess.upload_csv_bytes("widgets.csv", csv_bytes)
        visible_cats = sess.page.locator("#categoryBar .cat-btn:visible")
        for i in range(visible_cats.count()):
            data_cat = visible_cats.nth(i).get_attribute("data-cat")
            self.assertEqual(data_cat, "all", f"Empty category button {data_cat!r} should be hidden")

    # F14: Dashboard antislop & file:// Compliance
    def test_t1_f14_01_file_mode_zero_console_and_page_errors(self) -> None:
        sess = self.open_dashboard(mode="file")
        sess.assert_clean_telemetry()
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "200")

    def test_t1_f14_02_http_mode_zero_console_and_page_errors(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.assert_clean_telemetry()
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "200")

    def test_t1_f14_03_bar_fp_and_border_strong_wcag_nontext_contrast(self) -> None:
        sess = self.open_dashboard(mode="http")
        for token in ("--color-bar-fp", "--color-border-strong"):
            raw = sess.page.evaluate(
                f"() => getComputedStyle(document.documentElement).getPropertyValue({token!r}).trim()"
            )
            self.assertTrue(raw, f"CSS token {token} must be defined")
            fg = resolve_css_custom_color(sess.page, token)
            bg = resolve_css_custom_color(sess.page, "--color-surface")
            ratio = contrast_ratio(fg, bg)
            self.assertGreaterEqual(ratio, 3.0, f"{token} contrast {ratio:.2f} < 3.0 against --color-surface")

    def test_t1_f14_04_zero_em_dash_in_dashboard_and_design(self) -> None:
        for path in (INDEX_HTML_PATH, APP_JS_PATH, STYLE_CSS_PATH, DATA_JS_PATH, DESIGN_MD_PATH):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em-dash found in {path.name}")

    def test_t1_f14_05_keyboard_navigation_and_focus_visible(self) -> None:
        sess = self.open_dashboard(mode="http")
        tab_btn = sess.page.locator("#tab-btn-rules")
        tab_btn.focus()
        sess.page.keyboard.press("Enter")
        sess.page.wait_for_selector("#tab-rules.active", timeout=3000)
        slider = sess.page.locator("#filterConf")
        slider.focus()
        focus_styles = slider.evaluate(
            "el => { const s = getComputedStyle(el); return { outlineStyle: s.outlineStyle, outlineWidth: s.outlineWidth, boxShadow: s.boxShadow }; }"
        )
        has_visible_focus = (
            (focus_styles["outlineStyle"] != "none" and focus_styles["outlineWidth"] != "0px")
            or focus_styles["boxShadow"] != "none"
        )
        self.assertTrue(has_visible_focus, f"Expected visible focus indicator on #filterConf, got {focus_styles}")

    # F15: README.md & requirements.txt
    def test_t1_f15_01_readme_has_notebook_and_dashboard_instructions(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md must exist at repository root")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        low = txt.lower()
        self.assertIn("analisis_toko_roti_apriori_fpgrowth_eclat.ipynb", txt)
        self.assertIn("dashboard/index.html", txt)
        self.assertIn("http.server", low)
        self.assertIn("file://", low)

    def test_t1_f15_02_readme_documents_pure_python_and_verified_counts(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md must exist")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        low = txt.lower()
        self.assertTrue("from scratch" in low or "from-scratch" in low or "tanpa mlxtend" in low or "pure python" in low or "python murni" in low)
        norm = txt.replace(".", "").replace(",", "")
        for count in ("9423", "5495", "81", "200"):
            self.assertIn(count, norm, f"README.md missing verified count {count}")

    def test_t1_f15_03_requirements_txt_excludes_forbidden_libs(self) -> None:
        self.assertTrue(REQUIREMENTS_TXT_PATH.exists(), "requirements.txt must exist at repository root")
        txt = REQUIREMENTS_TXT_PATH.read_text(encoding="utf-8").lower()
        for req in ("pandas", "numpy", "matplotlib", "seaborn"):
            self.assertIn(req, txt, f"requirements.txt missing {req}")
        for forbidden in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(forbidden, txt, f"requirements.txt must not list {forbidden}")

    def test_t1_f15_04_readme_complies_with_antislop_copywriting(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md must exist")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", txt, "README.md must not contain em-dash")
        low = txt.lower()
        for buzz in ("revolutionary", "seamless", "cutting-edge", "cutting edge", "next-generation", "next generation", "ai-powered", "ai powered", "game-changer"):
            self.assertNotIn(buzz, low, f"README.md contains AI buzzword {buzz!r}")
        for emoji in ("\U0001f680", "\u2728", "\U0001f525", "\U0001f4a1"):
            self.assertNotIn(emoji, txt, f"README.md contains decorative emoji {emoji!r}")

    def test_t1_f15_05_requirements_txt_valid_pip_syntax(self) -> None:
        self.assertTrue(REQUIREMENTS_TXT_PATH.exists(), "requirements.txt must exist")
        lines = REQUIREMENTS_TXT_PATH.read_text(encoding="utf-8").splitlines()
        pep508_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?(\s*(==|!=|>=|<=|>|<|~=)\s*[A-Za-z0-9.*+_!-]+(\s*,\s*(==|!=|>=|<=|>|<|~=)\s*[A-Za-z0-9.*+_!-]+)*)?(\s*;.+)?$")
        parsed_count = 0
        for raw in lines:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            self.assertRegex(line, pep508_re, f"Invalid pip requirement syntax: {raw!r}")
            parsed_count += 1
        self.assertGreaterEqual(parsed_count, 4)


if __name__ == "__main__":
    unittest.main()
