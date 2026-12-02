"""Tier 2 Boundary, Corner, and Negative E2E tests (78 cases, F01-F15)."""

from __future__ import annotations

import ast
import base64
import math
import re
import tracemalloc
import unittest
import urllib.request

import nbformat
import pandas as pd

from tests.helpers import (
    AMBIGUOUS_ITEMS,
    APP_JS_PATH,
    BENCHMARK_CSV_PATH,
    BUNDLE_ITEM_SELECTOR,
    DATA_CSV_PATH,
    DATA_JS_PATH,
    FORBIDDEN_MINING_LIBS,
    INDEX_HTML_PATH,
    ONEHOT_CSV_PATH,
    README_MD_PATH,
    REPO_ROOT,
    REQUIREMENTS_TXT_PATH,
    RULES_CSV_PATH,
    STYLE_CSS_PATH,
    BlockForbiddenImports,
    EphemeralHTTPServer,
    PlaywrightDashboardTestCase,
    audit_visible_tap_targets,
    check_horizontal_overflow,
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
    read_csv_dicts,
    resolve_css_custom_color,
    run_notebook_fast,
    run_notebook_full,
)


class TestTier2NotebookBoundaries(unittest.TestCase):
    """Tier 2 boundary and negative cases for notebook & exports (F01-F08)."""

    # F01 boundaries
    def test_t2_f01_01_zero_forbidden_imports_or_pip_cells(self) -> None:
        nb = load_notebook()
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            low = cell.source.lower()
            self.assertNotIn("pip install", low, f"pip install cell found at {idx}")
            for pkg in FORBIDDEN_MINING_LIBS:
                self.assertNotRegex(
                    low,
                    rf"^\s*(import|from)\s+{re.escape(pkg)}\b",
                    f"Forbidden mining import {pkg} in cell {idx}",
                )

    def test_t2_f01_02_runtime_blocked_mlxtend_succeeds(self) -> None:
        res = run_notebook_fast()
        sample = [{"A", "B"}, {"A", "B", "C"}, {"B", "C"}, {"A", "C"}]
        with BlockForbiddenImports():
            freq = invoke_mining_algo(res.namespace, "fpgrowth", sample, 0.5)
            rules = invoke_make_rules(res.namespace, freq, 0.5, n_trx=len(sample))
        self.assertGreater(len(freq), 0)
        self.assertGreater(len(rules), 0)

    def test_t2_f01_03_no_dead_seed_and_single_tracemalloc_import(self) -> None:
        nb = load_notebook()
        code_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        self.assertNotIn("RANDOM_STATE", code_src)
        tm_imports = re.findall(r"^\s*import\s+tracemalloc\b", code_src, flags=re.MULTILINE)
        self.assertEqual(len(tm_imports), 1, f"Expected 1 tracemalloc import, found {len(tm_imports)}")

    def test_t2_f01_04_notebook_comments_avoid_slop_banners_and_emoji(self) -> None:
        nb = load_notebook()
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            for line in cell.source.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    self.assertNotRegex(stripped, r"^#\s*[=\-]{6,}", f"Decorative banner comment in cell {idx}")
                    for emoji in ("\U0001f680", "\u2705", "\U0001f512", "\u2728", "\U0001f525"):
                        self.assertNotIn(emoji, stripped, f"Decorative emoji in comment at cell {idx}")

    def test_t2_f01_05_nbformat_validate_passes(self) -> None:
        nb = load_notebook()
        nbformat.validate(nb)

    # F02 boundaries
    def test_t2_f02_01_ambiguous_items_case_variant_audit(self) -> None:
        nb = load_notebook()
        raw_df = pd.read_csv(DATA_CSV_PATH)
        raw_items_low = {str(x).strip().lower(): str(x) for x in raw_df["Item"].unique()}
        audit_text = "\n".join(c.source for c in nb.cells).lower()
        for item in AMBIGUOUS_ITEMS:
            self.assertIn(item.lower(), raw_items_low, f"Expected {item} in raw bread_basket.csv")
            self.assertIn(item.lower(), audit_text, f"Missing audit documentation for {item}")

    def test_t2_f02_02_transaction_with_only_non_product_dropped(self) -> None:
        res = run_notebook_fast()
        non_product = set(res.namespace.get("NON_PRODUCT", set()))
        self.assertTrue(non_product)
        raw_df = pd.read_csv(DATA_CSV_PATH)
        raw_trx = raw_df["Transaction"].nunique()
        cleaned_df = raw_df[~raw_df["Item"].isin(non_product)]
        cleaned_trx = cleaned_df["Transaction"].nunique()
        self.assertEqual(raw_trx, 9465)
        self.assertEqual(cleaned_trx, 9423)

    def test_t2_f02_03_duplicate_valid_item_in_same_transaction_deduplicated(self) -> None:
        raw_df = pd.read_csv(DATA_CSV_PATH)
        trx2 = raw_df[raw_df["Transaction"] == 2]["Item"].tolist()
        self.assertEqual(len(trx2), 2)
        self.assertEqual(len(set(trx2)), 1)
        df_oh = pd.read_csv(ONEHOT_CSV_PATH)
        if "Transaction" in df_oh.columns:
            self.assertNotIn(2, set(df_oh["Transaction"]))
        item_cols = [c for c in df_oh.columns if c.lower() not in {"transaction", "unnamed: 0"}]
        self.assertTrue((df_oh[item_cols].sum(axis=1) >= 2).all())

    def test_t2_f02_04_one_valid_plus_one_non_product_becomes_single_item(self) -> None:
        res = run_notebook_fast()
        non_product = set(res.namespace.get("NON_PRODUCT", set()))
        raw_df = pd.read_csv(DATA_CSV_PATH)
        mixed_single = []
        for trx_id, grp in raw_df.groupby("Transaction"):
            raw_set = set(grp["Item"])
            clean_set = raw_set - non_product
            if len(raw_set) >= 2 and len(clean_set) == 1:
                mixed_single.append(trx_id)
        if mixed_single:
            df_oh = pd.read_csv(ONEHOT_CSV_PATH)
            if "Transaction" in df_oh.columns:
                self.assertTrue(set(mixed_single).isdisjoint(set(df_oh["Transaction"])))
        self.assertEqual(len(pd.read_csv(ONEHOT_CSV_PATH)), 5495)

    def test_t2_f02_05_whitespace_consistency_keeps_81_columns(self) -> None:
        df_oh = pd.read_csv(ONEHOT_CSV_PATH)
        item_cols = [c for c in df_oh.columns if c.lower() not in {"transaction", "unnamed: 0"}]
        self.assertEqual(len(item_cols), 81)
        self.assertEqual(len(item_cols), len(set(item_cols)))

    # F03 boundaries
    def test_t2_f03_01_zero_single_item_rows_in_basket_onehot(self) -> None:
        df_oh = pd.read_csv(ONEHOT_CSV_PATH)
        item_cols = [c for c in df_oh.columns if c.lower() not in {"transaction", "unnamed: 0"}]
        row_sums = df_oh[item_cols].sum(axis=1)
        self.assertEqual(int((row_sums < 2).sum()), 0)
        self.assertEqual(int(row_sums.min()), 2)

    def test_t2_f03_02_conditional_support_dilution_ratio_documented(self) -> None:
        res = run_notebook_full()
        nb = load_notebook()
        combined = "\n".join(c.source for c in nb.cells) + "\n" + res.stdout
        self.assertTrue(
            "9423" in combined.replace(".", "").replace(",", "")
            and "5495" in combined.replace(".", "").replace(",", "")
            and "support" in combined.lower(),
            "Comparison must contrast support on 9,423 vs 5,495",
        )

    def test_t2_f03_03_comparison_outputs_dataset_computed_values(self) -> None:
        res = run_notebook_full()
        out_clean = res.stdout.replace(",", "").replace(".", "")
        self.assertIn("9423", out_clean)
        self.assertIn("5495", out_clean)

    def test_t2_f03_04_exact_population_figures_no_fabricated_numbers(self) -> None:
        nb = load_notebook()
        sel8_area = "\n".join(c.source for c in nb.cells[6:13])
        norm = sel8_area.replace(".", "").replace(",", "")
        self.assertIn("5495", norm)
        self.assertTrue("9423" in norm or "9423" in run_notebook_full().stdout.replace(".", "").replace(",", ""))

    def test_t2_f03_05_zero_em_dash_in_comparison_and_sel8(self) -> None:
        nb = load_notebook()
        for idx, cell in enumerate(nb.cells[6:13], start=6):
            self.assertNotIn("\u2014", cell.source, f"Em-dash in cell {idx}")

    # F04 boundaries
    def test_t2_f04_01_exact_support_equality_boundary(self) -> None:
        res = run_notebook_fast()
        # 1 out of 10 = exact 0.1 in float64? Use power-of-two denominator: 1 / 8 = 0.125 exact binary float
        baskets = [{"Target", "Partner"}] + [{"OtherA", "OtherB"} for _ in range(7)]
        for algo in ("apriori", "fpgrowth", "eclat"):
            items = invoke_mining_algo(res.namespace, algo, baskets, 0.125)
            self.assertIn(frozenset({"Target"}), items, f"{algo} missed exact 1/8 == 0.125 boundary")
            self.assertIn(frozenset({"Target", "Partner"}), items, f"{algo} missed pair at 0.125")

    def test_t2_f04_02_sub_threshold_27_of_5495_excluded_by_all_three(self) -> None:
        res = run_notebook_fast()
        # 27 / 5495 = 0.0049135577... < 0.005, whereas int(0.005 * 5495) = 27
        baskets = [{"EdgeItem", "EdgePair"} for _ in range(27)] + [
            {f"Fill{i % 20}", f"Fill{(i + 1) % 20}"} for i in range(5495 - 27)
        ]
        for algo in ("apriori", "fpgrowth", "eclat"):
            items = invoke_mining_algo(res.namespace, algo, baskets, 0.005)
            self.assertNotIn(frozenset({"EdgeItem"}), items, f"{algo} wrongly included 27/5495 < 0.005")

    def test_t2_f04_03_empty_or_impossible_support_no_crash(self) -> None:
        res = run_notebook_fast()
        disjoint = [{"A", "B"}, {"C", "D"}, {"E", "F"}]
        for algo in ("apriori", "fpgrowth", "eclat"):
            res_disjoint = invoke_mining_algo(res.namespace, algo, disjoint, 1.0)
            self.assertEqual(res_disjoint, {}, f"{algo} should return empty at impossible min_support=1.0")
            try:
                res_empty = invoke_mining_algo(res.namespace, algo, [], 0.5)
                self.assertEqual(res_empty, {})
            except ZeroDivisionError as exc:
                self.fail(f"{algo} raised ZeroDivisionError on empty baskets: {exc}")

    def test_t2_f04_04_identical_baskets_support_1_0_all_three(self) -> None:
        res = run_notebook_fast()
        identical = [{"A", "B"}, {"A", "B"}]
        expected_keys = {frozenset({"A"}), frozenset({"B"}), frozenset({"A", "B"})}
        for algo in ("apriori", "fpgrowth", "eclat"):
            items = invoke_mining_algo(res.namespace, algo, identical, 1.0)
            self.assertEqual(set(items.keys()), expected_keys)
            for k in expected_keys:
                self.assertAlmostEqual(items[k], 1.0, places=12)

    def test_t2_f04_05_small_support_001_parity_stress(self) -> None:
        res = run_notebook_fast()
        baskets = get_notebook_baskets(res.namespace)
        ap = invoke_mining_algo(res.namespace, "apriori", baskets, 0.001)
        fp = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.001)
        ec = invoke_mining_algo(res.namespace, "eclat", baskets, 0.001)
        self.assertEqual(len(ap), len(fp))
        self.assertEqual(len(ap), len(ec))

    # F05 boundaries
    def test_t2_f05_01_measure_memory_stops_tracing(self) -> None:
        res = run_notebook_fast()
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        sample = [{"A", "B"}, {"A", "C"}] * 5
        invoke_measure_memory(res.namespace, res.namespace["fpgrowth"], sample, 0.5)
        self.assertFalse(tracemalloc.is_tracing())

    def test_t2_f05_02_timed_cells_exclude_tracemalloc(self) -> None:
        nb = load_notebook()
        timed_cells = find_cells(nb, cell_type="code", pattern=r"def\s+timed\s*\(")
        self.assertTrue(timed_cells, "Expected timed() helper in notebook")
        for _, cell in timed_cells:
            tree = ast.parse(cell.source)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "timed":
                    seg = ast.get_source_segment(cell.source, node) or ""
                    self.assertNotIn("tracemalloc", seg)
                    self.assertNotIn("measure_memory", seg)

    def test_t2_f05_03_memory_non_negative_and_monotonic_at_extremes(self) -> None:
        _, rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        by_sup = {float(r["min_support"]): r for r in rows}
        for col in ("apriori_mem_kb", "fpgrowth_mem_kb", "eclat_mem_kb"):
            self.assertGreaterEqual(float(by_sup[0.001][col]), float(by_sup[0.05][col]))

    def test_t2_f05_04_no_nan_or_inf_in_benchmark_outputs(self) -> None:
        raw_csv = BENCHMARK_CSV_PATH.read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw_csv)
        self.assertNotIn("inf", raw_csv.lower())
        data = load_embedded_data_js(strict=True)
        self.assertEqual(len(data["EMBEDDED_BENCHMARK"]), 7)

    def test_t2_f05_05_memory_unit_kb_scale_consistency(self) -> None:
        data = load_embedded_data_js()
        self.assertEqual(data["EMBEDDED_BENCHMARK_META"]["memory_unit"], "KB")
        _, rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        row_001 = [r for r in rows if float(r["min_support"]) == 0.001][0]
        for col in ("apriori_mem_kb", "fpgrowth_mem_kb", "eclat_mem_kb"):
            self.assertGreater(float(row_001[col]), 1.0, f"Expected > 1 KB at 0.001 support for {col}")

    # F06 boundaries
    def test_t2_f06_01_confidence_1_0_conviction_no_zero_division_or_nan(self) -> None:
        res = run_notebook_fast()
        baskets = [{"A", "B"}, {"A", "B"}, {"C", "D"}]
        freq = invoke_mining_algo(res.namespace, "apriori", baskets, 0.3)
        rules = invoke_make_rules(res.namespace, freq, 0.5, n_trx=len(baskets))
        a_to_b = [r for r in rules if "A" in str(r["antecedents"]) and "B" in str(r["consequents"])]
        self.assertTrue(a_to_b)
        conv = float(a_to_b[0]["conviction"])
        self.assertFalse(math.isnan(conv), "conviction must never be NaN when confidence == 1.0")

    def test_t2_f06_02_lift_1_0_independence_boundary(self) -> None:
        res = run_notebook_fast()
        baskets = [{"A", "B"}, {"A", "X"}, {"B", "Y"}, {"C", "D"}]
        freq = invoke_mining_algo(res.namespace, "apriori", baskets, 0.25)
        rules = invoke_make_rules(res.namespace, freq, 0.1, n_trx=len(baskets))
        a_to_b = [r for r in rules if str(r["antecedents"]).strip() == "A" and str(r["consequents"]).strip() == "B"]
        self.assertTrue(a_to_b)
        self.assertAlmostEqual(float(a_to_b[0]["lift"]), 1.0, places=6)
        self.assertAlmostEqual(float(a_to_b[0]["leverage"]), 0.0, places=6)
        self.assertAlmostEqual(float(a_to_b[0]["conviction"]), 1.0, places=6)

    def test_t2_f06_03_lift_below_1_0_negative_association_boundary(self) -> None:
        res = run_notebook_fast()
        baskets = [{"A", "B"}, {"A", "X"}, {"A", "Y"}, {"B", "Z"}, {"B", "W"}]
        freq = invoke_mining_algo(res.namespace, "apriori", baskets, 0.2)
        rules = invoke_make_rules(res.namespace, freq, 0.1, n_trx=len(baskets))
        a_to_b = [r for r in rules if str(r["antecedents"]).strip() == "A" and str(r["consequents"]).strip() == "B"]
        self.assertTrue(a_to_b)
        self.assertLess(float(a_to_b[0]["lift"]), 1.0)
        self.assertLess(float(a_to_b[0]["leverage"]), 0.0)
        self.assertGreater(float(a_to_b[0]["conviction"]), 0.0)
        self.assertLess(float(a_to_b[0]["conviction"]), 1.0)

    def test_t2_f06_04_empty_or_single_itemsets_make_rules_graceful(self) -> None:
        res = run_notebook_fast()
        self.assertEqual(invoke_make_rules(res.namespace, {}, 0.1, n_trx=10), [])
        only_1 = {frozenset({"A"}): 0.5, frozenset({"B"}): 0.4}
        self.assertEqual(invoke_make_rules(res.namespace, only_1, 0.1, n_trx=10), [])

    def test_t2_f06_05_multi_item_antecedent_or_consequent_metrics(self) -> None:
        res = run_notebook_fast()
        baskets = [
            {"A", "B", "C"},
            {"A", "B", "C"},
            {"A", "B", "D"},
            {"C", "E"},
        ]
        freq = invoke_mining_algo(res.namespace, "apriori", baskets, 0.25)
        rules = invoke_make_rules(res.namespace, freq, 0.5, n_trx=len(baskets))
        multi = [r for r in rules if "," in str(r["antecedents"]) or "," in str(r["consequents"])]
        self.assertTrue(multi, "Expected multi-item antecedent/consequent rules")
        for r in multi:
            self.assertTrue(math.isfinite(float(r["leverage"])))
            self.assertFalse(math.isnan(float(r["conviction"])))

    # F07 boundaries
    def test_t2_f07_01_evening_and_night_rows_handled_cleanly(self) -> None:
        raw_df = pd.read_csv(DATA_CSV_PATH)
        self.assertEqual(int((raw_df["period_day"] == "evening").sum()), 520)
        self.assertEqual(int((raw_df["period_day"] == "night").sum()), 14)
        res = run_notebook_full()
        self.assertIn("morning", res.stdout.lower())
        self.assertIn("afternoon", res.stdout.lower())

    def test_t2_f07_02_non_product_excluded_inside_segments(self) -> None:
        res = run_notebook_full()
        non_product = set(res.namespace.get("NON_PRODUCT", set()))
        nb = load_notebook()
        seg_cells = find_cells(nb, pattern=r"morning.*afternoon|weekday.*weekend")
        self.assertTrue(seg_cells)
        for item in non_product:
            # Verify no segment printout lists a NON_PRODUCT item as an antecedent/consequent rule
            self.assertNotRegex(res.stdout, rf"\b{re.escape(item)}\s*->", f"NON_PRODUCT {item} leaked into rule output")

    def test_t2_f07_03_single_item_transactions_excluded_from_segment_denominator(self) -> None:
        res = run_notebook_full()
        raw_df = pd.read_csv(DATA_CSV_PATH)
        non_product_low = {str(x).strip().lower() for x in res.namespace.get("NON_PRODUCT", set())}
        cleaned = raw_df[~raw_df["Item"].astype(str).str.strip().str.lower().isin(non_product_low)].copy()
        cleaned["Item_norm"] = cleaned["Item"].astype(str).str.strip().str.lower()
        morn = cleaned[cleaned["period_day"] == "morning"]
        morn_all_trx = int(morn["Transaction"].nunique())
        morn_multi_trx = int((morn.groupby("Transaction")["Item_norm"].nunique() >= 2).sum())
        self.assertGreater(morn_all_trx, morn_multi_trx)
        out_clean = res.stdout.replace(",", "").replace(".", "")
        self.assertIn(str(morn_multi_trx), out_clean)

    def test_t2_f07_04_zero_rules_in_high_threshold_segment_no_crash(self) -> None:
        res = run_notebook_fast()
        baskets = [{"A", "B"}, {"C", "D"}, {"E", "F"}]
        freq = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.9)
        rules = invoke_make_rules(res.namespace, freq, 0.9, n_trx=len(baskets))
        self.assertEqual(rules, [])

    def test_t2_f07_05_no_cross_segment_denominator_leakage(self) -> None:
        res = run_notebook_full()
        raw_df = pd.read_csv(DATA_CSV_PATH)
        non_product_low = {str(x).strip().lower() for x in res.namespace.get("NON_PRODUCT", set())}
        cleaned = raw_df[~raw_df["Item"].astype(str).str.strip().str.lower().isin(non_product_low)].copy()
        cleaned["Item_norm"] = cleaned["Item"].astype(str).str.strip().str.capitalize()
        wk_end = cleaned[cleaned["weekday_weekend"] == "weekend"]
        baskets_we = [set(items) for items in wk_end.groupby("Transaction")["Item_norm"].unique() if len(items) >= 2]
        freq_we = invoke_mining_algo(res.namespace, "fpgrowth", baskets_we, 0.005)
        coffee_sup_we = freq_we.get(frozenset({"Coffee"}))
        self.assertIsNotNone(coffee_sup_we)
        # Coffee support on weekend must divide by len(baskets_we), not 5495
        expected_we = sum(1 for b in baskets_we if "Coffee" in b) / len(baskets_we)
        self.assertAlmostEqual(coffee_sup_we, expected_we, places=10)

    # F08 boundaries
    def test_t2_f08_01_data_js_strict_json_no_nan_inf_undefined(self) -> None:
        raw_js = DATA_JS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw_js)
        self.assertNotIn("Infinity", raw_js)
        self.assertNotIn("undefined", raw_js)
        data = load_embedded_data_js(strict=True)
        self.assertEqual(len(data["EMBEDDED_RULES"]), 200)

    def test_t2_f08_02_png_outputs_have_valid_magic_bytes(self) -> None:
        pngs = get_png_outputs()
        self.assertGreaterEqual(len(pngs), 9)
        for cell_idx, b64, _ in pngs:
            raw = base64.b64decode(b64)
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG signature in cell {cell_idx}")

    def test_t2_f08_03_association_rules_csv_respects_support_and_conf_floors(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        for r in rows:
            self.assertGreaterEqual(float(r["support"]), 0.005)
            self.assertGreaterEqual(float(r["confidence"]), 0.1)

    def test_t2_f08_04_data_js_zero_em_dash(self) -> None:
        self.assertNotIn("\u2014", DATA_JS_PATH.read_text(encoding="utf-8"))

    def test_t2_f08_05_csv_exports_have_no_trailing_nan_rows(self) -> None:
        df_rules = pd.read_csv(RULES_CSV_PATH)
        df_bench = pd.read_csv(BENCHMARK_CSV_PATH)
        self.assertEqual(len(df_rules), 200)
        self.assertEqual(len(df_bench), 7)
        self.assertFalse(df_rules.isna().any().any())
        self.assertFalse(df_bench.isna().any().any())


class TestTier2DashboardAndDocsBoundaries(PlaywrightDashboardTestCase):
    """Tier 2 boundary, corner, and negative cases for dashboard & docs (F09-F15)."""

    # F09 boundaries
    def test_t2_f09_01_bundle_click_resets_high_rec_min_lift(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator("#recMinLift").fill("5.0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 10, "Expected 10 bundle cards")
        cards.nth(9).click()
        sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
        new_min_lift = float(sess.page.locator("#recMinLift").input_value())
        self.assertLess(new_min_lift, 5.0)
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)

    def test_t2_f09_02_bundle_click_with_preexisting_cart_item(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator("#itemPicker button", has_text="Coffee").first.click()
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertGreater(cards.count(), 0, "Expected bundle cards")
        cards.first.click()
        sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)

    def test_t2_f09_03_undirected_deduplication_no_duplicate_pairs(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Alpha", "Beta", 0.1, 0.5, 3.2, 0.04, 1.8),
                ("Beta", "Alpha", 0.1, 0.4, 3.2, 0.04, 1.5),
                ("Gamma", "Delta", 0.1, 0.6, 2.5, 0.03, 1.7),
            ]
        )
        sess.upload_csv_bytes("sym_pair.csv", csv_bytes)
        sess.switch_tab("bundling")
        self.assertEqual(sess.page.locator(BUNDLE_ITEM_SELECTOR).count(), 2)

    def test_t2_f09_04_fewer_than_10_or_zero_qualifying_bundles(self) -> None:
        sess = self.open_dashboard(mode="http")
        two_pairs = make_custom_rules_csv(
            [
                ("A", "B", 0.1, 0.5, 2.0, 0.03, 1.5),
                ("C", "D", 0.1, 0.4, 1.8, 0.02, 1.4),
            ]
        )
        sess.upload_csv_bytes("two_bundles.csv", two_pairs)
        sess.switch_tab("bundling")
        self.assertEqual(sess.page.locator(BUNDLE_ITEM_SELECTOR).count(), 2)

        zero_pairs = make_custom_rules_csv([("A", "B", 0.1, 0.15, 2.0, 0.03, 1.5)])
        sess.upload_csv_bytes("zero_bundles.csv", zero_pairs)
        self.assertEqual(sess.page.locator(BUNDLE_ITEM_SELECTOR).count(), 0)
        self.assertGreater(len(sess.page.locator("#bundlingList").inner_text().strip()), 0)

    def test_t2_f09_05_confidence_0_20_vs_0_1999_boundary(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("BelowItem", "BelowPair", 0.05, 0.1999, 4.5, 0.03, 1.2),
                ("ExactItem", "ExactPair", 0.05, 0.20, 1.5, 0.02, 1.1),
            ]
        )
        sess.upload_csv_bytes("conf_boundary.csv", csv_bytes)
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 1)
        self.assertIn("ExactItem", cards.first.inner_text())

    # F10 boundaries
    def test_t2_f10_01_exact_lift_1_0_does_not_get_tag_lift_neg(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Bread", "Butter", 0.05, 0.4, 1.0, 0.0, 1.0)])
        sess.upload_csv_bytes("exact_one.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("1.0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        self.assertEqual(sess.page.locator("#recResults .rec-row").count(), 1)
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 0)

    def test_t2_f10_02_lift_0_999_and_0_01_get_tag_lift_neg(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Bread", "Item999", 0.05, 0.4, 0.999, -0.001, 0.99),
                ("Bread", "Item001", 0.05, 0.2, 0.01, -0.05, 0.50),
            ]
        )
        sess.upload_csv_bytes("sub_one.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 2)

    def test_t2_f10_03_default_min_lift_1_0_hides_negative_until_lowered(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Bread", "Butter", 0.05, 0.4, 0.85, -0.01, 0.9),
                ("Tea", "Scone", 0.05, 0.5, 2.00, 0.02, 1.5),
            ]
        )
        sess.upload_csv_bytes("hide_neg.csv", csv_bytes)
        sess.page.locator("#recMinLift").fill("1.0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        self.assertEqual(sess.page.locator("#recResults .rec-row").count(), 0)
        sess.page.locator("#recMinLift").fill("0.5")
        sess.page.locator("#recMinLift").dispatch_event("input")
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 1)

    def test_t2_f10_04_empty_cart_state_shows_guidance(self) -> None:
        sess = self.open_dashboard(mode="http")
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "0 item")
        self.assertGreater(len(sess.page.locator("#cartBox").inner_text().strip()), 0)
        self.assertGreater(len(sess.page.locator("#recResults").inner_text().strip()), 0)
        self.assertGreater(len(sess.page.locator("#recSubline").inner_text().strip()), 0)

    def test_t2_f10_05_confidence_1_0_csv_renders_without_nan_or_infinity(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("A", "B", 0.1, 1.0, 3.0, 0.05, 999.0)])
        sess.upload_csv_bytes("conf_one.csv", csv_bytes)
        sess.page.locator("#itemPicker button", has_text="A").first.click()
        rec_txt = sess.page.locator("#recResults").inner_text()
        self.assertNotIn("NaN", rec_txt)
        self.assertNotIn("Infinity", rec_txt)
        sess.switch_tab("rules")
        tbl_txt = sess.page.locator("#rulesTableBody").inner_text()
        self.assertNotIn("NaN", tbl_txt)
        self.assertNotIn("Infinity", tbl_txt)

    # F11 boundaries
    def test_t2_f11_01_immediate_same_filename_reupload(self) -> None:
        sess = self.open_dashboard(mode="http")
        v1 = make_custom_rules_csv([("One", "Two", 0.1, 0.5, 2.0, 0.04, 1.5)])
        v2 = make_custom_rules_csv([("Three", "Four", 0.1, 0.7, 3.0, 0.05, 2.0), ("Five", "Six", 0.1, 0.6, 2.5, 0.04, 1.7)])
        sess.upload_csv_bytes("same.csv", v1)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "1")
        sess.upload_csv_bytes("same.csv", v2)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "2")

    def test_t2_f11_02_malformed_csv_missing_columns_shows_error(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_text("bad.csv", "foo,bar\n1,2\n")
        banner = sess.page.locator("#statusBanner")
        self.assertFalse(banner.is_hidden(), "Malformed CSV must reveal #statusBanner")
        self.assertGreater(len(banner.inner_text().strip()), 0)
        self.assertEqual(sess.page_errors, [])

    def test_t2_f11_03_empty_or_header_only_csv_shows_error(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_bytes("empty.csv", b"")
        self.assertFalse(sess.page.locator("#statusBanner").is_hidden())
        sess.upload_csv_text("header_only.csv", "antecedents,consequents,support,confidence,lift\n")
        self.assertFalse(sess.page.locator("#statusBanner").is_hidden())
        self.assertEqual(sess.page_errors, [])

    def test_t2_f11_04_non_numeric_or_nan_csv_rows_handled_safely(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_text(
            "bad_nums.csv",
            "antecedents,consequents,support,confidence,lift\nA,B,abc,NaN,xyz\n",
        )
        self.assertFalse(sess.page.locator("#statusBanner").is_hidden())
        self.assertEqual(sess.page_errors, [])

    def test_t2_f11_05_crlf_bom_and_quoted_commas_parsed_cleanly(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [("Item A, X", "Item B", 0.1, 0.6, 2.4, 0.04, 1.8)],
            newline="\r\n",
            bom=True,
        )
        sess.upload_csv_bytes("bom_crlf.csv", csv_bytes)
        raw_texts = sess.page.locator("#itemPicker button").all_inner_texts()
        item_names = [t.splitlines()[0].strip() for t in raw_texts]
        self.assertIn("Item A", item_names)
        self.assertIn("X", item_names)
        self.assertIn("Item B", item_names)
        for t in raw_texts:
            self.assertNotIn("\r", t)

    # F12 boundaries
    def test_t2_f12_01_extreme_high_lift_25_and_conf_1_0_sliders(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("A", "B", 0.05, 1.0, 25.0, 0.04, 10.0)])
        sess.upload_csv_bytes("extreme.csv", csv_bytes)
        self.assertGreaterEqual(float(sess.page.locator("#filterLift").get_attribute("max") or "0"), 25.0)
        self.assertGreaterEqual(float(sess.page.locator("#recMinLift").get_attribute("max") or "0"), 25.0)
        self.assertGreaterEqual(float(sess.page.locator("#filterConf").get_attribute("max") or "0"), 1.0)

    def test_t2_f12_02_shrink_range_transition_clamps_value(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_bytes("hi.csv", make_custom_rules_csv([("A", "B", 0.1, 0.8, 15.0, 0.05, 3.0)]))
        sess.switch_tab("rules")
        sess.set_range_value("#filterLift", "10")
        sess.upload_csv_bytes("lo.csv", make_custom_rules_csv([("X", "Y", 0.1, 0.4, 1.8, 0.02, 1.3)]))
        val = float(sess.page.locator("#filterLift").input_value())
        self.assertLessEqual(val, 1.8 + 1e-6)
        self.assertAlmostEqual(val, float(sess.page.locator("#valLift").inner_text()), places=2)

    def test_t2_f12_03_single_rule_identical_metrics_sliders_functional(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_bytes("single.csv", make_custom_rules_csv([("A", "B", 0.1, 0.5, 1.2, 0.02, 1.1)]))
        conf_min = float(sess.page.locator("#filterConf").get_attribute("min") or "0")
        conf_max = float(sess.page.locator("#filterConf").get_attribute("max") or "0")
        lift_min = float(sess.page.locator("#filterLift").get_attribute("min") or "0")
        lift_max = float(sess.page.locator("#filterLift").get_attribute("max") or "0")
        self.assertGreaterEqual(conf_max, conf_min)
        self.assertGreaterEqual(lift_max, lift_min)
        self.assertEqual(sess.page_errors, [])

    def test_t2_f12_04_rec_top_k_extreme_values_0_1_999(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator("#itemPicker button", has_text="Coffee").first.click()
        topk = sess.page.locator("#recTopK")
        topk.fill("1")
        topk.dispatch_event("input")
        self.assertLessEqual(sess.page.locator("#recResults .rec-row").count(), 1)
        topk.fill("0")
        topk.dispatch_event("input")
        self.assertEqual(sess.page_errors, [])
        topk.fill("999")
        topk.dispatch_event("input")
        self.assertEqual(sess.page_errors, [])

    def test_t2_f12_05_over_filtered_rules_table_shows_0_aturan(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("rules")
        sess.page.locator("#ruleSearch").fill("NoSuchMenuXYZ")
        sess.page.locator("#ruleSearch").dispatch_event("input")
        self.assertIn("0", sess.page.locator("#rulesCountLabel").inner_text())
        self.assertGreater(len(sess.page.locator("#rulesTableBody").inner_text().strip()), 0)

    # F13 boundaries
    def test_t2_f13_01_extreme_ratio_benchmark_bars_at_least_3px(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("benchmark")
        bars = sess.page.locator("#benchmarkVisual .bench-fill")
        for i in range(bars.count()):
            self.assertGreaterEqual(bars.nth(i).evaluate("el => el.getBoundingClientRect().width"), 3.0)

    def test_t2_f13_02_near_zero_benchmark_value_no_nan(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("benchmark")
        txt = sess.page.locator("#benchmarkBody").inner_text()
        self.assertNotIn("NaN", txt)
        self.assertNotIn("undefined", txt)

    def test_t2_f13_03_partial_preset_match_hides_only_missing_presets(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Coffee", "Juice", 0.1, 0.5, 2.0, 0.03, 1.5),
                ("Juice", "Coffee", 0.1, 0.5, 2.0, 0.03, 1.5),
            ]
        )
        sess.upload_csv_bytes("partial_presets.csv", csv_bytes)
        vis_presets = sess.page.locator(".preset-btn:visible").all_inner_texts()
        self.assertIn("Coffee", vis_presets)
        self.assertIn("Juice", vis_presets)
        self.assertNotIn("Soup", vis_presets)
        self.assertNotIn("Coke", vis_presets)

    def test_t2_f13_04_zero_preset_match_hides_preset_bar(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv([("Alpha", "Beta", 0.1, 0.5, 2.0, 0.03, 1.5)])
        sess.upload_csv_bytes("zero_presets.csv", csv_bytes)
        self.assertEqual(sess.page.locator(".preset-btn:visible").count(), 0)
        self.assertEqual(sess.page.locator(".preset-bar:visible").count(), 0)

    def test_t2_f13_05_item_search_no_match_shows_empty_state(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator("#itemSearch").fill("zzzzzz")
        sess.page.locator("#itemSearch").dispatch_event("input")
        self.assertEqual(sess.page.locator("#itemPicker button").count(), 0)
        self.assertGreater(len(sess.page.locator("#itemPicker").inner_text().strip()), 0)
        self.assertEqual(sess.page_errors, [])

    # F14 boundaries (8 cases)
    def test_t2_f14_01_mobile_320_and_375_zero_horizontal_overflow_all_tabs(self) -> None:
        sess = self.open_dashboard(mode="http")
        for w, h in ((320, 568), (375, 812)):
            for tab in ("recommender", "bundling", "rules", "benchmark"):
                sess.switch_tab(tab)
                sw, iw = check_horizontal_overflow(sess.page, w, h)
                self.assertLessEqual(sw, iw, f"Horizontal overflow on tab={tab} at {w}x{h}: scrollWidth={sw} > innerWidth={iw}")

    def test_t2_f14_02_mobile_375_tap_targets_at_least_44px(self) -> None:
        sess = self.open_dashboard(mode="http", viewport=(375, 812))
        sess.page.locator("#itemPicker button", has_text="Coffee").first.click()
        targets_tab1 = audit_visible_tap_targets(sess.page)
        for t in targets_tab1:
            self.assertGreaterEqual(t["height"], 43.5, f"Undersized tap target height on Tab 1: {t}")
            if "cart-tag" in t["cls"]:
                self.assertGreaterEqual(t["width"], 43.5, f"Undersized .cart-tag close button width: {t}")
        sess.switch_tab("rules")
        targets_tab3 = audit_visible_tap_targets(sess.page)
        for t in targets_tab3:
            if t["id"] in {"filterConf", "filterLift"} or t["tag"] == "button":
                self.assertGreaterEqual(t["height"], 43.5, f"Undersized tap target height on Tab 3: {t}")

    def test_t2_f14_03_rec_row_top_narrow_320px_wrap_no_overlap(self) -> None:
        sess = self.open_dashboard(mode="http", viewport=(320, 568))
        sess.page.locator("#itemPicker button", has_text="Juice").first.click()
        rows = sess.page.locator("#recResults .rec-row-top")
        self.assertGreater(rows.count(), 0)
        for i in range(rows.count()):
            box_ok = rows.nth(i).evaluate(
                """el => {
                    const kids = Array.from(el.children).map(c => c.getBoundingClientRect());
                    if (kids.length < 2) return true;
                    const a = kids[0], b = kids[1];
                    const horizOverlap = !(a.right <= b.left + 1 || b.right <= a.left + 1);
                    const vertOverlap = !(a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                    return !(horizOverlap && vertOverlap) && el.scrollWidth <= el.clientWidth + 2;
                }"""
            )
            self.assertTrue(box_ok, f".rec-row-top child overlap or overflow at 320px on row {i}")

    def test_t2_f14_04_wcag_1_4_3_and_1_4_11_contrast_audit(self) -> None:
        sess = self.open_dashboard(mode="http")
        for sel in ("body", ".muted", ".masthead h1", ".masthead .subtitle", "#kpiSource", ".tab.active"):
            items = measure_element_contrast(sess.page, sel)
            self.assertGreater(len(items), 0, f"No visible element for {sel}")
            for it in items:
                min_ratio = 3.0 if it["fontSize"] >= 18.0 else 4.5
                self.assertGreaterEqual(it["ratio"], min_ratio, f"Low contrast on {sel}: {it}")
        for token in ("--color-bar-fp", "--color-border-strong"):
            raw = sess.page.evaluate(
                f"() => getComputedStyle(document.documentElement).getPropertyValue({token!r}).trim()"
            )
            self.assertTrue(raw, f"Missing CSS token {token}")
            ratio = contrast_ratio(resolve_css_custom_color(sess.page, token), resolve_css_custom_color(sess.page, "--color-surface"))
            self.assertGreaterEqual(ratio, 3.0, f"{token} contrast {ratio:.2f} < 3.0")

    def test_t2_f14_05_file_mode_offline_fonts_zero_errors(self) -> None:
        sess = self.open_dashboard(mode="file", block_fonts=True)
        sess.assert_clean_telemetry()
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "200")

    def test_t2_f14_06_200_percent_text_scale_no_clipped_controls(self) -> None:
        sess = self.open_dashboard(mode="http", viewport=(1280, 800))
        sess.page.evaluate("() => { document.documentElement.style.fontSize = '32px'; }")
        sess.page.wait_for_timeout(80)
        sw, iw = sess.page.evaluate("() => [document.documentElement.scrollWidth, window.innerWidth]")
        self.assertLessEqual(sw, iw, f"Horizontal overflow at 200% root font scale: {sw} > {iw}")

    def test_t2_f14_07_loading_empty_error_states_present(self) -> None:
        html_src = INDEX_HTML_PATH.read_text(encoding="utf-8")
        self.assertIn("Memuat", html_src, "Initial loading state copy missing in dashboard/index.html")
        sess = self.open_dashboard(mode="http")
        self.assertGreater(len(sess.page.locator("#cartBox").inner_text().strip()), 0)
        sess.upload_csv_text("err.csv", "bad\n1\n")
        self.assertFalse(sess.page.locator("#statusBanner").is_hidden())

    def test_t2_f14_08_code_comment_hygiene_and_no_patch_scripts(self) -> None:
        for path in (APP_JS_PATH, STYLE_CSS_PATH):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                s = line.strip()
                if s.startswith("//") or s.startswith("/*"):
                    self.assertNotRegex(s, r"[=\-]{6,}", f"Decorative banner comment in {path.name}:{lineno}")
                    for emoji in ("\U0001f680", "\u2705", "\U0001f512", "\u2728", "\U0001f525"):
                        self.assertNotIn(emoji, s, f"Emoji in comment at {path.name}:{lineno}")
        patch_scripts = [
            p.name
            for p in REPO_ROOT.iterdir()
            if p.is_file() and p.suffix in {".py", ".js", ".sh"} and ("patch" in p.name.lower() or "fix_css" in p.name.lower())
        ]
        self.assertEqual(patch_scripts, [], f"Leftover patch scripts found: {patch_scripts}")

    # F15 boundaries
    def test_t2_f15_01_requirements_zero_forbidden_mining_packages(self) -> None:
        self.assertTrue(REQUIREMENTS_TXT_PATH.exists(), "requirements.txt missing")
        txt = REQUIREMENTS_TXT_PATH.read_text(encoding="utf-8").lower()
        for pkg in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(pkg, txt)

    def test_t2_f15_02_readme_zero_fabricated_stats_or_placeholders(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md missing")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        low = txt.lower()
        for bad in ("john doe", "jane doe", "lorem ipsum", "99.9% uptime", "10k+ users", "[tbd]", "[real data]"):
            self.assertNotIn(bad, low, f"Placeholder/fabricated text {bad!r} in README.md")

    def test_t2_f15_03_readme_references_only_existing_repo_paths(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md missing")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        # Check backticked relative file references ending in known extensions
        candidates = re.findall(r"`([A-Za-z0-9_./-]+\.(?:ipynb|csv|html|js|css|md|txt))`", txt)
        self.assertTrue(candidates, "README.md should reference project files")
        for rel in candidates:
            target = REPO_ROOT / rel
            self.assertTrue(target.exists(), f"README.md references missing path: {rel}")

    def test_t2_f15_04_readme_zero_em_dash_double_hyphen_or_chatbot_closers(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md missing")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", txt)
        self.assertNotIn(" -- ", txt)
        low = txt.lower()
        for closer in ("let me know if", "hope this helps", "feel free to ask"):
            self.assertNotIn(closer, low)

    def test_t2_f15_05_readme_documented_http_server_serves_200(self) -> None:
        self.assertTrue(README_MD_PATH.exists(), "README.md missing")
        txt = README_MD_PATH.read_text(encoding="utf-8")
        self.assertIn("http.server", txt)
        with EphemeralHTTPServer(REPO_ROOT) as srv:
            for rel in ("dashboard/index.html", "dashboard/style.css", "dashboard/app.js", "dashboard/data.js"):
                with urllib.request.urlopen(srv.url(rel), timeout=5) as resp:
                    self.assertEqual(resp.status, 200)


if __name__ == "__main__":
    unittest.main()
