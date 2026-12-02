"""Tier 3 Cross-Feature Pairwise Combinatorial E2E tests (18 cases)."""

from __future__ import annotations

import math
import re
import unittest

import pandas as pd

from tests.helpers import (
    APP_JS_PATH,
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
    PlaywrightDashboardTestCase,
    audit_visible_tap_targets,
    check_horizontal_overflow,
    compute_expected_top10_bundles,
    contrast_ratio,
    get_notebook_baskets,
    invoke_make_rules,
    invoke_mining_algo,
    load_embedded_data_js,
    make_custom_rules_csv,
    measure_element_contrast,
    parse_notebook_imports,
    read_csv_dicts,
    resolve_css_custom_color,
    run_notebook_fast,
    run_notebook_full,
)


class TestTier3Pairwise(PlaywrightDashboardTestCase):
    """Tier 3 pairwise cross-feature interaction tests (T3-01 .. T3-18)."""

    def test_t3_01_f8_x_f9_notebook_best_conf_02_syncs_with_tab2_on_dash_conf_01(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        sub_02 = [r for r in rows if 0.1 <= float(r["confidence"]) < 0.2]
        self.assertGreater(len(sub_02), 0)
        expected = compute_expected_top10_bundles(rows, min_conf=0.2)
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 10)
        for i, exp in enumerate(expected):
            txt = cards.nth(i).inner_text()
            self.assertIn(exp["triggerItem"], txt)
            self.assertIn(exp["pairedItem"], txt)
            self.assertGreaterEqual(exp["confidence"], 0.2)

    def test_t3_02_f9_x_f10_bundle_click_resets_lift_and_excludes_tag_lift_neg(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator("#recMinLift").fill("4.5")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 10, "Expected 10 bundle cards")
        cards.nth(9).click()
        sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
        self.assertLess(float(sess.page.locator("#recMinLift").input_value()), 4.5)
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 0)

    def test_t3_03_f11_x_f12_x_f13_custom_csv_presets_metadata_and_sliders(self) -> None:
        sess = self.open_dashboard(mode="http")
        footer_meta = sess.page.locator("#footerMeta")
        rules_sub = sess.page.locator("#rulesSubtitle")
        self.assertGreater(footer_meta.count(), 0, "Missing #footerMeta")
        self.assertGreater(rules_sub.count(), 0, "Missing #rulesSubtitle")
        csv_bytes = make_custom_rules_csv(
            [
                ("Laptop", "Mouse", 0.05, 0.40, 6.5, 0.04, 2.0),
                ("Laptop", "Bag", 0.08, 0.90, 3.0, 0.05, 4.5),
            ]
        )
        sess.upload_csv_bytes("electronics.csv", csv_bytes)
        self.assertEqual(sess.page.locator(".preset-bar:visible").count(), 0)
        self.assertNotIn("5.495", footer_meta.inner_text())
        self.assertGreaterEqual(float(sess.page.locator("#filterConf").get_attribute("max") or "0"), 0.90)
        self.assertGreaterEqual(float(sess.page.locator("#filterLift").get_attribute("max") or "0"), 6.5)
        self.assertGreaterEqual(float(sess.page.locator("#recMinLift").get_attribute("max") or "0"), 6.5)
        sess.switch_tab("rules")
        sub_txt = rules_sub.inner_text()
        self.assertTrue("0,05" in sub_txt or "0.05" in sub_txt)
        self.assertTrue("0,40" in sub_txt or "0.40" in sub_txt)

    def test_t3_04_f11_x_f10_x_f12_mixed_lift_csv_badges_kpis_and_sliders(self) -> None:
        sess = self.open_dashboard(mode="http")
        csv_bytes = make_custom_rules_csv(
            [
                ("Bread", "ItemLow", 0.05, 0.30, 0.60, -0.02, 0.8),
                ("Bread", "ItemOne", 0.05, 0.40, 1.00, 0.00, 1.0),
                ("Bread", "ItemHigh", 0.05, 0.60, 2.40, 0.03, 1.8),
            ]
        )
        sess.upload_csv_bytes("mixed_lift.csv", csv_bytes)
        self.assertEqual(sess.page.locator("#kpiPositive").inner_text().strip(), "1")
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Bread").first.click()
        self.assertEqual(sess.page.locator("#recResults .rec-row").count(), 3)
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 1)
        self.assertGreaterEqual(float(sess.page.locator("#filterLift").get_attribute("max") or "0"), 2.4)

    def test_t3_05_f8_x_f14_http_vs_file_mode_full_parity(self) -> None:
        http_sess = self.open_dashboard(mode="http")
        http_sess.assert_clean_telemetry()
        file_sess = self.open_dashboard(mode="file")
        file_sess.assert_clean_telemetry()

        for kpi_id in ("#kpiTotal", "#kpiPositive", "#kpiItems", "#kpiMaxLift", "#kpiTopRule"):
            self.assertEqual(
                http_sess.page.locator(kpi_id).inner_text().strip(),
                file_sess.page.locator(kpi_id).inner_text().strip(),
            )
        http_sess.switch_tab("bundling")
        file_sess.switch_tab("bundling")
        self.assertEqual(
            http_sess.page.locator("#bundlingList .bundle-card").all_inner_texts(),
            file_sess.page.locator("#bundlingList .bundle-card").all_inner_texts(),
        )
        http_sess.switch_tab("rules")
        file_sess.switch_tab("rules")
        self.assertEqual(
            http_sess.page.locator("#rulesTableBody tr").count(),
            file_sess.page.locator("#rulesTableBody tr").count(),
        )
        http_sess.switch_tab("benchmark")
        file_sess.switch_tab("benchmark")
        self.assertEqual(
            http_sess.page.locator("#benchmarkBody tr").count(),
            file_sess.page.locator("#benchmarkBody tr").count(),
        )

    def test_t3_06_f5_x_f8_x_f13_benchmark_csv_data_js_and_tab4_bars(self) -> None:
        _, bench_rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        data = load_embedded_data_js()
        self.assertEqual(len(data["EMBEDDED_BENCHMARK"]), 7)
        for mode in ("http", "file"):
            sess = self.open_dashboard(mode=mode)
            sess.assert_clean_telemetry()
            sess.switch_tab("benchmark")
            tr_count = sess.page.locator("#benchmarkBody tr").count()
            self.assertEqual(tr_count, len(bench_rows))
            bars = sess.page.locator("#benchmarkVisual .bench-fill")
            self.assertGreater(bars.count(), 0)
            for i in range(bars.count()):
                self.assertEqual(bars.nth(i).evaluate("el => getComputedStyle(el).minWidth"), "3px")
                self.assertGreaterEqual(bars.nth(i).evaluate("el => el.getBoundingClientRect().width"), 3.0)

    def test_t3_07_f4_x_f5_x_f8_fpgrowth_parity_csv_and_meta_identical_all(self) -> None:
        res = run_notebook_fast()
        baskets = get_notebook_baskets(res.namespace)
        _, bench_rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        data = load_embedded_data_js()
        self.assertIs(data["EMBEDDED_BENCHMARK_META"].get("identical_all"), True)
        for row in bench_rows:
            sup = float(row["min_support"])
            expected_n = int(row["itemsets"])
            ap = invoke_mining_algo(res.namespace, "apriori", baskets, sup)
            fp = invoke_mining_algo(res.namespace, "fpgrowth", baskets, sup)
            ec = invoke_mining_algo(res.namespace, "eclat", baskets, sup)
            self.assertEqual(len(ap), expected_n)
            self.assertEqual(set(ap.keys()), set(fp.keys()))
            self.assertEqual(set(ap.keys()), set(ec.keys()))

    def test_t3_08_f6_x_f8_x_f11_make_rules_conf_1_0_finite_export_and_upload(self) -> None:
        res = run_notebook_fast()
        baskets = [{"Alpha", "Beta"}, {"Alpha", "Beta"}, {"Gamma", "Delta"}]
        freq = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.3)
        rules = invoke_make_rules(res.namespace, freq, 0.5, n_trx=len(baskets))
        rows = []
        for r in rules:
            conv = float(r["conviction"])
            if not math.isfinite(conv):
                conv = 999999.0
            rows.append(
                (
                    str(r["antecedents"]),
                    str(r["consequents"]),
                    float(r["support"]),
                    float(r["confidence"]),
                    float(r["lift"]),
                    float(r["leverage"]),
                    conv,
                )
            )
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_bytes("synthetic_conf1.csv", make_custom_rules_csv(rows))
        sess.page.locator("#itemPicker button", has_text="Alpha").first.click()
        self.assertNotIn("NaN", sess.page.locator("#recResults").inner_text())
        sess.switch_tab("rules")
        self.assertNotIn("NaN", sess.page.locator("#rulesTableBody").inner_text())

    def test_t3_09_f2_x_f3_x_f8_x_f13_end_to_end_population_counts(self) -> None:
        df_oh = pd.read_csv(ONEHOT_CSV_PATH)
        item_cols = [c for c in df_oh.columns if c.lower() not in {"transaction", "unnamed: 0"}]
        self.assertEqual(len(df_oh), 5495)
        self.assertEqual(len(item_cols), 81)
        data = load_embedded_data_js()
        meta = data.get("EMBEDDED_RULES_META", {})
        self.assertEqual(meta.get("n_transactions_full"), 9423)
        self.assertEqual(meta.get("n_transactions_multi"), 5495)
        self.assertEqual(meta.get("n_items"), 81)
        _, rules = read_csv_dicts(RULES_CSV_PATH)
        distinct_rule_items = {x.strip() for r in rules for c in ("antecedents", "consequents") for x in r[c].split(",")}
        sess = self.open_dashboard(mode="http")
        self.assertEqual(sess.page.locator("#kpiItems").inner_text().strip(), str(len(distinct_rule_items)))
        footer_meta = sess.page.locator("#footerMeta")
        self.assertGreater(footer_meta.count(), 0)
        ft = footer_meta.inner_text()
        self.assertTrue("5.495" in ft or "5,495" in ft or "5495" in ft)

    def test_t3_10_f2_x_f7_non_product_excluded_in_time_segmentation(self) -> None:
        res = run_notebook_full()
        non_product = set(res.namespace.get("NON_PRODUCT", set()))
        self.assertTrue(non_product)
        non_product_low = {str(x).strip().lower() for x in non_product}
        raw_df = pd.read_csv(DATA_CSV_PATH)
        cleaned = raw_df[~raw_df["Item"].astype(str).str.strip().str.lower().isin(non_product_low)].copy()
        cleaned["Item_norm"] = cleaned["Item"].astype(str).str.strip().str.capitalize()
        for col, vals in (("period_day", ("morning", "afternoon")), ("weekday_weekend", ("weekday", "weekend"))):
            for val in vals:
                sub = cleaned[cleaned[col] == val]
                baskets = [set(items) for items in sub.groupby("Transaction")["Item_norm"].unique() if len(items) >= 2]
                freq = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.005)
                rules = invoke_make_rules(res.namespace, freq, 0.2, n_trx=len(baskets))
                for r in rules:
                    self.assertTrue(non_product_low.isdisjoint({x.strip().lower() for x in str(r["antecedents"]).split(",")}))
                    self.assertTrue(non_product_low.isdisjoint({x.strip().lower() for x in str(r["consequents"]).split(",")}))

    def test_t3_11_f11_x_f13_same_filename_reupload_cart_pruning_and_preset_restore(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator(".preset-btn", has_text="Coffee").first.click()
        self.assertIn("Coffee", sess.page.locator("#cartBox").inner_text())

        no_coffee = make_custom_rules_csv([("Laptop", "Mouse", 0.1, 0.5, 2.0, 0.03, 1.5)])
        sess.upload_csv_bytes("store.csv", no_coffee)
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "0 item")
        self.assertEqual(sess.page.locator(".preset-bar:visible").count(), 0)

        with_coffee = make_custom_rules_csv([("Coffee", "Cake", 0.1, 0.6, 2.5, 0.04, 1.8)])
        sess.upload_csv_bytes("store.csv", with_coffee)
        vis_presets = sess.page.locator(".preset-btn:visible").all_inner_texts()
        self.assertIn("Coffee", vis_presets)

    def test_t3_12_f9_x_f14_mobile_320_bundling_click_to_tab1_layout_and_tap_target(self) -> None:
        sess = self.open_dashboard(mode="http", viewport=(320, 568))
        sess.switch_tab("bundling")
        sw_b, iw_b = check_horizontal_overflow(sess.page, 320, 568)
        self.assertLessEqual(sw_b, iw_b)
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertGreater(cards.count(), 0, "Expected bundle cards")
        cards.first.click()
        sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
        sw_r, iw_r = check_horizontal_overflow(sess.page, 320, 568)
        self.assertLessEqual(sw_r, iw_r)
        targets = audit_visible_tap_targets(sess.page)
        cart_btns = [t for t in targets if "cart-tag" in t["cls"] or t["tag"] == "button" and "Hapus" in t["text"]]
        for cb in cart_btns:
            self.assertGreaterEqual(cb["width"], 43.5)
            self.assertGreaterEqual(cb["height"], 43.5)

    def test_t3_13_f12_x_f14_keyboard_slider_operation_and_focus_visible(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator("#tab-btn-rules").focus()
        sess.page.keyboard.press("Enter")
        sess.page.wait_for_selector("#tab-rules.active", timeout=3000)
        before_count = sess.page.locator("#rulesTableBody tr").count()
        sess.page.locator("#ruleSearch").focus()
        sess.page.keyboard.press("Tab")
        slider = sess.page.locator("#filterConf")
        self.assertEqual(sess.page.evaluate("() => document.activeElement && document.activeElement.id"), "filterConf")
        focus_ok = slider.evaluate(
            "el => { const s = getComputedStyle(el); return (s.outlineStyle !== 'none' && s.outlineWidth !== '0px') || s.boxShadow !== 'none'; }"
        )
        self.assertTrue(focus_ok, "Slider #filterConf missing :focus-visible indicator")
        for _ in range(4):
            sess.page.keyboard.press("ArrowRight")
        after_count = sess.page.locator("#rulesTableBody tr").count()
        self.assertLess(after_count, before_count)

    def test_t3_14_f14_x_f15_design_md_oklch_tokens_contrast_and_em_dash_audit(self) -> None:
        sess = self.open_dashboard(mode="http")
        for token in ("--color-fg", "--color-muted"):
            fg = resolve_css_custom_color(sess.page, token)
            bg = resolve_css_custom_color(sess.page, "--color-surface")
            self.assertGreaterEqual(contrast_ratio(fg, bg), 4.5, f"{token} failed AA text contrast")
        for token in ("--color-bar-fp", "--color-border-strong"):
            raw = sess.page.evaluate(
                f"() => getComputedStyle(document.documentElement).getPropertyValue({token!r}).trim()"
            )
            self.assertTrue(raw, f"Missing {token}")
            fg = resolve_css_custom_color(sess.page, token)
            bg = resolve_css_custom_color(sess.page, "--color-surface")
            self.assertGreaterEqual(contrast_ratio(fg, bg), 3.0, f"{token} failed 1.4.11 contrast")
        for p in (DESIGN_MD_PATH, INDEX_HTML_PATH, APP_JS_PATH, STYLE_CSS_PATH, DATA_JS_PATH, README_MD_PATH):
            if p.exists():
                self.assertNotIn("\u2014", p.read_text(encoding="utf-8"), f"Em-dash in {p.name}")

    def test_t3_15_f1_x_f15_notebook_imports_match_requirements_and_readme(self) -> None:
        self.assertTrue(REQUIREMENTS_TXT_PATH.exists())
        self.assertTrue(README_MD_PATH.exists())
        imports = parse_notebook_imports()
        req_low = REQUIREMENTS_TXT_PATH.read_text(encoding="utf-8").lower()
        for third_party in ("pandas", "numpy", "matplotlib", "seaborn"):
            if third_party in imports:
                self.assertIn(third_party, req_low)
        for bad in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(bad, {i.lower() for i in imports})
            self.assertNotIn(bad, req_low)
        readme_low = README_MD_PATH.read_text(encoding="utf-8").lower()
        self.assertIn("mlxtend", readme_low)

    def test_t3_16_f8_x_f9_x_f12_dash_conf_01_rules_in_tab1_tab3_excluded_from_tab2(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        low_conf_rules = [r for r in rows if 0.1 <= float(r["confidence"]) < 0.2 and float(r["lift"]) > 1.0]
        self.assertTrue(low_conf_rules)
        sample = low_conf_rules[0]
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("rules")
        sess.page.locator("#ruleSearch").fill(sample["antecedents"].split(",")[0].strip())
        sess.page.locator("#ruleSearch").dispatch_event("input")
        self.assertGreater(sess.page.locator("#rulesTableBody tr").count(), 0)
        sess.switch_tab("bundling")
        card_texts = sess.page.locator(BUNDLE_ITEM_SELECTOR).all_inner_texts()
        for txt in card_texts:
            self.assertFalse(
                sample["antecedents"] in txt and sample["consequents"] in txt,
                f"Low-conf rule {sample['antecedents']}->{sample['consequents']} leaked into bundling: {txt}",
            )

    def test_t3_17_f9_x_f13_preset_multi_item_coffee_juice_and_cart_removal(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.page.locator(".preset-btn[data-preset='Coffee,Juice']").click()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "2 item")
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)
        sess.page.locator("#cartBox .cart-tag button").first.click()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "1 item")
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)

    def test_t3_18_f11_x_f12_x_f14_malformed_csv_error_recovery_then_valid_upload(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.upload_csv_text("bad.csv", "wrong,headers\n1,2\n")
        self.assertFalse(sess.page.locator("#statusBanner").is_hidden())
        good = make_custom_rules_csv([("Tea", "Biscuit", 0.08, 0.65, 4.2, 0.04, 2.2)])
        sess.upload_csv_bytes("good.csv", good)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "1")
        self.assertGreaterEqual(float(sess.page.locator("#filterLift").get_attribute("max") or "0"), 4.2)
        self.assertEqual(sess.page_errors, [])


if __name__ == "__main__":
    unittest.main()
