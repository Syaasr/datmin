"""Tier 4 Real-World Application Scenario E2E tests (10 workflows)."""

from __future__ import annotations

import base64
import math
import re
import unittest
import urllib.request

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
    REPO_ROOT,
    REQUIREMENTS_TXT_PATH,
    RULES_CSV_PATH,
    STYLE_CSS_PATH,
    EphemeralHTTPServer,
    PlaywrightDashboardTestCase,
    audit_visible_tap_targets,
    check_horizontal_overflow,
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
    parse_notebook_imports,
    read_csv_dicts,
    resolve_css_custom_color,
    run_notebook_full,
)


class TestTier4Scenarios(PlaywrightDashboardTestCase):
    """Tier 4 end-to-end user workflow scenarios (T4-01 .. T4-10)."""

    def test_t4_01_cashier_multi_item_upsell_workflow(self) -> None:
        sess = self.open_dashboard(mode="http")
        sess.assert_clean_telemetry()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "0 item")

        sess.page.locator(".preset-btn[data-preset='Coffee,Juice']").click()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "2 item")
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)

        sess.page.locator("#categoryBar .cat-btn[data-cat='sweet']").click()
        sess.page.locator("#itemSearch").fill("Cake")
        sess.page.locator("#itemSearch").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Cake").first.click()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "3 item")

        sess.page.locator("#recTopK").fill("3")
        sess.page.locator("#recTopK").dispatch_event("input")
        sess.page.locator("#recMinLift").fill("1.5")
        sess.page.locator("#recMinLift").dispatch_event("input")
        self.assertLessEqual(sess.page.locator("#recResults .rec-row").count(), 3)

        sess.page.locator("#cartBox .cart-tag button").first.click()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "2 item")

        sess.page.locator("#clearCart").click()
        self.assertEqual(sess.page.locator("#cartCount").inner_text().strip(), "0 item")
        sess.assert_clean_telemetry()

    def test_t4_02_store_bundling_promotion_trial_workflow(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        expected = compute_expected_top10_bundles(rows, min_conf=0.2)

        sess = self.open_dashboard(mode="http")
        sess.page.locator("#recMinLift").fill("4.0")
        sess.page.locator("#recMinLift").dispatch_event("input")

        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertEqual(cards.count(), 10)
        for idx, exp in enumerate(expected):
            self.assertIn(exp["triggerItem"], cards.nth(idx).inner_text())

        cards.nth(4).click()
        sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)
        self.assertLessEqual(float(sess.page.locator("#recMinLift").input_value()), expected[4]["lift"] + 1e-6)
        self.assertIn(expected[4]["triggerItem"], sess.page.locator("#cartBox").inner_text())
        self.assertIn(expected[4]["pairedItem"], sess.page.locator("#recResults").inner_text())

    def test_t4_03_manager_custom_csv_upload_and_same_filename_update(self) -> None:
        sess = self.open_dashboard(mode="http")
        footer_meta = sess.page.locator("#footerMeta")
        rules_sub = sess.page.locator("#rulesSubtitle")
        self.assertGreater(footer_meta.count(), 0)
        self.assertGreater(rules_sub.count(), 0)

        v1 = make_custom_rules_csv(
            [
                ("Phone", "Case", 0.05, 0.95, 7.50, 0.04, 5.0),
                ("Phone", "Cable", 0.04, 0.30, 0.72, -0.02, 0.85),
            ]
        )
        sess.upload_csv_bytes("store_rules.csv", v1)
        self.assertEqual(sess.page.locator(".preset-bar:visible").count(), 0)
        self.assertNotIn("5.495", footer_meta.inner_text())
        self.assertGreaterEqual(float(sess.page.locator("#filterLift").get_attribute("max") or "0"), 7.5)
        self.assertGreaterEqual(float(sess.page.locator("#filterConf").get_attribute("max") or "0"), 0.95)

        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Phone").first.click()
        neg = measure_element_contrast(sess.page, "#recResults .tag-lift-neg")
        self.assertGreater(len(neg), 0)
        self.assertGreaterEqual(neg[0]["ratio"], 4.5)

        v2 = make_custom_rules_csv([("Tablet", "Stylus", 0.06, 0.80, 4.20, 0.05, 3.1)])
        sess.upload_csv_bytes("store_rules.csv", v2)
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "1")
        self.assertIn("Tablet", sess.page.locator("#itemPicker").inner_text())

        sess.upload_csv_text("bad.csv", "col1,col2\nx,y\n")
        self.assertFalse(sess.page.locator("#statusBanner").is_hidden())
        self.assertEqual(sess.page_errors, [])

    def test_t4_04_mobile_cashier_320_and_375_workflow(self) -> None:
        sess = self.open_dashboard(mode="http", viewport=(375, 812))
        for w, h in ((375, 812), (320, 568)):
            for tab in ("recommender", "bundling", "rules", "benchmark"):
                sess.switch_tab(tab)
                sw, iw = check_horizontal_overflow(sess.page, w, h)
                self.assertLessEqual(sw, iw, f"Overflow on {tab} at {w}x{h}")

        sess.page.set_viewport_size({"width": 375, "height": 812})
        sess.switch_tab("recommender")
        sess.page.locator(".preset-btn").first.click()
        sess.switch_tab("bundling")
        cards = sess.page.locator(BUNDLE_ITEM_SELECTOR)
        self.assertGreater(cards.count(), 0, "Expected bundle cards")
        cards.first.click()
        sess.page.wait_for_selector("#tab-recommender.active", timeout=3000)

        targets = audit_visible_tap_targets(sess.page)
        for t in targets:
            self.assertGreaterEqual(t["height"], 43.5, f"Undersized tap target {t}")
            if "cart-tag" in t["cls"]:
                self.assertGreaterEqual(t["width"], 43.5)

        sess.switch_tab("rules")
        for t in audit_visible_tap_targets(sess.page):
            if t["id"] in {"filterConf", "filterLift"}:
                self.assertGreaterEqual(t["height"], 43.5)

        sess.switch_tab("benchmark")
        self.assertGreater(sess.page.locator("#benchmarkVisual .bench-fill").count(), 0)

    def test_t4_05_offline_classroom_presenter_file_mode_workflow(self) -> None:
        sess = self.open_dashboard(mode="file")
        sess.assert_clean_telemetry()
        _, rules = read_csv_dicts(RULES_CSV_PATH)
        distinct_rule_items = {x.strip() for r in rules for c in ("antecedents", "consequents") for x in r[c].split(",")}
        self.assertEqual(sess.page.locator("#kpiTotal").inner_text().strip(), "200")
        self.assertEqual(sess.page.locator("#kpiItems").inner_text().strip(), str(len(distinct_rule_items)))

        sess.page.locator(".preset-btn[data-preset='Juice']").click()
        self.assertGreater(sess.page.locator("#recResults .rec-row").count(), 0)

        sess.switch_tab("bundling")
        self.assertEqual(sess.page.locator(BUNDLE_ITEM_SELECTOR).count(), 10)

        sess.switch_tab("rules")
        self.assertGreater(sess.page.locator("#rulesTableBody tr").count(), 0)

        sess.switch_tab("benchmark")
        self.assertEqual(sess.page.locator("#benchmarkBody tr").count(), 7)
        self.assertGreater(sess.page.locator("#benchmarkVisual .bench-fill").count(), 0)
        sess.assert_clean_telemetry()

    def test_t4_06_data_mining_notebook_reproducibility_and_export_sync(self) -> None:
        nb = load_notebook()
        imports = parse_notebook_imports(nb)
        for forbidden in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(forbidden, {m.lower() for m in imports})
        self.assertIn("tracemalloc", imports)
        self.assertGreaterEqual(len(get_png_outputs(nb)), 9)
        self.assertTrue(find_cells(nb, pattern=r"NON_PRODUCT"))
        self.assertTrue(find_cells(nb, pattern=r"9423|9,423|9\.423"))

        res = run_notebook_full()
        baskets = get_notebook_baskets(res.namespace)
        self.assertEqual(len(baskets), 5495)
        ap = invoke_mining_algo(res.namespace, "apriori", baskets, 0.005)
        fp = invoke_mining_algo(res.namespace, "fpgrowth", baskets, 0.005)
        ec = invoke_mining_algo(res.namespace, "eclat", baskets, 0.005)
        self.assertEqual(set(ap.keys()), set(fp.keys()))
        self.assertEqual(set(ap.keys()), set(ec.keys()))

        rules = invoke_make_rules(res.namespace, fp, 0.1, n_trx=len(baskets))
        self.assertEqual(len(rules), 200)
        self.assertIn("leverage", rules[0])
        self.assertIn("conviction", rules[0])

        peak_kb = invoke_measure_memory(res.namespace, res.namespace["eclat"], baskets[:200], 0.05)
        self.assertGreater(float(peak_kb), 0.0)

        for seg in ("morning", "afternoon", "weekday", "weekend"):
            self.assertIn(seg, res.stdout.lower())

        data = load_embedded_data_js(strict=True)
        self.assertEqual(len(data["EMBEDDED_RULES"]), 200)
        self.assertEqual(len(data["EMBEDDED_BENCHMARK"]), 7)
        self.assertIn("association_rules.csv", res.exported_files)
        self.assertIn("benchmark_results.csv", res.exported_files)

    def test_t4_07_full_antislop_wcag_and_academic_integrity_audit(self) -> None:
        imports = parse_notebook_imports()
        for bad in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(bad, {m.lower() for m in imports})

        nb = load_notebook()
        for idx, cell in enumerate(nb.cells):
            self.assertNotIn("\u2014", cell.source, f"Em-dash in notebook cell {idx}")

        for p in (INDEX_HTML_PATH, APP_JS_PATH, STYLE_CSS_PATH, DATA_JS_PATH, DESIGN_MD_PATH, README_MD_PATH):
            self.assertTrue(p.exists(), f"Missing {p.name}")
            self.assertNotIn("\u2014", p.read_text(encoding="utf-8"), f"Em-dash in {p.name}")

        sess = self.open_dashboard(mode="http")
        for sel in ("body", ".muted", ".masthead h1", ".tab.active"):
            items = measure_element_contrast(sess.page, sel)
            self.assertGreater(len(items), 0)
            for it in items:
                self.assertGreaterEqual(it["ratio"], 3.0 if it["fontSize"] >= 18.0 else 4.5)

        for token in ("--color-bar-fp", "--color-border-strong"):
            raw = sess.page.evaluate(f"() => getComputedStyle(document.documentElement).getPropertyValue({token!r}).trim()")
            self.assertTrue(raw, f"Missing CSS token {token}")
            ratio = contrast_ratio(resolve_css_custom_color(sess.page, token), resolve_css_custom_color(sess.page, "--color-surface"))
            self.assertGreaterEqual(ratio, 3.0)

        sess.page.locator("#tab-btn-rules").focus()
        sess.page.keyboard.press("Enter")
        sess.page.wait_for_selector("#tab-rules.active", timeout=3000)
        sess.page.locator("#filterConf").focus()
        focus_ok = sess.page.locator("#filterConf").evaluate(
            "el => { const s = getComputedStyle(el); return (s.outlineStyle !== 'none' && s.outlineWidth !== '0px') || s.boxShadow !== 'none'; }"
        )
        self.assertTrue(focus_ok)

    def test_t4_08_fresh_setup_and_documentation_verification(self) -> None:
        self.assertTrue(REQUIREMENTS_TXT_PATH.exists())
        self.assertTrue(README_MD_PATH.exists())
        req_txt = REQUIREMENTS_TXT_PATH.read_text(encoding="utf-8").lower()
        for bad in FORBIDDEN_MINING_LIBS:
            self.assertNotIn(bad, req_txt)
        readme = README_MD_PATH.read_text(encoding="utf-8")
        self.assertIn("http.server", readme)
        self.assertIn("file://", readme)

        with EphemeralHTTPServer(REPO_ROOT) as srv:
            for rel in (
                "dashboard/index.html",
                "dashboard/style.css",
                "dashboard/app.js",
                "dashboard/data.js",
                "association_rules.csv",
                "benchmark_results.csv",
            ):
                with urllib.request.urlopen(srv.url(rel), timeout=5) as resp:
                    self.assertEqual(resp.status, 200)

    def test_t4_09_data_analyst_rule_exploration_and_negative_lift_diagnosis(self) -> None:
        _, rows = read_csv_dicts(RULES_CSV_PATH)
        expected_pos = sum(1 for r in rows if float(r["lift"]) >= 1.0)
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("rules")
        self.assertEqual(sess.page.locator("#rulesTableBody tr").count(), expected_pos)
        sess.set_range_value("#filterLift", "0")
        total_default = sess.page.locator("#rulesTableBody tr").count()
        self.assertEqual(total_default, 200)

        sess.page.locator("#ruleSearch").fill("Tea")
        sess.page.locator("#ruleSearch").dispatch_event("input")
        tea_count = sess.page.locator("#rulesTableBody tr").count()
        self.assertGreater(tea_count, 0)
        self.assertLess(tea_count, total_default)
        self.assertIn(str(tea_count), sess.page.locator("#rulesCountLabel").inner_text())

        sess.page.locator("#sortBy").select_option("confidence")
        sess.set_range_value("#filterConf", "0.3")
        self.assertLessEqual(sess.page.locator("#rulesTableBody tr").count(), tea_count)

        sess.switch_tab("recommender")
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        # Upload a diagnostic CSV with both positive and negative lift rules to verify visual distinction
        diag_csv = make_custom_rules_csv(
            [
                ("Tea", "Brownie", 0.04, 0.25, 0.78, -0.01, 0.88),
                ("Tea", "Toast", 0.05, 0.35, 1.95, 0.02, 1.35),
            ]
        )
        sess.upload_csv_bytes("diag.csv", diag_csv)
        sess.page.locator("#recMinLift").fill("0")
        sess.page.locator("#recMinLift").dispatch_event("input")
        sess.page.locator("#itemPicker button", has_text="Tea").first.click()
        self.assertEqual(sess.page.locator("#recResults .tag-lift-neg").count(), 1)
        self.assertEqual(sess.page.locator("#recResults .tag-lift:not(.tag-lift-neg)").count(), 1)

    def test_t4_10_algorithm_benchmark_evaluation_workflow(self) -> None:
        _, bench_rows = read_csv_dicts(BENCHMARK_CSV_PATH)
        sess = self.open_dashboard(mode="http")
        sess.switch_tab("benchmark")
        desc = sess.page.locator("#benchmarkDesc").inner_text()
        self.assertTrue("5.495" in desc or "5,495" in desc or "5495" in desc)
        self.assertIn("81", desc)

        body_rows = sess.page.locator("#benchmarkBody tr")
        self.assertEqual(body_rows.count(), 7)
        for i, exp in enumerate(bench_rows):
            row_txt = body_rows.nth(i).inner_text()
            self.assertIn(exp["itemsets"], row_txt)

        bars = sess.page.locator("#benchmarkVisual .bench-fill")
        self.assertGreater(bars.count(), 0)
        for i in range(bars.count()):
            self.assertEqual(bars.nth(i).evaluate("el => getComputedStyle(el).minWidth"), "3px")
            self.assertGreaterEqual(bars.nth(i).evaluate("el => el.getBoundingClientRect().width"), 3.0)


if __name__ == "__main__":
    unittest.main()
