"""Shared harness utilities for opaque-box E2E tests."""

from __future__ import annotations

import ast
import base64
import csv
import functools
import hashlib
import http.server
import io
import json
import math
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import nbformat
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "analisis_toko_roti_apriori_fpgrowth_eclat.ipynb"
DATA_CSV_PATH = REPO_ROOT / "bread_basket.csv"
ONEHOT_CSV_PATH = REPO_ROOT / "basket_onehot.csv"
RULES_CSV_PATH = REPO_ROOT / "association_rules.csv"
BENCHMARK_CSV_PATH = REPO_ROOT / "benchmark_results.csv"
DASHBOARD_DIR = REPO_ROOT / "dashboard"
INDEX_HTML_PATH = DASHBOARD_DIR / "index.html"
STYLE_CSS_PATH = DASHBOARD_DIR / "style.css"
APP_JS_PATH = DASHBOARD_DIR / "app.js"
DATA_JS_PATH = DASHBOARD_DIR / "data.js"
DESIGN_MD_PATH = REPO_ROOT / "DESIGN.md"
README_MD_PATH = REPO_ROOT / "README.md"
REQUIREMENTS_TXT_PATH = REPO_ROOT / "requirements.txt"

BENCHMARK_SUPPORTS = [0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05]
BUNDLE_ITEM_SELECTOR = "#bundlingList .bundle-row, #bundlingList .bundle-card"
AMBIGUOUS_ITEMS = [
    "Afternoon with the baker",
    "Argentina night",
    "Hack the stack",
    "Siblings",
    "The nomad",
    "Keeping it local",
]
FORBIDDEN_MINING_LIBS = ("mlxtend", "apyori", "efficient_apriori", "efficient-apriori", "orange3")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Static HTTP handler serving REPO_ROOT without stderr request noise."""

    def __init__(self, *args: Any, directory: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class EphemeralHTTPServer:
    """Thread-backed local HTTP server bound to 127.0.0.1:0 with deterministic cleanup."""

    def __init__(self, root: Path = REPO_ROOT) -> None:
        self.root = Path(root)
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> EphemeralHTTPServer:
        if self._httpd is not None:
            return self
        handler = functools.partial(_QuietHandler, directory=str(self.root))
        self._httpd = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            finally:
                self._httpd.server_close()
                self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def url(self, rel_path: str = "dashboard/index.html") -> str:
        clean = rel_path.lstrip("/")
        return f"http://127.0.0.1:{self.port}/{clean}"

    def __enter__(self) -> EphemeralHTTPServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


@dataclass
class DashboardSession:
    """Per-test isolated browser context, page, and error telemetry."""

    context: BrowserContext
    page: Page
    console_errors: list[str]
    console_messages: list[tuple[str, str]]
    page_errors: list[str]
    failed_requests: list[str]
    http_error_urls: list[tuple[int, str]]

    def switch_tab(self, tab_name: str) -> None:
        btn = self.page.locator(f"#tab-btn-{tab_name}")
        btn.click()
        self.page.wait_for_selector(f"#tab-{tab_name}.active", timeout=3000)

    def upload_csv_bytes(self, filename: str, payload: bytes) -> None:
        self.page.locator("#csvUpload").set_input_files(
            {
                "name": filename,
                "mimeType": "text/csv",
                "buffer": payload,
            }
        )
        self.page.wait_for_timeout(150)

    def upload_csv_text(self, filename: str, text: str) -> None:
        self.upload_csv_bytes(filename, text.encode("utf-8"))

    def set_range_value(self, selector: str, value: float | int | str) -> None:
        loc = self.page.locator(selector)
        if loc.count() == 0:
            raise AssertionError(f"Missing slider/input element: {selector}")
        loc.first.evaluate(
            """(el, val) => {
                el.value = String(val);
                el.dispatchEvent(new Event('input', { bubbles: true }));
                el.dispatchEvent(new Event('change', { bubbles: true }));
            }""",
            str(value),
        )
        self.page.wait_for_timeout(50)

    def assert_clean_telemetry(self, allow_external_abort: bool = False) -> None:
        relevant_failed = [
            url
            for url in self.failed_requests
            if not (allow_external_abort and "fonts.g" in url)
        ]
        if self.console_errors or self.page_errors or relevant_failed or self.http_error_urls:
            raise AssertionError(
                "Browser errors detected: "
                f"console_errors={self.console_errors!r}, "
                f"page_errors={self.page_errors!r}, "
                f"failed_requests={relevant_failed!r}, "
                f"http_errors={self.http_error_urls!r}"
            )


class PlaywrightDashboardTestCase(unittest.TestCase):
    """Base TestCase sharing headless Chromium and ephemeral HTTP server per class."""

    _pw: Playwright | None = None
    _browser: Browser | None = None
    _http_server: EphemeralHTTPServer | None = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._pw = sync_playwright().start()
        cls._browser = cls._pw.chromium.launch(headless=True)
        cls._http_server = EphemeralHTTPServer(REPO_ROOT).start()

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            if cls._http_server is not None:
                cls._http_server.stop()
                cls._http_server = None
        finally:
            try:
                if cls._browser is not None:
                    cls._browser.close()
                    cls._browser = None
            finally:
                if cls._pw is not None:
                    cls._pw.stop()
                    cls._pw = None
            super().tearDownClass()

    def open_dashboard(
        self,
        mode: str = "http",
        viewport: tuple[int, int] = (1280, 800),
        wait_hydrated: bool = True,
        block_fonts: bool = False,
    ) -> DashboardSession:
        assert self._browser is not None
        assert self._http_server is not None
        context = self._browser.new_context(
            viewport={"width": viewport[0], "height": viewport[1]}
        )
        self.addCleanup(context.close)
        page = context.new_page()

        console_errors: list[str] = []
        console_messages: list[tuple[str, str]] = []
        page_errors: list[str] = []
        failed_requests: list[str] = []
        http_error_urls: list[tuple[int, str]] = []

        def on_console(msg: Any) -> None:
            console_messages.append((msg.type, msg.text))
            if msg.type == "error":
                console_errors.append(msg.text)

        def on_pageerror(err: Any) -> None:
            page_errors.append(str(err))

        def on_requestfailed(req: Any) -> None:
            failed_requests.append(req.url)

        def on_response(resp: Any) -> None:
            if resp.url.startswith("http://127.0.0.1") and resp.status >= 400:
                http_error_urls.append((resp.status, resp.url))

        page.on("console", on_console)
        page.on("pageerror", on_pageerror)
        page.on("requestfailed", on_requestfailed)
        page.on("response", on_response)

        if block_fonts:
            # Return empty 200 stylesheet/font stub instead of route.abort() to simulate cached/offline CSS without Chromium net::ERR_FAILED noise.
            page.route(
                re.compile(r"https://fonts\.(googleapis|gstatic)\.com/.*"),
                lambda route: route.fulfill(status=200, content_type="text/css", body=""),
            )

        target_url = (
            self._http_server.url("dashboard/index.html")
            if mode == "http"
            else INDEX_HTML_PATH.as_uri()
        )
        page.goto(target_url, wait_until="domcontentloaded")
        if wait_hydrated:
            page.wait_for_function(
                "() => { const el = document.querySelector('#kpiTotal'); return el && el.textContent.trim() !== '...' && el.textContent.trim() !== ''; }",
                timeout=10000,
            )
        return DashboardSession(
            context=context,
            page=page,
            console_errors=console_errors,
            console_messages=console_messages,
            page_errors=page_errors,
            failed_requests=failed_requests,
            http_error_urls=http_error_urls,
        )


def load_notebook() -> nbformat.NotebookNode:
    """Read the main notebook as nbformat v4 without modifying disk state."""
    return nbformat.read(NOTEBOOK_PATH, as_version=4)


def get_png_outputs(nb: nbformat.NotebookNode | None = None) -> list[tuple[int, str, str]]:
    """Return (cell_idx, base64_data, sha256_hex) for all image/png outputs in the notebook."""
    if nb is None:
        nb = load_notebook()
    results: list[tuple[int, str, str]] = []
    for idx, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                b64 = data["image/png"]
                if isinstance(b64, list):
                    b64 = "".join(b64)
                b64_clean = b64.strip()
                digest = hashlib.sha256(b64_clean.encode("ascii")).hexdigest()
                results.append((idx, b64_clean, digest))
    return results


def find_cells(
    nb: nbformat.NotebookNode,
    cell_type: str | None = None,
    pattern: str | None = None,
    flags: int = re.IGNORECASE,
) -> list[tuple[int, nbformat.NotebookNode]]:
    """Locate notebook cells by type and regex pattern, resilient to cell insertions."""
    rx = re.compile(pattern, flags) if pattern else None
    matched: list[tuple[int, nbformat.NotebookNode]] = []
    for idx, cell in enumerate(nb.cells):
        if cell_type and cell.cell_type != cell_type:
            continue
        if rx is None or rx.search(cell.source):
            matched.append((idx, cell))
    return matched


class _PlotStub:
    """Minimal matplotlib/seaborn stand-in supporting subplots unpacking and numeric ops."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> _PlotStub:
        return _PlotStub()

    def __getattr__(self, name: str) -> Any:
        if name in {"flat", "ravel", "flatten"}:
            return [_PlotStub(), _PlotStub(), _PlotStub(), _PlotStub()]
        return _PlotStub()

    def __iter__(self) -> Any:
        return iter((_PlotStub(), _PlotStub()))

    def __getitem__(self, key: Any) -> _PlotStub:
        return _PlotStub()

    def __setitem__(self, key: Any, value: Any) -> None:
        return

    def __contains__(self, key: Any) -> bool:
        return False

    def __len__(self) -> int:
        return 2

    def __add__(self, other: Any) -> float:
        return float(other) if isinstance(other, (int, float)) else 0.0

    def __radd__(self, other: Any) -> float:
        return self.__add__(other)

    def __sub__(self, other: Any) -> float:
        return -float(other) if isinstance(other, (int, float)) else 0.0

    def __rsub__(self, other: Any) -> float:
        return float(other) if isinstance(other, (int, float)) else 0.0

    def __mul__(self, other: Any) -> float:
        return 0.0

    def __rmul__(self, other: Any) -> float:
        return 0.0

    def __truediv__(self, other: Any) -> float:
        return 0.0

    def __format__(self, spec: str) -> str:
        return "0"

    def __int__(self) -> int:
        return 0

    def __float__(self) -> float:
        return 0.0

    def __bool__(self) -> bool:
        return False

    def subplots(self, nrows: int = 1, ncols: int = 1, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        if nrows == 1 and ncols == 1:
            return _PlotStub(), _PlotStub()
        if nrows == 1 or ncols == 1:
            count = max(nrows, ncols)
            return _PlotStub(), _AxesArray([_PlotStub() for _ in range(count)])
        grid = [[_PlotStub() for _ in range(ncols)] for _ in range(nrows)]
        return _PlotStub(), _AxesArray(grid)


class _AxesArray(list):
    """List wrapper supporting 2D tuple indexing and .flat/.flatten() like numpy ndarray of axes."""

    @property
    def flat(self) -> list[_PlotStub]:
        out: list[_PlotStub] = []
        for item in self:
            if isinstance(item, list):
                out.extend(item)
            else:
                out.append(item)
        return out

    def flatten(self) -> list[_PlotStub]:
        return self.flat

    def ravel(self) -> list[_PlotStub]:
        return self.flat

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple):
            r, c = key
            return super().__getitem__(r)[c]
        return super().__getitem__(key)


def _install_plot_stubs(saved: dict[str, Any]) -> None:
    stub = _PlotStub()
    mod_names = [
        "matplotlib",
        "matplotlib.pyplot",
        "matplotlib.ticker",
        "matplotlib.cm",
        "matplotlib.colors",
        "matplotlib.patches",
        "seaborn",
    ]
    for name in mod_names:
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        mod.__dict__.update(
            {
                "__getattr__": lambda attr, _s=stub: getattr(_s, attr),
                "subplots": stub.subplots,
                "use": lambda *a, **kw: None,
                "rcParams": {},
            }
        )
        if name == "matplotlib":
            mod.pyplot = stub
        sys.modules[name] = mod


@dataclass
class NotebookRunResult:
    namespace: dict[str, Any]
    stdout: str
    exported_files: dict[str, str]
    cell_timings: list[tuple[int, float]]


def _is_benchmark_loop_cell(src: str) -> bool:
    return (
        "SUPPORTS" in src
        and "0.001" in src
        and ("apriori(" in src or "fpgrowth(" in src or "eclat(" in src)
        and "for " in src
    )


def _is_export_cell(src: str) -> bool:
    return "association_rules.csv" in src and (
        "to_csv" in src or "dashboard/data.js" in src
    )


def _exec_notebook_cells(mode: str) -> NotebookRunResult:
    import time

    nb = load_notebook()
    with tempfile.TemporaryDirectory(prefix="bb_nb_iso_") as tmp_str:
        tmp_dir = Path(tmp_str)
        (tmp_dir / "dashboard").mkdir(parents=True, exist_ok=True)
        os.symlink(DATA_CSV_PATH, tmp_dir / "bread_basket.csv")

        def _nb_display(*objs: Any, **kw: Any) -> None:
            for o in objs:
                print(o.to_string() if hasattr(o, "to_string") else o)

        ns: dict[str, Any] = {
            "__name__": "__main__",
            "display": _nb_display,
        }
        stdout_buf = io.StringIO()
        cell_timings: list[tuple[int, float]] = []

        old_cwd = os.getcwd()
        old_stdout = sys.stdout
        saved_mods: dict[str, Any] = {}
        try:
            _install_plot_stubs(saved_mods)
            os.chdir(tmp_dir)
            sys.stdout = stdout_buf

            for idx, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                src = cell.source
                if not src.strip():
                    continue
                if mode == "fast" and (_is_benchmark_loop_cell(src) or _is_export_cell(src)):
                    # Preserve any helper functions (e.g. measure_memory, timed) defined in a skipped loop cell.
                    cleaned_lines = [
                        ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))
                    ]
                    tree = ast.parse("\n".join(cleaned_lines))
                    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
                    if defs:
                        mod_ast = ast.Module(body=defs, type_ignores=[])
                        ast.fix_missing_locations(mod_ast)
                        exec(compile(mod_ast, f"nb_cell_{idx}_defs", "exec"), ns)
                    continue
                # Strip IPython line/cell magics if any exist
                cleaned_lines = [
                    ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))
                ]
                cleaned_src = "\n".join(cleaned_lines)
                t0 = time.perf_counter()
                exec(compile(cleaned_src, f"nb_cell_{idx}", "exec"), ns)
                cell_timings.append((idx, time.perf_counter() - t0))
        finally:
            sys.stdout = old_stdout
            os.chdir(old_cwd)
            for name, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

        exported: dict[str, str] = {}
        for rel in (
            "association_rules.csv",
            "benchmark_results.csv",
            "basket_onehot.csv",
            "dashboard/data.js",
        ):
            fp = tmp_dir / rel
            if fp.exists():
                exported[rel] = fp.read_text(encoding="utf-8")

        return NotebookRunResult(
            namespace=ns,
            stdout=stdout_buf.getvalue(),
            exported_files=exported,
            cell_timings=cell_timings,
        )


@functools.lru_cache(maxsize=1)
def run_notebook_full() -> NotebookRunResult:
    """Execute all notebook code cells in an isolated temp dir (cached per test process)."""
    return _exec_notebook_cells(mode="full")


def run_notebook_fast() -> NotebookRunResult:
    """Return the cached isolated notebook execution result so all definitions stay intact."""
    return run_notebook_full()


def run_notebook_isolated(mode: str = "fast") -> NotebookRunResult:
    if mode == "full":
        return run_notebook_full()
    if mode == "fast":
        return run_notebook_fast()
    raise ValueError(f"Unsupported notebook execution mode: {mode!r}")


def parse_notebook_imports(nb: nbformat.NotebookNode | None = None) -> set[str]:
    """Extract all imported top-level module names from notebook code cells via AST."""
    if nb is None:
        nb = load_notebook()
    mods: set[str] = set()
    for cell in nb.cells:
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        cleaned = "\n".join(
            ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("%", "!"))
        )
        tree = ast.parse(cleaned)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
    return mods


def load_embedded_data_js(path: Path = DATA_JS_PATH, strict: bool = True) -> dict[str, Any]:
    """Evaluate dashboard/data.js inside an isolated Node vm context and return window fields."""
    node_script = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        "const code = fs.readFileSync(process.argv[1], 'utf8');\n"
        "const ctx = { window: {} };\n"
        "vm.runInNewContext(code, ctx, { filename: process.argv[1] });\n"
        "process.stdout.write(JSON.stringify(ctx.window));\n"
    )
    proc = subprocess.run(
        ["node", "-e", node_script, str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    if strict:
        def _reject_const(val: str) -> Any:
            raise ValueError(f"Non-finite JSON constant in data.js: {val}")

        return json.loads(proc.stdout, parse_constant=_reject_const)
    return json.loads(proc.stdout)


def read_csv_dicts(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    return headers, rows


def compute_expected_top10_bundles(
    rules_rows: list[dict[str, Any]],
    min_conf: float = 0.2,
) -> list[dict[str, Any]]:
    """Compute canonical Top 10 1-to-1 undirected bundles per PROJECT.md Contract 1."""
    eligible: list[dict[str, Any]] = []
    for r in rules_rows:
        ant = str(r["antecedents"]).strip()
        con = str(r["consequents"]).strip()
        if "," in ant or "," in con:
            continue
        conf = float(r["confidence"])
        lift = float(r["lift"])
        sup = float(r["support"])
        if lift > 1.0 and conf >= min_conf:
            eligible.append(
                {
                    "triggerItem": ant,
                    "pairedItem": con,
                    "support": sup,
                    "confidence": conf,
                    "lift": lift,
                }
            )
    eligible.sort(key=lambda x: (-x["lift"], -x["confidence"]))
    seen: set[frozenset[str]] = set()
    bundles: list[dict[str, Any]] = []
    for item in eligible:
        key = frozenset((item["triggerItem"], item["pairedItem"]))
        if key in seen:
            continue
        seen.add(key)
        bundles.append(item)
        if len(bundles) == 10:
            break
    return bundles


def _srgb_gamma_encode(c_lin: float) -> float:
    c = min(1.0, max(0.0, c_lin))
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _srgb_to_linear(c_255: float) -> float:
    c = min(1.0, max(0.0, c_255 / 255.0))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _oklab_to_srgb_tuple(L: float, a: float, b: float, alpha: float = 1.0) -> tuple[float, float, float, float]:
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3

    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    return (
        _srgb_gamma_encode(r_lin) * 255.0,
        _srgb_gamma_encode(g_lin) * 255.0,
        _srgb_gamma_encode(b_lin) * 255.0,
        min(1.0, max(0.0, alpha)),
    )


def oklch_to_srgb_tuple(L: float, C: float, H_deg: float, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Convert CSS Color 4 oklch(L C H) into 0..255 sRGB + alpha."""
    h_rad = math.radians(H_deg)
    a = C * math.cos(h_rad)
    b = C * math.sin(h_rad)
    return _oklab_to_srgb_tuple(L, a, b, alpha)


def _parse_angle_deg(token: str) -> float:
    tok = token.strip().lower()
    if tok.endswith("deg"):
        return float(tok[:-3])
    if tok.endswith("rad"):
        return math.degrees(float(tok[:-3]))
    if tok.endswith("grad"):
        return float(tok[:-4]) * 0.9
    if tok.endswith("turn"):
        return float(tok[:-4]) * 360.0
    return float(tok)


def parse_css_color(color_str: str) -> tuple[float, float, float, float]:
    """Parse oklch(), rgb(), rgba(), or #hex into (r_255, g_255, b_255, alpha)."""
    s = color_str.strip()
    if s.lower() == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    if s.startswith("#"):
        hx = s[1:]
        if len(hx) == 3:
            r, g, b = (int(c * 2, 16) for c in hx)
            return (float(r), float(g), float(b), 1.0)
        if len(hx) == 6:
            return (float(int(hx[0:2], 16)), float(int(hx[2:4], 16)), float(int(hx[4:6], 16)), 1.0)
        if len(hx) == 8:
            return (
                float(int(hx[0:2], 16)),
                float(int(hx[2:4], 16)),
                float(int(hx[4:6], 16)),
                int(hx[6:8], 16) / 255.0,
            )

    m_oklch = re.match(r"^oklch\(\s*(.+)\s*\)$", s, re.IGNORECASE)
    if m_oklch:
        body = m_oklch.group(1)
        alpha = 1.0
        if "/" in body:
            coords, alpha_part = body.split("/", 1)
            alpha_part = alpha_part.strip()
            alpha = float(alpha_part[:-1]) / 100.0 if alpha_part.endswith("%") else float(alpha_part)
        else:
            coords = body
        parts = coords.split()
        if len(parts) != 3:
            raise ValueError(f"Invalid oklch() color: {color_str!r}")
        L = float(parts[0][:-1]) / 100.0 if parts[0].endswith("%") else float(parts[0])
        C = float(parts[1][:-1]) * 0.4 / 100.0 if parts[1].endswith("%") else float(parts[1])
        H = 0.0 if parts[2].lower() == "none" else _parse_angle_deg(parts[2])
        return oklch_to_srgb_tuple(L, C, H, alpha)

    m_oklab = re.match(r"^oklab\(\s*(.+)\s*\)$", s, re.IGNORECASE)
    if m_oklab:
        body = m_oklab.group(1)
        alpha = 1.0
        if "/" in body:
            coords, alpha_part = body.split("/", 1)
            alpha_part = alpha_part.strip()
            alpha = float(alpha_part[:-1]) / 100.0 if alpha_part.endswith("%") else float(alpha_part)
        else:
            coords = body
        parts = coords.split()
        if len(parts) != 3:
            raise ValueError(f"Invalid oklab() color: {color_str!r}")
        L = float(parts[0][:-1]) / 100.0 if parts[0].endswith("%") else float(parts[0])
        a = float(parts[1][:-1]) * 0.4 / 100.0 if parts[1].endswith("%") else float(parts[1])
        b = float(parts[2][:-1]) * 0.4 / 100.0 if parts[2].endswith("%") else float(parts[2])
        return _oklab_to_srgb_tuple(L, a, b, alpha)

    m_csrgb = re.match(r"^color\(\s*srgb\s+(.+)\s*\)$", s, re.IGNORECASE)
    if m_csrgb:
        body = m_csrgb.group(1)
        alpha = 1.0
        if "/" in body:
            coords, alpha_part = body.split("/", 1)
            alpha_part = alpha_part.strip()
            alpha = float(alpha_part[:-1]) / 100.0 if alpha_part.endswith("%") else float(alpha_part)
        else:
            coords = body
        parts = coords.split()
        return (
            min(255.0, max(0.0, float(parts[0]) * 255.0)),
            min(255.0, max(0.0, float(parts[1]) * 255.0)),
            min(255.0, max(0.0, float(parts[2]) * 255.0)),
            alpha,
        )

    m_rgb = re.match(r"^rgba?\(\s*(.+)\s*\)$", s, re.IGNORECASE)
    if m_rgb:
        body = m_rgb.group(1)
        alpha = 1.0
        if "/" in body:
            coords, alpha_part = body.split("/", 1)
            alpha_part = alpha_part.strip()
            alpha = float(alpha_part[:-1]) / 100.0 if alpha_part.endswith("%") else float(alpha_part)
            parts = [p.strip() for p in coords.replace(",", " ").split() if p.strip()]
        else:
            parts = [p.strip() for p in body.replace(",", " ").split() if p.strip()]
            if len(parts) == 4:
                a_str = parts.pop()
                alpha = float(a_str[:-1]) / 100.0 if a_str.endswith("%") else float(a_str)
        vals = [
            float(p[:-1]) * 255.0 / 100.0 if p.endswith("%") else float(p)
            for p in parts[:3]
        ]
        return (vals[0], vals[1], vals[2], alpha)

    raise ValueError(f"Unsupported CSS color format: {color_str!r}")


def composite_rgba(
    fg: tuple[float, float, float, float],
    bg: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    a = fg[3]
    return (
        fg[0] * a + bg[0] * (1.0 - a),
        fg[1] * a + bg[1] * (1.0 - a),
        fg[2] * a + bg[2] * (1.0 - a),
        1.0,
    )


def relative_luminance(rgb: tuple[float, float, float, float]) -> float:
    r = _srgb_to_linear(rgb[0])
    g = _srgb_to_linear(rgb[1])
    b = _srgb_to_linear(rgb[2])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg_str: str, bg_str: str) -> float:
    """Compute WCAG 2.1 contrast ratio between foreground and background CSS color strings."""
    bg_raw = parse_css_color(bg_str)
    bg = composite_rgba(bg_raw, (255.0, 255.0, 255.0, 1.0)) if bg_raw[3] < 1.0 else bg_raw
    fg_raw = parse_css_color(fg_str)
    fg = composite_rgba(fg_raw, bg) if fg_raw[3] < 1.0 else fg_raw
    l1 = relative_luminance(fg)
    l2 = relative_luminance(bg)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def measure_element_contrast(page: Page, selector: str) -> list[dict[str, Any]]:
    """Measure WCAG text contrast for matching visible elements with ancestor background compositing."""
    items = page.evaluate(
        """(sel) => {
            const nodes = Array.from(document.querySelectorAll(sel));
            return nodes.map((el) => {
                const style = getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') return null;
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) return null;
                const bgChain = [];
                let cur = el;
                while (cur) {
                    bgChain.push(getComputedStyle(cur).backgroundColor);
                    cur = cur.parentElement;
                }
                return {
                    fg: style.color,
                    bgChain: bgChain.reverse(),
                    fontSize: parseFloat(style.fontSize),
                    fontWeight: style.fontWeight,
                    text: el.textContent.trim().slice(0, 60),
                };
            }).filter(Boolean);
        }""",
        selector,
    )
    results: list[dict[str, Any]] = []
    for item in items:
        bg = (255.0, 255.0, 255.0, 1.0)
        for bg_str in item["bgChain"]:
            bg_rgba = parse_css_color(bg_str)
            if bg_rgba[3] > 0.0:
                bg = composite_rgba(bg_rgba, bg)
        fg_raw = parse_css_color(item["fg"])
        fg = composite_rgba(fg_raw, bg) if fg_raw[3] < 1.0 else fg_raw
        l1 = relative_luminance(fg)
        l2 = relative_luminance(bg)
        ratio = (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)
        results.append(
            {
                "fg": fg,
                "bg": bg,
                "ratio": ratio,
                "fontSize": item["fontSize"],
                "fontWeight": item["fontWeight"],
                "text": item["text"],
            }
        )
    return results


def resolve_css_custom_color(page: Page, var_name: str) -> str:
    """Resolve a CSS custom property value (including oklch()) via Chromium computed style."""
    return page.evaluate(
        """(name) => {
            const probe = document.createElement('span');
            probe.style.color = `var(${name})`;
            probe.style.display = 'none';
            document.body.appendChild(probe);
            const resolved = getComputedStyle(probe).color;
            probe.remove();
            return resolved;
        }""",
        var_name,
    )


def check_horizontal_overflow(page: Page, width: int, height: int) -> tuple[int, int]:
    page.set_viewport_size({"width": width, "height": height})
    page.wait_for_timeout(80)
    dims = page.evaluate("() => [document.documentElement.scrollWidth, window.innerWidth]")
    return int(dims[0]), int(dims[1])


def audit_visible_tap_targets(page: Page) -> list[dict[str, Any]]:
    """Return bounding boxes of visible interactive controls (excluding off-screen .skip-link)."""
    return page.evaluate(
        """() => {
            const sel = "button, a, input[type='range'], input[type='number'], input[type='search'], select, label[for='csvUpload'], label.btn";
            const out = [];
            for (const el of document.querySelectorAll(sel)) {
                if (el.classList.contains('skip-link')) continue;
                const style = getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
                if (el.closest('[hidden]') || el.closest('.tab-panel:not(.active)')) continue;
                const r = el.getBoundingClientRect();
                if (r.width === 0 && r.height === 0) continue;
                out.push({
                    tag: el.tagName.toLowerCase(),
                    id: el.id || '',
                    cls: el.className || '',
                    text: (el.textContent || el.getAttribute('aria-label') || '').trim().slice(0, 40),
                    width: r.width,
                    height: r.height,
                });
            }
            return out;
        }"""
    )


def make_custom_rules_csv(
    rows: list[tuple[str, str, float, float, float, float, float]],
    include_extra_cols: bool = True,
    newline: str = "\n",
    bom: bool = False,
) -> bytes:
    """Build synthetic association_rules CSV bytes in memory."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator=newline)
    if include_extra_cols:
        writer.writerow(["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"])
        for ant, con, sup, conf, lift, lev, conv in rows:
            writer.writerow([ant, con, sup, conf, lift, lev, conv])
    else:
        writer.writerow(["antecedents", "consequents", "support", "confidence", "lift"])
        for ant, con, sup, conf, lift, _, _ in rows:
            writer.writerow([ant, con, sup, conf, lift])
    raw = buf.getvalue().encode("utf-8")
    return (b"\xef\xbb\xbf" + raw) if bom else raw


def get_notebook_baskets(ns: dict[str, Any]) -> list[set[str]]:
    """Obtain cleaned multi-item transactions from namespace or basket_onehot.csv."""
    for candidate in ("transactions_multi", "baskets_multi", "transactions", "baskets"):
        val = ns.get(candidate)
        if isinstance(val, list) and len(val) == 5495:
            return [set(t) for t in val]
    import pandas as pd

    df = pd.read_csv(ONEHOT_CSV_PATH)
    item_cols = [c for c in df.columns if c.lower() not in {"transaction", "unnamed: 0"}]
    records: list[set[str]] = []
    arr = df[item_cols].to_numpy()
    for row in arr:
        records.append({item_cols[i] for i, v in enumerate(row) if v})
    return records


def _adapt_baskets_for_fn(fn: Callable[..., Any], baskets: list[set[str]]) -> Any:
    import inspect

    sig = inspect.signature(fn)
    first_param = next(iter(sig.parameters.values()), None)
    if first_param and "df" in first_param.name.lower():
        import pandas as pd

        all_items = sorted({it for b in baskets for it in b})
        rows = [{it: (1 if it in b else 0) for it in all_items} for b in baskets]
        return pd.DataFrame(rows)
    return [set(b) for b in baskets]


def normalize_itemsets_result(raw: Any, n_trx: int) -> dict[frozenset[str], float]:
    """Normalize algorithm output to {frozenset(items): support_float}."""
    if isinstance(raw, tuple) and len(raw) >= 1:
        raw = raw[0]
    out: dict[frozenset[str], float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            fs = frozenset(k) if not isinstance(k, frozenset) else k
            val = float(v)
            if val > 1.0 and n_trx > 0:
                val = val / n_trx
            out[fs] = val
        return out
    if hasattr(raw, "iterrows"):
        for _, row in raw.iterrows():
            items = row.get("itemsets", row.get("itemset"))
            sup = float(row["support"])
            out[frozenset(items)] = sup
        return out
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, tuple) and len(entry) >= 2:
                fs = frozenset(entry[0])
                val = float(entry[1])
                if val > 1.0 and n_trx > 0:
                    val = val / n_trx
                out[fs] = val
        return out
    raise TypeError(f"Unsupported frequent itemset return type: {type(raw)!r}")


def invoke_mining_algo(
    ns: dict[str, Any],
    algo_name: str,
    baskets: list[set[str]],
    min_support: float,
) -> dict[frozenset[str], float]:
    """Invoke apriori, fpgrowth, or eclat from notebook namespace without assuming exact arg names."""
    import inspect

    if algo_name not in ns:
        raise AssertionError(f"Notebook namespace missing required function {algo_name!r}")
    fn = ns[algo_name]
    adapted = _adapt_baskets_for_fn(fn, baskets)
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    if len(params) >= 2:
        raw = fn(adapted, min_support)
    elif len(params) == 1:
        raw = fn(adapted)
    else:
        raise AssertionError(f"Unexpected signature for {algo_name}: {sig}")
    return normalize_itemsets_result(raw, len(baskets))


def invoke_make_rules(
    ns: dict[str, Any],
    freq_itemsets: dict[frozenset[str], float],
    min_confidence: float,
    n_trx: int | None = None,
) -> list[dict[str, Any]]:
    """Invoke make_rules from notebook namespace and return list of normalized rule dicts."""
    import inspect
    import pandas as pd

    if "make_rules" not in ns:
        raise AssertionError("Notebook namespace missing required function 'make_rules'")
    fn = ns["make_rules"]
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    first_name = params[0].name.lower() if params else ""
    if "freq" in first_name or "df" in first_name:
        rows = [{"support": float(sup), "itemsets": fs} for fs, sup in freq_itemsets.items()]
        adapted_freq: Any = pd.DataFrame(rows, columns=["support", "itemsets"])
    else:
        adapted_freq = freq_itemsets

    kwargs: dict[str, Any] = {}
    positional: list[Any] = [adapted_freq]
    for p in params[1:]:
        name = p.name.lower()
        if "conf" in name or "thresh" in name:
            kwargs[p.name] = min_confidence
        elif "trx" in name or "n_" in name or "total" in name:
            if n_trx is not None:
                kwargs[p.name] = n_trx
        elif p.default is inspect.Parameter.empty and len(positional) == 1:
            positional.append(min_confidence)
    raw = fn(*positional, **kwargs)
    if hasattr(raw, "to_dict"):
        records = list(raw.to_dict(orient="records"))
    elif isinstance(raw, list):
        records = [dict(r) for r in raw]
    else:
        raise TypeError(f"Unsupported make_rules return type: {type(raw)!r}")

    for rec in records:
        for col in ("antecedents", "consequents"):
            v = rec.get(col)
            if isinstance(v, (frozenset, set, list, tuple)):
                rec[col] = ", ".join(sorted(str(x) for x in v))
    return records


def invoke_measure_memory(
    ns: dict[str, Any],
    fn_to_profile: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Invoke measure_memory from notebook namespace adapting to (fn, *args) or (callable)."""
    import inspect

    if "measure_memory" not in ns:
        raise AssertionError("Notebook namespace missing required function 'measure_memory'")
    adapted_args = list(args)
    if adapted_args and isinstance(adapted_args[0], list) and (not adapted_args[0] or isinstance(adapted_args[0][0], (set, frozenset))):
        adapted_args[0] = _adapt_baskets_for_fn(fn_to_profile, adapted_args[0])
    mm = ns["measure_memory"]
    sig = inspect.signature(mm)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(params) >= 1 + len(adapted_args):
        return mm(fn_to_profile, *adapted_args, **kwargs)
    return mm(lambda: fn_to_profile(*adapted_args, **kwargs))


class BlockForbiddenImports:
    """Context manager blocking forbidden external data mining imports via sys.meta_path."""

    def __init__(self, blocked: tuple[str, ...] = FORBIDDEN_MINING_LIBS) -> None:
        self.blocked = blocked

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        top = fullname.split(".")[0].lower()
        if top in self.blocked:
            raise ImportError(f"Blocked forbidden mining library import: {fullname}")
        return None

    def __enter__(self) -> BlockForbiddenImports:
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self in sys.meta_path:
            sys.meta_path.remove(self)

