(() => {
  let rules = [];
  let allItems = [];
  let benchmarkData = [];
  let benchmarkMeta = null;
  let benchmarkSource = "";
  let activeCategory = "all";
  const cart = new Set();

  // Pemetaan kategori etalase toko roti
  const CATEGORY_MAP = {
    drink: new Set(["Coffee", "Tea", "Hot chocolate", "Juice", "Coke", "Mineral water", "Smoothies"]),
    bread: new Set(["Bread", "Pastry", "Medialuna", "Baguette", "Toast", "Scandinavian", "Farm house", "Scone", "Muffin"]),
    sweet: new Set(["Cake", "Cookies", "Brownie", "Alfajores", "Truffles", "Fudge", "Jammie dodgers", "Bakewell", "Tiffin", "Vegan mincepie", "Jam"]),
    savory: new Set(["Sandwich", "Soup", "Salad", "Spanish brunch", "Frittata", "Chicken stew", "Tartine", "Hearty & seasonal", "Extra salami or feta", "The nomad", "Keeping it local"]),
  };

  const CATEGORY_LABEL = {
    drink: "Kopi & Minuman",
    bread: "Roti & Pastry",
    sweet: "Kue & Manis",
    savory: "Makanan Gurih",
    other: "Menu Lain",
  };

  function getCategory(item) {
    for (const [key, set] of Object.entries(CATEGORY_MAP)) {
      if (set.has(item)) return key;
    }
    return "other";
  }

  function showStatus(message, type = "") {
    const el = document.getElementById("statusBanner");
    el.textContent = message;
    el.className = "status-banner" + (type ? ` is-${type}` : "");
    el.hidden = false;
  }

  function clearStatus() {
    const el = document.getElementById("statusBanner");
    el.hidden = true;
    el.textContent = "";
  }

  function splitCSVLine(line) {
    const result = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else if (inQuotes || cur === "") {
          inQuotes = !inQuotes;
        } else {
          cur += ch;
        }
      } else if (ch === "," && !inQuotes) {
        result.push(cur);
        cur = "";
      } else {
        cur += ch;
      }
    }
    result.push(cur);
    return result;
  }

  function parseCSV(text) {
    const lines = text.trim().split(/\r?\n/);
    if (lines.length < 2) return [];
    const headers = splitCSVLine(lines[0]).map((h) => h.trim());
    const required = ["antecedents", "consequents", "support", "confidence", "lift"];
    if (!required.every((col) => headers.includes(col))) {
      return null;
    }

    const out = [];
    for (let i = 1; i < lines.length; i++) {
      if (!lines[i].trim()) continue;
      const cols = splitCSVLine(lines[i]);
      const row = {};
      headers.forEach((h, idx) => {
        row[h] = (cols[idx] || "").trim();
      });
      const support = parseFloat(row.support);
      const confidence = parseFloat(row.confidence);
      const lift = parseFloat(row.lift);
      if (
        row.antecedents &&
        row.consequents &&
        Number.isFinite(support) &&
        Number.isFinite(confidence) &&
        Number.isFinite(lift)
      ) {
        out.push({
          antecedents: row.antecedents,
          consequents: row.consequents,
          support,
          confidence,
          lift,
        });
      }
    }
    return out;
  }

  function parseBenchmarkCSV(text) {
    const lines = text.trim().split(/\r?\n/);
    if (lines.length < 2) return [];
    const headers = splitCSVLine(lines[0]).map((h) => h.trim());
    const required = ["min_support", "itemsets", "apriori", "fpgrowth", "eclat"];
    if (!required.every((col) => headers.includes(col))) {
      return null;
    }

    const out = [];
    for (let i = 1; i < lines.length; i++) {
      if (!lines[i].trim()) continue;
      const cols = splitCSVLine(lines[i]);
      const row = {};
      headers.forEach((h, idx) => {
        row[h] = (cols[idx] || "").trim();
      });
      const min_support = parseFloat(row.min_support);
      const itemsets = parseInt(row.itemsets, 10);
      const apriori = parseFloat(row.apriori);
      const fpgrowth = parseFloat(row.fpgrowth);
      const eclat = parseFloat(row.eclat);
      if (
        Number.isFinite(min_support) &&
        Number.isFinite(itemsets) &&
        Number.isFinite(apriori) &&
        Number.isFinite(fpgrowth) &&
        Number.isFinite(eclat)
      ) {
        out.push({ min_support, itemsets, apriori, fpgrowth, eclat });
      }
    }
    return out;
  }

  // Split on ", " outside double quotes; items containing commas must be inner-quoted per RFC 4180.
  function parseItemSet(str) {
    const raw = String(str || "");
    const items = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < raw.length; i++) {
      const ch = raw[i];
      if (ch === '"') {
        if (inQuotes && raw[i + 1] === '"') {
          cur += '"';
          i++;
        } else if (inQuotes || cur.trim() === "") {
          if (!inQuotes) cur = "";
          inQuotes = !inQuotes;
        } else {
          cur += ch;
        }
      } else if (ch === "," && !inQuotes) {
        const trimmed = cur.trim();
        if (trimmed) items.push(trimmed);
        cur = "";
      } else {
        cur += ch;
      }
    }
    const last = cur.trim();
    if (last) items.push(last);
    return items;
  }

  function escapeHTML(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Samakan logika recommend() dengan fungsi rekomendasi di notebook.
  function recommend(itemsInCart, topK = 5, minLift = 1.0) {
    const cartSet = new Set(itemsInCart);
    if (cartSet.size === 0) return [];

    const candidates = [];
    for (const r of rules) {
      const ante = parseItemSet(r.antecedents);
      const cons = parseItemSet(r.consequents);
      const anteInCart = ante.every((item) => cartSet.has(item));
      const consAllInCart = cons.every((item) => cartSet.has(item));

      if (anteInCart && !consAllInCart && r.lift >= minLift) {
        const recItems = cons.filter((item) => !cartSet.has(item)).sort();
        candidates.push({
          rekomendasi: recItems.join(", "),
          items: recItems,
          karena: r.antecedents,
          confidence: r.confidence,
          support: r.support,
          lift: r.lift,
        });
      }
    }

    candidates.sort((a, b) => b.lift - a.lift || b.confidence - a.confidence);

    const seen = new Set();
    const dedup = [];
    for (const c of candidates) {
      if (!seen.has(c.rekomendasi)) {
        seen.add(c.rekomendasi);
        dedup.push(c);
        if (dedup.length >= topK) break;
      }
    }
    return dedup;
  }

  function computeBundling(limit = 10) {
    const pairs = [];
    for (const r of rules) {
      const ante = parseItemSet(r.antecedents);
      const cons = parseItemSet(r.consequents);
      if (
        ante.length === 1 &&
        cons.length === 1 &&
        ante[0] !== cons[0] &&
        r.lift > 1.0 &&
        r.confidence >= 0.2
      ) {
        pairs.push({
          anteItem: ante[0],
          consItem: cons[0],
          support: r.support,
          confidence: r.confidence,
          lift: r.lift,
        });
      }
    }

    pairs.sort(
      (a, b) =>
        b.lift - a.lift ||
        b.confidence - a.confidence ||
        b.support - a.support ||
        a.anteItem.localeCompare(b.anteItem) ||
        a.consItem.localeCompare(b.consItem)
    );

    const seen = new Set();
    const out = [];
    for (const p of pairs) {
      const sorted = [p.anteItem, p.consItem].sort();
      const key = sorted.join(" + ");
      if (!seen.has(key)) {
        seen.add(key);
        out.push({
          pair: key,
          items: sorted,
          triggerItem: p.anteItem,
          support: p.support,
          confidence: p.confidence,
          lift: p.lift,
        });
        if (out.length >= limit) break;
      }
    }
    return out;
  }

  function updateFilterRanges(isCustom) {
    const filterConfEl = document.getElementById("filterConf");
    const filterLiftEl = document.getElementById("filterLift");
    const recMinLiftEl = document.getElementById("recMinLift");

    if (rules.length === 0) {
      filterConfEl.min = "0.00";
      filterConfEl.max = "1.00";
      filterConfEl.value = "0.00";
      filterLiftEl.min = "0.0";
      filterLiftEl.max = "5.0";
      filterLiftEl.value = "0.0";
      recMinLiftEl.min = "0";
      recMinLiftEl.max = "5";
      recMinLiftEl.value = "1.0";
      return;
    }

    let minConf = Infinity;
    let maxConf = -Infinity;
    let minLift = Infinity;
    let maxLift = -Infinity;
    for (const r of rules) {
      if (Number.isFinite(r.confidence)) {
        if (r.confidence < minConf) minConf = r.confidence;
        if (r.confidence > maxConf) maxConf = r.confidence;
      }
      if (Number.isFinite(r.lift)) {
        if (r.lift < minLift) minLift = r.lift;
        if (r.lift > maxLift) maxLift = r.lift;
      }
    }

    // Step-aligned bounds ensure (max - min) / step stays an integer so sliders reach max cleanly.
    const confMin = Math.max(0, Math.min(0.1, Math.floor(minConf * 20) / 20));
    const confMax = Math.min(1, Math.max(confMin + 0.05, Math.ceil(maxConf * 20) / 20));
    filterConfEl.min = confMin.toFixed(2);
    filterConfEl.max = confMax.toFixed(2);

    if (isCustom) {
      filterConfEl.value = confMin.toFixed(2);
    } else {
      const curConf = parseFloat(filterConfEl.value);
      const clampedConf = Number.isNaN(curConf)
        ? confMin
        : Math.min(confMax, Math.max(confMin, curConf));
      filterConfEl.value = clampedConf.toFixed(2);
    }

    const liftMin = Math.min(0, Math.floor(minLift * 10) / 10);
    const liftMax = Math.max(liftMin + 0.5, Math.ceil(maxLift * 10) / 10);
    filterLiftEl.min = liftMin.toFixed(1);
    filterLiftEl.max = liftMax.toFixed(1);

    if (isCustom) {
      const nextLift = maxLift < 1.0 ? liftMin : Math.min(liftMax, 1.0);
      filterLiftEl.value = nextLift.toFixed(1);
    } else {
      const curLift = parseFloat(filterLiftEl.value);
      let nextLift = Number.isNaN(curLift) ? 1.0 : Math.min(liftMax, Math.max(liftMin, curLift));
      if (maxLift < 1.0 && nextLift > maxLift) nextLift = liftMin;
      filterLiftEl.value = nextLift.toFixed(1);
    }

    const recMax = Math.max(5, Math.ceil(maxLift * 10) / 10);
    recMinLiftEl.max = String(recMax);
    if (isCustom) {
      recMinLiftEl.value = maxLift < 1.0 ? "0.0" : "1.0";
    } else {
      const curRec = parseFloat(recMinLiftEl.value);
      if (Number.isNaN(curRec) || curRec > recMax) {
        recMinLiftEl.value = maxLift < 1.0 ? "0.0" : "1.0";
      }
    }
  }

  function loadRules(data, sourceLabel, options = {}) {
    const isCustom = Boolean(options.isCustom);
    rules = data.slice().sort((a, b) => b.lift - a.lift);

    const itemSet = new Set();
    for (const r of rules) {
      parseItemSet(r.antecedents).forEach((i) => itemSet.add(i));
      parseItemSet(r.consequents).forEach((i) => itemSet.add(i));
    }
    allItems = Array.from(itemSet).sort();

    const positiveCount = rules.filter((r) => r.lift > 1).length;
    const top = rules[0];

    document.getElementById("kpiTotal").textContent = rules.length;
    document.getElementById("kpiSource").textContent = sourceLabel;
    document.getElementById("kpiPositive").textContent = positiveCount;
    document.getElementById("kpiItems").textContent = allItems.length;
    document.getElementById("kpiMaxLift").textContent = top ? `${top.lift.toFixed(2)}×` : "-";
    document.getElementById("kpiTopRule").textContent = top
      ? `${top.antecedents} -> ${top.consequents}`
      : "Belum ada aturan";

    updateFilterRanges(isCustom);

    const presetBar = document.querySelector(".preset-bar");
    let visiblePresets = 0;
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      const items = btn.dataset.preset.split(",").map((s) => s.trim()).filter(Boolean);
      const ok = items.length > 0 && items.every((item) => itemSet.has(item));
      btn.hidden = !ok;
      if (ok) visiblePresets++;
    });
    if (presetBar) presetBar.hidden = visiblePresets === 0;

    const categoryBar = document.getElementById("categoryBar");
    let visibleSpecificCats = 0;
    document.querySelectorAll(".cat-btn").forEach((btn) => {
      const cat = btn.dataset.cat;
      if (cat === "all") {
        btn.hidden = false;
        return;
      }
      const hasItems = allItems.some((item) => getCategory(item) === cat);
      btn.hidden = !hasItems;
      if (hasItems) visibleSpecificCats++;
    });
    if (categoryBar) categoryBar.hidden = visibleSpecificCats === 0;
    if (activeCategory !== "all" && !allItems.some((item) => getCategory(item) === activeCategory)) {
      activeCategory = "all";
    }
    updateCategoryButtons();

    const fmtDec = (val, digits) => Number(val).toFixed(digits).replace(".", ",");
    const rulesMeta = window.EMBEDDED_RULES_META || null;
    const benchMeta = window.EMBEDDED_BENCHMARK_META || null;
    const rulesSubtitle = document.getElementById("rulesSubtitle");
    const footerMeta = document.getElementById("footerMeta");

    if (rules.length === 0) {
      rulesSubtitle.textContent = `Tidak ada aturan yang dimuat dari ${sourceLabel}.`;
    } else {
      let obsMinSupp = Infinity;
      let obsMinConf = Infinity;
      for (const r of rules) {
        if (Number.isFinite(r.support) && r.support < obsMinSupp) obsMinSupp = r.support;
        if (Number.isFinite(r.confidence) && r.confidence < obsMinConf) obsMinConf = r.confidence;
      }
      const minSupp = isCustom ? obsMinSupp : (rulesMeta?.min_support ?? obsMinSupp);
      const minConf = isCustom ? obsMinConf : (rulesMeta?.min_confidence ?? obsMinConf);
      const scopeLabel = isCustom ? sourceLabel : "hasil mining toko roti";
      rulesSubtitle.textContent =
        `Seluruh aturan dari ${scopeLabel} (support \u2265 ${fmtDec(minSupp, 3)} dan confidence \u2265 ${fmtDec(minConf, 2)}).`;
    }

    if (isCustom) {
      footerMeta.textContent =
        `Dataset kustom (${sourceLabel}) \u00b7 ${rules.length.toLocaleString("id-ID")} aturan`;
    } else {
      const nMulti = rulesMeta?.n_transactions_multi ?? benchMeta?.n_transactions ?? 5495;
      footerMeta.textContent =
        `Bread Basket Bakery \u00b7 ${Number(nMulti).toLocaleString("id-ID")} transaksi multi-item`;
    }

    document.getElementById("itemSearch").placeholder = isCustom
      ? "Ketik nama item yang dicari"
      : "Ketik nama menu, mis. Sandwich atau Cake";
    document.getElementById("ruleSearch").placeholder = isCustom
      ? "Ketik nama item (membeli atau rekomendasi)"
      : "Ketik nama menu, mis. Tea atau Cookies";

    syncCartViews();
    renderBundling();
    renderRulesTable();
  }

  function renderItemPicker() {
    const query = document.getElementById("itemSearch").value.trim().toLowerCase();
    const picker = document.getElementById("itemPicker");
    picker.innerHTML = "";

    const filtered = allItems.filter((item) => {
      if (activeCategory !== "all" && getCategory(item) !== activeCategory) return false;
      if (query && !item.toLowerCase().includes(query)) return false;
      return true;
    });

    if (filtered.length === 0) {
      picker.innerHTML = '<span class="muted">Tidak ada menu yang cocok.</span>';
      return;
    }

    for (const item of filtered) {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSelected = cart.has(item);
      const catKey = getCategory(item);
      btn.className = "item-btn" + (isSelected ? " selected" : "");
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.innerHTML = `
        <span>${escapeHTML(item)}</span>
        <span class="item-btn-cat">${CATEGORY_LABEL[catKey]}</span>`;
      btn.addEventListener("click", () => {
        if (cart.has(item)) cart.delete(item);
        else cart.add(item);
        syncCartViews();
      });
      picker.appendChild(btn);
    }
  }

  function renderCart() {
    const box = document.getElementById("cartBox");
    document.getElementById("cartCount").textContent = `${cart.size} item`;
    box.innerHTML = "";
    if (cart.size === 0) {
      box.innerHTML = '<span class="muted">Belum ada menu dipilih.</span>';
      return;
    }
    for (const item of cart) {
      const tag = document.createElement("span");
      tag.className = "cart-tag";

      const label = document.createElement("span");
      label.className = "cart-tag-label";
      label.textContent = item;

      const rm = document.createElement("button");
      rm.type = "button";
      rm.setAttribute("aria-label", `Hapus ${item} dari pesanan`);
      rm.textContent = "×";
      rm.addEventListener("click", () => {
        cart.delete(item);
        syncCartViews();
      });

      tag.appendChild(label);
      tag.appendChild(rm);
      box.appendChild(tag);
    }
  }

  function renderRecommendations() {
    const container = document.getElementById("recResults");
    const subline = document.getElementById("recSubline");
    const minLift = parseFloat(document.getElementById("recMinLift").value);
    const safeMinLift = Number.isNaN(minLift) ? 1.0 : minLift;
    const topK = Math.max(1, parseInt(document.getElementById("recTopK").value, 10) || 5);

    if (cart.size === 0) {
      subline.textContent = "Menunggu pilihan pesanan";
      container.innerHTML = `
        <div class="empty-block">
          <p class="empty-title">Slip rekomendasi siap digunakan</p>
          <p class="muted">Pilih menu dari etalase di sebelah kiri untuk melihat produk pendamping dengan nilai lift tertinggi.</p>
        </div>`;
      return;
    }

    const recs = recommend(Array.from(cart), topK, safeMinLift);
    subline.textContent = `${recs.length} saran pendamping untuk pesanan ini`;

    if (recs.length === 0) {
      const hasBakeryPopular = allItems.includes("Coffee") || allItems.includes("Bread");
      const emptyHint = hasBakeryPopular
        ? "Menu yang sangat populer (seperti Coffee atau Bread) jarang memiliki asosiasi positif sebagai pesanan tunggal. Tambahkan menu lain atau turunkan batas Min. lift."
        : "Item yang sering muncul secara individual jarang memiliki asosiasi positif sebagai pesanan tunggal. Tambahkan item lain atau turunkan batas Min. lift.";
      container.innerHTML = `
        <div class="empty-block">
          <p class="empty-title">Tidak ada saran dengan lift &ge; ${safeMinLift.toFixed(1)}</p>
          <p class="muted">${emptyHint}</p>
        </div>`;
      return;
    }

    container.innerHTML = "";
    for (const r of recs) {
      const row = document.createElement("div");
      row.className = "rec-row";

      const pct = Math.min(100, r.confidence * 100);
      const isNegLift = r.lift < 1.0;
      const liftClass = isNegLift ? "tag-lift tag-lift-neg" : "tag-lift";
      const liftTitle = isNegLift
        ? "Asosiasi negatif (lift di bawah 1)"
        : "Asosiasi positif (lift minimal 1)";
      const liftBadgeText = isNegLift
        ? `${r.lift.toFixed(2)}\u00d7 lift (negatif)`
        : `${r.lift.toFixed(2)}\u00d7 lift`;

      row.innerHTML = `
        <div class="rec-row-top">
          <span class="rec-title">${escapeHTML(r.rekomendasi)}</span>
          <div class="rec-actions">
            <span class="${liftClass}" title="${liftTitle}">${liftBadgeText}</span>
            <button class="btn-add-rec" type="button">+ Tambah</button>
          </div>
        </div>
        <div class="rec-meta">
          <span>Pasangan dari: ${escapeHTML(r.karena)}</span>
          <span class="mono">Conf ${pct.toFixed(1)}% · Supp ${(r.support * 100).toFixed(2)}%</span>
        </div>
        <div class="meter" aria-hidden="true">
          <div class="meter-fill" style="width: ${pct.toFixed(1)}%"></div>
        </div>`;

      row.querySelector(".btn-add-rec").addEventListener("click", () => {
        r.items.forEach((item) => cart.add(item));
        syncCartViews();
      });

      container.appendChild(row);
    }
  }

  function syncCartViews() {
    renderItemPicker();
    renderCart();
    renderRecommendations();
  }

  function renderBundling() {
    const list = document.getElementById("bundlingList");
    const bundles = computeBundling(10);
    list.innerHTML = "";

    if (bundles.length === 0) {
      list.innerHTML = '<p class="muted">Tidak ada kandidat bundling 1-ke-1 dengan lift &gt; 1 dan confidence &ge; 20%.</p>';
      return;
    }

    bundles.forEach((b, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "bundle-row";
      btn.innerHTML = `
        <span class="bundle-rank">${String(idx + 1).padStart(2, "0")}</span>
        <div class="bundle-main">
          <div class="bundle-pair">${escapeHTML(b.pair)}</div>
          <div class="bundle-stats mono">
            <span>Conf ${(b.confidence * 100).toFixed(1)}%</span>
            <span>Supp ${(b.support * 100).toFixed(2)}%</span>
          </div>
        </div>
        <span class="tag-lift">${b.lift.toFixed(2)}×</span>`;

      btn.addEventListener("click", () => {
        cart.clear();
        cart.add(b.triggerItem);
        const recMinLiftEl = document.getElementById("recMinLift");
        const curMinLift = parseFloat(recMinLiftEl.value);
        if (Number.isNaN(curMinLift) || curMinLift > b.lift) {
          recMinLiftEl.value = "1.0";
        }
        activeCategory = "all";
        updateCategoryButtons();
        syncCartViews();
        activateTab("recommender");
      });

      list.appendChild(btn);
    });
  }

  function renderRulesTable() {
    const q = document.getElementById("ruleSearch").value.trim().toLowerCase();
    const minConf = parseFloat(document.getElementById("filterConf").value);
    const minLift = parseFloat(document.getElementById("filterLift").value);
    const sortBy = document.getElementById("sortBy").value;

    document.getElementById("valConf").textContent = minConf.toFixed(2);
    document.getElementById("valLift").textContent = minLift.toFixed(2);

    const filtered = rules
      .filter((r) => {
        if (r.confidence < minConf || r.lift < minLift) return false;
        if (!q) return true;
        return (
          r.antecedents.toLowerCase().includes(q) ||
          r.consequents.toLowerCase().includes(q)
        );
      })
      .sort((a, b) => b[sortBy] - a[sortBy]);

    document.getElementById("rulesCountLabel").textContent = `${filtered.length} / ${rules.length} aturan`;

    const tbody = document.getElementById("rulesTableBody");
    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">Tidak ada aturan yang memenuhi filter.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered
      .map(
        (r) => `
        <tr>
          <td>${escapeHTML(r.antecedents)}</td>
          <td>${escapeHTML(r.consequents)}</td>
          <td class="num">${(r.support * 100).toFixed(2)}%</td>
          <td class="num">${(r.confidence * 100).toFixed(1)}%</td>
          <td class="num"><strong>${r.lift.toFixed(3)}</strong></td>
        </tr>`
      )
      .join("");
  }

  function loadBenchmark(data, meta = null, sourceLabel = "") {
    benchmarkData = data
      .map((row) => ({
        min_support: Number(row.min_support ?? row.ms),
        itemsets: Number(row.itemsets),
        apriori: Number(row.apriori),
        fpgrowth: Number(row.fpgrowth),
        eclat: Number(row.eclat),
      }))
      .filter(
        (row) =>
          Number.isFinite(row.min_support) &&
          Number.isFinite(row.itemsets) &&
          Number.isFinite(row.apriori) &&
          Number.isFinite(row.fpgrowth) &&
          Number.isFinite(row.eclat)
      )
      .sort((a, b) => a.min_support - b.min_support);

    benchmarkMeta = meta;
    benchmarkSource = sourceLabel;
    renderBenchmark();
  }

  function renderBenchmark() {
    const desc = document.getElementById("benchmarkDesc");
    const visual = document.getElementById("benchmarkVisual");
    const tbody = document.getElementById("benchmarkBody");
    const summary = document.getElementById("benchSummary");

    if (benchmarkData.length === 0) {
      desc.textContent = "Data benchmark belum tersedia. Jalankan sel ekspor di notebook atau muat file benchmark_results.csv.";
      visual.innerHTML = '<p class="muted">Belum ada data benchmark untuk ditampilkan.</p>';
      tbody.innerHTML = '<tr><td colspan="6" class="muted">Data benchmark tidak dapat dimuat.</td></tr>';
      summary.innerHTML = "";
      return;
    }

    if (benchmarkMeta) {
      const trxFmt = Number(benchmarkMeta.n_transactions).toLocaleString("id-ID");
      const itemFmt = Number(benchmarkMeta.n_items).toLocaleString("id-ID");
      const identikNote = benchmarkMeta.identical_all
        ? "Frequent itemset dan jumlah aturan ketiga algoritma 100% identik."
        : "Hasil frequent itemset perlu diverifikasi pada notebook.";
      const srcNote = benchmarkSource ? ` (sumber: ${benchmarkSource})` : "";
      desc.textContent = `Implementasi Python murni tanpa library mining, rata-rata ${benchmarkMeta.repeat} kali pengujian pada ${trxFmt} transaksi multi-item × ${itemFmt} produk. ${identikNote}${srcNote}`;
    } else {
      const srcNote = benchmarkSource ? ` dari ${benchmarkSource}` : "";
      desc.textContent = `Hasil pengujian ${benchmarkData.length} variasi nilai min_support${srcNote}.`;
    }

    const maxTime = Math.max(
      ...benchmarkData.flatMap((d) => [d.apriori, d.fpgrowth, d.eclat]),
      1e-9
    );
    const wins = { Apriori: 0, "FP-Growth": 0, ECLAT: 0 };

    visual.innerHTML = benchmarkData.map((row) => {
      const wAp = ((row.apriori / maxTime) * 100).toFixed(1);
      const wFp = ((row.fpgrowth / maxTime) * 100).toFixed(1);
      const wEc = ((row.eclat / maxTime) * 100).toFixed(1);
      return `
        <div class="bench-group">
          <div class="bench-ms">supp ${row.min_support.toFixed(3)}</div>
          <div class="bench-bars">
            <div class="bench-bar-line">
              <div class="bench-track"><div class="bench-fill apriori" style="width:${wAp}%"></div></div>
              <span class="bench-val">${row.apriori.toFixed(4)}s</span>
            </div>
            <div class="bench-bar-line">
              <div class="bench-track"><div class="bench-fill fp" style="width:${wFp}%"></div></div>
              <span class="bench-val">${row.fpgrowth.toFixed(4)}s</span>
            </div>
            <div class="bench-bar-line">
              <div class="bench-track"><div class="bench-fill eclat" style="width:${wEc}%"></div></div>
              <span class="bench-val">${row.eclat.toFixed(4)}s</span>
            </div>
          </div>
        </div>`;
    }).join("");

    tbody.innerHTML = benchmarkData.map((row) => {
      const minVal = Math.min(row.apriori, row.fpgrowth, row.eclat);
      const winner =
        row.eclat === minVal ? "ECLAT" : row.apriori === minVal ? "Apriori" : "FP-Growth";
      wins[winner]++;

      return `
        <tr>
          <td class="num">${row.min_support.toFixed(3)}</td>
          <td class="num">${row.itemsets}</td>
          <td class="num ${winner === "Apriori" ? "best-time" : ""}">${row.apriori.toFixed(5)}</td>
          <td class="num ${winner === "FP-Growth" ? "best-time" : ""}">${row.fpgrowth.toFixed(5)}</td>
          <td class="num ${winner === "ECLAT" ? "best-time" : ""}">${row.eclat.toFixed(5)}</td>
          <td><span class="winner-tag">${winner}</span></td>
        </tr>`;
    }).join("");

    const algoStats = [
      { name: "Apriori", key: "apriori" },
      { name: "FP-Growth", key: "fpgrowth" },
      { name: "ECLAT", key: "eclat" },
    ].map((a) => ({
      ...a,
      wins: wins[a.name],
      avg: benchmarkData.reduce((acc, r) => acc + r[a.key], 0) / benchmarkData.length,
    }));
    algoStats.sort((a, b) => b.wins - a.wins || a.avg - b.avg);

    const [fastest, second, slowest] = algoStats;
    const lowRow = benchmarkData[0];
    const ratioFastest = lowRow[fastest.key] > 0 ? lowRow[slowest.key] / lowRow[fastest.key] : 0;
    const ratioSecond = lowRow[second.key] > 0 ? lowRow[slowest.key] / lowRow[second.key] : 0;

    summary.innerHTML = `
      <strong>Ringkasan eksperimen (from scratch):</strong>
      ${escapeHTML(fastest.name)} tercepat pada <strong>${fastest.wins} dari ${benchmarkData.length}</strong> nilai <code class="mono">min_support</code>
      (rata-rata <code class="mono">${fastest.avg.toFixed(5)}s</code>, hingga ~${ratioFastest.toFixed(1).replace(".", ",")}× lebih cepat dari ${escapeHTML(slowest.name)} pada <code class="mono">min_support=${lowRow.min_support.toFixed(3)}</code>),
      diikuti ${escapeHTML(second.name)} (rata-rata <code class="mono">${second.avg.toFixed(5)}s</code>, ~${ratioSecond.toFixed(1).replace(".", ",")}× lebih cepat dari ${escapeHTML(slowest.name)}),
      sementara ${escapeHTML(slowest.name)} paling lambat (rata-rata <code class="mono">${slowest.avg.toFixed(5)}s</code>).
    `;
  }

  function updateCategoryButtons() {
    document.querySelectorAll(".cat-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.cat === activeCategory);
    });
  }

  document.querySelectorAll(".cat-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeCategory = btn.dataset.cat;
      updateCategoryButtons();
      renderItemPicker();
    });
  });

  // Tab navigation with keyboard support
  const tabButtons = Array.from(document.querySelectorAll(".tab"));

  function activateTab(tabName) {
    tabButtons.forEach((btn) => {
      const isTarget = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isTarget);
      btn.setAttribute("aria-selected", String(isTarget));
      btn.tabIndex = isTarget ? 0 : -1;
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") {
        nextIdx = (idx + 1) % tabButtons.length;
      } else if (e.key === "ArrowLeft") {
        nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      } else if (e.key === "Home") {
        nextIdx = 0;
      } else if (e.key === "End") {
        nextIdx = tabButtons.length - 1;
      }
      if (nextIdx !== null) {
        e.preventDefault();
        tabButtons[nextIdx].focus();
        activateTab(tabButtons[nextIdx].dataset.tab);
      }
    });
  });

  document.getElementById("itemSearch").addEventListener("input", renderItemPicker);
  document.getElementById("recMinLift").addEventListener("input", renderRecommendations);
  document.getElementById("recTopK").addEventListener("input", renderRecommendations);

  document.getElementById("clearCart").addEventListener("click", () => {
    cart.clear();
    syncCartViews();
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      cart.clear();
      btn.dataset.preset.split(",").forEach((item) => {
        if (allItems.includes(item)) cart.add(item);
      });
      syncCartViews();
    });
  });

  ["ruleSearch", "filterConf", "filterLift", "sortBy"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderRulesTable);
    document.getElementById(id).addEventListener("change", renderRulesTable);
  });

  document.querySelector('label[for="csvUpload"]').addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      document.getElementById("csvUpload").click();
    }
  });

  document.getElementById("csvUpload").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    // Reset immediately after capturing the File reference so re-uploading the same filename fires change.
    e.target.value = "";
    const reader = new FileReader();
    reader.onload = () => {
      const parsedRules = parseCSV(reader.result);
      if (parsedRules !== null) {
        if (parsedRules.length === 0) {
          showStatus("File CSV tidak memuat baris aturan yang valid.", "error");
          return;
        }
        cart.clear();
        activeCategory = "all";
        updateCategoryButtons();
        loadRules(parsedRules, file.name, { isCustom: true });
        showStatus(`Berhasil memuat ${parsedRules.length} aturan dari ${file.name}.`, "success");
        return;
      }

      const parsedBench = parseBenchmarkCSV(reader.result);
      if (parsedBench !== null) {
        if (parsedBench.length === 0) {
          showStatus("File CSV tidak memuat baris benchmark yang valid.", "error");
          return;
        }
        loadBenchmark(parsedBench, null, file.name);
        activateTab("benchmark");
        showStatus(`Berhasil memuat ${parsedBench.length} baris benchmark dari ${file.name}.`, "success");
        return;
      }

      showStatus(
        "Format CSV tidak dikenali. Gunakan association_rules.csv (antecedents, consequents, support, confidence, lift) atau benchmark_results.csv (min_support, itemsets, apriori, fpgrowth, eclat).",
        "error"
      );
    };
    reader.onerror = () => {
      showStatus("Gagal membaca file CSV. Silakan coba lagi.", "error");
    };
    reader.readAsText(file);
  });

  // Load exported CSVs over HTTP, or use data.js directly on file:// to avoid CORS errors.
  clearStatus();
  const isFileProtocol = window.location.protocol === "file:";

  if (isFileProtocol && Array.isArray(window.EMBEDDED_RULES)) {
    loadRules(window.EMBEDDED_RULES, "association_rules.csv (lokal)");
  } else {
    fetch("../association_rules.csv")
      .then((res) => {
        if (!res.ok) throw new Error("HTTP error");
        return res.text();
      })
      .then((text) => {
        const parsed = parseCSV(text);
        if (!parsed || parsed.length === 0) throw new Error("Empty CSV");
        loadRules(parsed, "association_rules.csv");
      })
      .catch(() => {
        if (Array.isArray(window.EMBEDDED_RULES)) {
          loadRules(window.EMBEDDED_RULES, "association_rules.csv (lokal)");
        } else {
          showStatus("Data aturan asosiasi tidak dapat dimuat.", "error");
        }
      });
  }

  if (
    isFileProtocol &&
    Array.isArray(window.EMBEDDED_BENCHMARK) &&
    window.EMBEDDED_BENCHMARK.length > 0
  ) {
    loadBenchmark(
      window.EMBEDDED_BENCHMARK,
      window.EMBEDDED_BENCHMARK_META || null,
      "benchmark_results.csv (lokal)"
    );
  } else {
    fetch("../benchmark_results.csv")
      .then((res) => {
        if (!res.ok) throw new Error("HTTP error");
        return res.text();
      })
      .then((text) => {
        const parsed = parseBenchmarkCSV(text);
        if (!parsed || parsed.length === 0) throw new Error("Empty benchmark CSV");
        loadBenchmark(parsed, window.EMBEDDED_BENCHMARK_META || null, "benchmark_results.csv");
      })
      .catch(() => {
        if (Array.isArray(window.EMBEDDED_BENCHMARK) && window.EMBEDDED_BENCHMARK.length > 0) {
          loadBenchmark(
            window.EMBEDDED_BENCHMARK,
            window.EMBEDDED_BENCHMARK_META || null,
            "benchmark_results.csv (lokal)"
          );
        } else {
          renderBenchmark();
        }
      });
  }
})();
