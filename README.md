# Analisis Pola Pembelian Toko Roti: Apriori, FP-Growth, dan ECLAT

Projek Data Mining, Prodi Informatika, Fakultas Teknologi Informasi dan Sains Data, Universitas Sebelas Maret (2026).

Repositori ini berisi analisis *market basket* pada data transaksi sebuah toko roti dan kafe. Tiga algoritma pencarian *frequent itemset*, yaitu **Apriori**, **FP-Growth**, dan **ECLAT**, diimplementasikan **dari nol (from scratch)** tanpa pustaka *mining* seperti `mlxtend`, lalu dibandingkan pada data dan parameter yang sama. Aturan asosiasi yang dihasilkan diterjemahkan menjadi rekomendasi bundling dan disajikan dalam dashboard web.

## Ringkasan Hasil

| Aspek | Hasil |
|---|---|
| Data mentah | 20.507 baris, 9.465 transaksi, 94 item unik (30 Okt 2016 – 9 Apr 2017) |
| Setelah praproses | 5.495 transaksi (minimal 2 item) × 81 item |
| Algoritma | Apriori, FP-Growth, ECLAT: *frequent itemset* identik pada semua parameter |
| Tercepat | ECLAT di seluruh nilai `min_support` (sekitar 13–64× lebih cepat dari Apriori) |
| Parameter utama | `min_support` = 0,005 dan `min_confidence` = 0,2 → 113 aturan (33 ber-*lift* > 1) |
| Aturan terkuat | `{Coke} → {Sandwich}` (support 0,89%, confidence 36,0%, lift 3,23) |

Temuan penting: aturan ber-*confidence* tertinggi seluruhnya mengarah ke **Coffee** tetapi ber-*lift* rendah (1,04–1,38) karena Coffee memang dibeli pada sebagian besar transaksi. Karena itu rekomendasi disusun berdasarkan ***lift***, bukan *confidence*.

### Perbandingan Waktu Eksekusi (rata-rata 5 pengulangan, detik)

| min_support | Frequent itemset | Apriori | FP-Growth | ECLAT |
|:--:|:--:|:--:|:--:|:--:|
| 0,001 | 763 | 0,29517 | 0,03117 | 0,00465 |
| 0,002 | 430 | 0,20093 | 0,03253 | 0,00365 |
| 0,003 | 283 | 0,13124 | 0,02926 | 0,00343 |
| 0,005 | 179 | 0,10006 | 0,03005 | 0,00324 |
| 0,010 | 99 | 0,07231 | 0,03028 | 0,00456 |
| 0,020 | 48 | 0,04146 | 0,02876 | 0,00229 |
| 0,050 | 24 | 0,02747 | 0,02749 | 0,00208 |

> Seluruh algoritma ditulis dalam Python murni dan diuji pada satu mesin dengan data berukuran kecil. Urutan kecepatan ini tidak otomatis berlaku pada implementasi terotimasi di pustaka lain atau pada data yang jauh lebih besar.

### Contoh Kandidat Bundling (berdasarkan lift)

| Pasangan | Support | Confidence | Lift |
|---|:--:|:--:|:--:|
| Coke + Sandwich | 0,89% | 36,0% | 3,23 |
| Mineral water + Sandwich | 0,56% | 26,7% | 2,40 |
| Sandwich + Truffles | 0,66% | 20,6% | 1,84 |
| Cake + Jammie dodgers | 0,53% | 24,6% | 1,53 |
| Soup + Tea | 1,57% | 30,1% | 1,44 |
| Cake + Hot chocolate | 1,97% | 22,4% | 1,39 |

## Struktur Repositori

```
.
├── analisis_toko_roti_apriori_fpgrowth_eclat.ipynb   # Notebook utama (praproses, EDA, 3 algoritma, evaluasi, ekspor)
├── bread_basket.csv                                  # Dataset mentah
├── basket_onehot.csv                                 # Matriks transaksi one-hot (5.495 × 81)
├── association_rules.csv                             # 200 aturan asosiasi untuk dashboard
├── DESIGN.md                                         # Catatan desain dashboard
└── dashboard/
    ├── index.html
    ├── style.css
    ├── app.js
    └── data.js                                       # Aturan hasil mining (dibaca dashboard)
```

## Cara Menjalankan

### 1. Notebook analisis

```bash
git clone <URL-REPOSITORI-INI>
cd <NAMA-FOLDER>

pip install pandas numpy matplotlib seaborn jupyter
jupyter notebook analisis_toko_roti_apriori_fpgrowth_eclat.ipynb
```

Jalankan seluruh sel secara berurutan (*Run All*). Notebook membaca `bread_basket.csv` dan menghasilkan matriks one-hot, aturan asosiasi, tabel perbandingan waktu, serta berkas ekspor untuk dashboard.

### 2. Dashboard

Dashboard berjalan di peramban tanpa server dan tanpa menjalankan ulang *mining*. Cukup buka `dashboard/index.html` dengan klik dua kali.

Fitur dashboard:

- **Simulasi kasir**: etalase menu berkategori dan slip pesanan yang menampilkan saran produk tambahan berdasarkan isi keranjang.
- **Paket bundling**: daftar kandidat bundling berdasarkan lift.
- **Aturan asosiasi**: tabel aturan yang dapat dijelajahi.
- **Benchmark algoritma**: perbandingan waktu eksekusi Apriori, FP-Growth, dan ECLAT.

Logika rekomendasi memakai suatu aturan jika seluruh *antecedent* ada di keranjang dan *consequent* belum ada, dengan syarat lift ≥ 1, lalu mengurutkan menurut lift dan confidence. Untuk dashboard, aturan dibangkitkan dengan `min_support` 0,005 dan `min_confidence` 0,1 (200 aturan).

## Metodologi Singkat

1. **Praproses**: normalisasi nama item, pembuangan 12 item non-produk (mis. *Adjustment*, *Gift voucher*, merchandise), penghapusan 1.620 duplikat dalam transaksi, pembuangan 3.928 transaksi satu item dari proses *mining* (tetap dipakai pada EDA), lalu *one-hot encoding*.
2. **EDA**: item terlaris, ukuran keranjang, pola transaksi per jam, hari, dan periode hari.
3. **Pemodelan**: Apriori, FP-Growth, dan ECLAT *from scratch* pada 7 nilai `min_support` (0,001–0,05) dan 4 nilai `min_confidence` (0,2–0,7), yaitu 28 kombinasi. Waktu eksekusi adalah rata-rata 5 pengulangan setelah 1 kali pemanasan.
4. **Evaluasi**: uji kesamaan hasil antaralgoritma, perbandingan waktu, jumlah *frequent itemset* dan aturan, serta analisis aturan berdasarkan support, confidence, dan lift.
5. **Deployment**: ekspor aturan ke CSV dan JavaScript untuk dashboard.

## Dataset

*The Bread Basket*, data transaksi sebuah toko roti/kafe di Edinburgh, tersedia di Kaggle: <https://www.kaggle.com/mittalvasu95/the-bread-basket>.

Kolom: `Transaction`, `Item`, `date_time`, `period_day`, `weekday_weekend`.

## Keterbatasan

- Data hanya dari satu toko selama sekitar lima bulan, sehingga hasil belum tentu berlaku untuk toko atau periode lain.
- Dataset tidak memuat kuantitas maupun harga, sehingga aturan tidak dapat dikaitkan dengan margin keuntungan.
- Aturan ber-lift tinggi didukung puluhan transaksi saja (mis. Coke → Sandwich sekitar 49 transaksi), sehingga perlu divalidasi dengan data tambahan.
- Aturan asosiasi menunjukkan keterkaitan pembelian, bukan sebab-akibat. Dampak bundling terhadap omzet perlu diuji melalui uji coba terkontrol (A/B test).
- Daftar item non-produk ditentukan secara manual dan dapat memengaruhi hasil bila dipilih berbeda.

## Laporan

Laporan lengkap projek ini (Bab I–V, daftar pustaka) tersedia di:

- Overleaf: `<tempel tautan proyek Overleaf>`
- Google Docs: `<tempel tautan Google Docs>`

## Tim

| Nama | NIM |
|---|---|
| `Faris Syahrul Muhammad` | `L0124053` |
| `Ihsan Restu Adi` | `L0124058` |
| `Raditya Adi Pradana` | `L0124070` |
| `Resyad Agung Wicaksono` | `L0124072` |
| `Syaikhasril Maulana Firdaus` | `L0124077` |


## Referensi Utama

- Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules in large databases. *VLDB*, 487–499.
- Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. *ACM SIGMOD Record, 29*(2), 1–12.
- Zaki, M. J. (2000). Scalable algorithms for association mining. *IEEE TKDE, 12*(3), 372–390.
- Brin, S., Motwani, R., Ullman, J. D., & Tsur, S. (1997). Dynamic itemset counting and implication rules for market basket data. *ACM SIGMOD Record, 26*(2), 255–264.

## Lisensi

`<Tentukan lisensi, mis. MIT>`. Dataset mengikuti ketentuan lisensi dari sumber aslinya di Kaggle.
