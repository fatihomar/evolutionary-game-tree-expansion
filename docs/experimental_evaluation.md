# EvoSearch AI – Evrimsel Oyun Ağacı Arama Optimizasyonu
## Aşama 9: Deneysel Değerlendirme, Kıyaslamalar ve İstatistiksel Analiz (Experimental Evaluation)

> **Belge Bilgileri**
> - **Proje Adı:** EvoSearch AI – Evolutionary Optimization of Game Tree Search
> - **Oyun Alanı:** Connect Four (6 Satır × 7 Sütun)
> - **Aşama:** Aşama 9 – Deneysel Değerlendirme, Metrikler ve Analiz (**Üye 4 – Mohamad**, Evaluation & Integration Lead)
> - **Temel Git Referansı:** `origin/main` (`c874e3764823acb2bbb855897ffa6c8488a8ed61`), Çalışma Dalı: `mohamad/experimental-evaluation`
> - **Çalışma Ortamı:** Python `3.11.9`, `numpy 2.4.6`, `pandas 3.1.2`, `matplotlib 3.11.2`, `pytest 9.2.0` (Windows, Intel64 8 çekirdek)
> - **Durum:** Tüm bağımsız deneyler, istatistiksel analiz, grafikler ve doğrulama testleri tamamlandı

---

## 1. Kapsam ve Ekip Katkı Sınırları

Bu belge, Connect Four üzerinde Genetik Algoritma (GA) ile optimize edilen hamle sıralama (Move Ordering) ağırlıklarının klasik **Minimax** ve **Fail-Soft Alpha-Beta Pruning** algoritmalarına etkisini bağımsız, tekrarlanabilir ve istatistiksel olarak denetlenen deneylerle değerlendirir.

Projenin katmanlı mimarisine ve dosya sahipliğine kesin biçimde uyulmuştur:

| Ekip Üyesi | Rol ve Modül Sahipliği | Bu Aşamadaki Kullanım Biçimi |
| :--- | :--- | :--- |
| **Üye 1 – Fatih** | `src/game/`, `tests/game/` | Yalnızca genel API (`ConnectFourGame`, `clone`, `make_move`, `get_winner`, `is_draw`) kullanıldı; hiçbir dosya değiştirilmedi. |
| **Üye 2 – Raha** | `src/search/`, `tests/search/` | Yalnızca genel API (`minimax_search`, `alphabeta_search`, `center_first_orderer`, `DEFAULT_WEIGHTS`, `create_weighted_orderer`, `SearchStats`) kullanıldı; hiçbir dosya değiştirilmedi. |
| **Üye 3 – Roula** | `src/ga/`, `tests/ga/`, `scripts/member3_ga/`, `artifacts/member3_ga/` | Dondurulmuş `D2 (seed=101)` ağırlıkları (`load_weights`), veri seti üreteci (`generate_dataset`, `canonical_board_key`) ve `GAConfig`/`run_ga` arayüzleri salt okunur kullanıldı; hiçbir dosya değiştirilmedi. |
| **Üye 4 – Mohamad** | `src/experiments/`, `tests/experiments/`, `tests/integration/`, `results/`, `docs/experimental_evaluation.md` | Bağımsız test konumu üretimi, birleşik deney çalıştırıcısı, çoklu tohum eğitim tekrarı, 10 ms derinlik bütçesi deneyi, 400 maçlık adil turnuva, Bootstrap tabanlı istatistiksel analiz, Türkçe grafikler ve uçtan uca entegrasyon testleri geliştirildi. |

*(Not: Ders rehberinde önerilen 5–10 makalelik kapsamlı literatür taraması ve tüm ekip bölümlerini birleştiren nihai ortak proje raporu ortak ekip sorumluluğudur; bu belgede yalnızca doğrulanmış deneysel değerlendirme ve mevcut proje kaynakları yer almaktadır.)*

---

## 2. Araştırma Sorusu ve Hipotezler

Ders rehberindeki **Project 02 (Evolutionary Game Tree Expansion)** ve **Shared Experimental Framework** ilkeleri doğrultusunda temel araştırma sorumuz şudur:

> **Aynı arama derinliği ve aynı statik yaprak değerlendirme fonksiyonu altında, Genetik Algoritma ile evrimleştirilen 7 özellikli hamle sıralama ağırlıkları Alpha-Beta Pruning algoritmasının daha az düğüm genişletmesini sağlar mı, Minimax karar değerini (`best_score`) tam olarak korur mu ve elde edilen budama kazancı sıralama hesaplama maliyetini (`Heuristic Overhead`) karşılar mı?**

Deneyler önceden sabitlenmiş tarafsız değerlendirme ilkeleriyle yürütülmüştür:
- **H1 (Doğruluk / Search Equivalence):** Tüm Alpha-Beta ve Move Ordering yapılandırmaları, her konum ve derinlikte Minimax ile `%100` aynı `best_score` değerini ve yasal/optimal hamleyi üretmelidir.
- **H2 (Ablasyon – Evrimsel Katkı):** Aynı 7 özelliği kullanan `ga_frozen` (`D2, seed=101`) ile `handcrafted` (`DEFAULT_WEIGHTS`) arasındaki düğüm ve süre farkı, yalnızca evrimsel ağırlık optimizasyonunun net katkısını ölçer; bu farkın pozitif olup olmadığı görgül olarak test edilir, önceden varsayılmaz.
- **H3 (Maliyet-Fayda Dengesi):** 7 özellikli sıralamanın getirdiği budama kazancı, hafif `center_first` sıralamasına kıyasla gerçek duvar saati süresinde (`elapsed_ms`) ve 10 ms derinlik bütçesinde net fayda sağlayıp sağlamadığı ölçülür.
- **H4 (Oyun Gücü):** Eşit sabit derinlikteki turnuvada daha az düğüm genişletmenin daha yüksek kazanma oranı anlamına geldiği varsayılmaz; `ga_frozen`'ın karar kalitesini bozmadan oyun gücünü koruyup korumadığı test edilir.

---

## 3. Deney Tasarımı ve Karşılaştırılan 6 Yapılandırma

Tüm sabit derinlik ve zaman bütçesi deneyleri aynı 60 konum, aynı değerlendirici (`src/search/evaluator.py`) ve aynı donanım üzerinde 6 yapılandırma ile yürütülmüştür:

| # | Kod Adı | Çağrı / Yapılandırma | Bilimsel Rolü |
| :-: | :--- | :--- | :--- |
| **1** | `minimax` | `minimax_search(game.clone(), depth)` | Budamasız temel referans ve `best_score` doğruluk çıpası. |
| **2** | `alphabeta_default` | `alphabeta_search(game.clone(), depth, move_orderer=None)` | Sabit `0..6` sırasında saf Alpha-Beta; **budamanın tek başına etkisini** ayırır. |
| **3** | `random_ordering` | `alphabeta_search` + yerel `random.Random(seed)` ile geçerli hamle kopyasını karıştırma (10 bağımsız tohum: `7001..7010`) | Rastgele hamle sırası kontrolü. *(Not: Rastgele hamle sıralaması, rastgele ağırlık aramasından farklıdır.)* |
| **4** | `center_first` | `alphabeta_search(..., move_orderer=center_first_orderer)` | `README.md` içinde tanımlı hafif statik sıralama (`[3, 2, 4, 1, 5, 0, 6]`); ihmal edilebilir ek yük. |
| **5** | `handcrafted` | `alphabeta_search(..., move_orderer=create_weighted_orderer(DEFAULT_WEIGHTS))` | Aynı 7 yerel özellik ve elle ayarlı ağırlıklar; **GA ablasyonu için birincil karşılaştırma temeli**. |
| **6** | `ga_frozen` | `alphabeta_search(..., move_orderer=create_weighted_orderer(load_weights("artifacts/member3_ga/ga_final_weights.json")))` | Dondurulmuş `D2 (seed=101)` GA modeli (7 ağırlığın dokümante edilen vektörle birebir eşleşmesi doğrulandı; eksik ağırlıkta varsayılana düşülmez). |

Buna ek olarak, GA eğitim stokastikliğini ayrı ölçmek için Aşama 7'de orijinal eğitim/doğrulama verileriyle eğitilen **10 bağımsız GA tohumu (`101..1010`)**, birincil `ga_frozen` ölçümünden tamamen ayrı olarak (`multiseed_ga_eval_v1`) aynı 60 test konumunda değerlendirilmiştir.

---

## 4. Veri Setleri, Veri Sızıntısı Önleme ve Denetim Sınırları

Bağımsız test seti (`results/datasets/test_positions_60.json`) ve kod geliştirme/test amaçlı küçük geliştirme seti (`results/datasets/dev_positions_6.json`), `src/experiments/positions.py` üzerinden `src.ga.generate_dataset` (`generation_policy="mixed"`, `train_size=0`, `val_size=0`) kullanılarak **GA sonuçlarına bakılmadan** önceden sabitlenen tohumlarla dondurulmuştur.

| Veri Seti | Dosya Yolu | Tohum | Boyut & Faz Dağılımı | Oyuncu (`P1/P2`) | Taktik (`Win/Block/Gift`) | Dosya `SHA-256` (ilk 16 hane) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Ana Test Seti** | `results/datasets/test_positions_60.json` | `20260` | `60` (`20 / 20 / 20`) | `30 / 30` | `10 / 13 / 13` | `f9757349ce6288f3` |
| **Geliştirme Seti** | `results/datasets/dev_positions_6.json` | `30300` | `6` (`2 / 2 / 2`) | `3 / 3` | `2 / 4 / 2` | `4d3adcc55f5287e1` |

### Veri Sızıntısı (Data Leakage) Denetimi ve Sınırları
- `canonical_board_key` (yatay ayna `col <-> 6 - col` ve aktif oyuncu `current_player` birlikte) kullanılarak toplam **288** önceki konum anahtarı test seti üretiminden dışlanmıştır:
  - `artifacts/member3_ga/ga_dataset_candidate.json`: `75` anahtar
  - `artifacts/member3_ga/dataset_8d_60_30_45.json`: `135` anahtar
  - `artifacts/member3_ga/demo_logs/demo_default_weights_log.json`: `18` anahtar
  - `artifacts/member3_ga/benchmark_positions_60.json`: Depoda disk üzerinde bulunmadığından, Aşama 8 betiğindeki dokümante tarif (`seed=5000`, `mixed`) ile **yalnızca bellekte** yeniden üretilerek `60` anahtar daha dışlanmıştır (`artifacts/member3_ga/` klasörüne hiçbir dosya yazılmamıştır).
- **Denetim Sınırları:** Diskte bulunmayan `benchmark_positions_60.json` dışlaması aynı Python 3.11.9 ortamındaki bellek içi yeniden üretime dayanır; ayrıca depoya hiç yüklenmemiş harici konumlarla örtüşme denetimi doğal olarak yapılamaz. Tüm konumların hamle yasallığı ve sonlanmamış olduğu (`not is_terminal()`) baştan sona tekrar oynatılarak doğrulanmıştır.

---

## 5. Metrik Tanımları, Tohumlar ve İstatistiksel Yöntem

### 5.1 Arama ve Doğruluk Metrikleri
- **`visited_nodes` / `evaluated_nodes` / `expanded_nodes`:** `src/search/minimax.py` ve `src/search/alphabeta.py` kaynak koduna göre ziyaret edilen her düğüm ya yaprak/uç değerlendirmesine (`evaluated_nodes`) girer ya da çocuklarını genişleten iç düğümdür. Dolayısıyla `expanded_nodes = visited_nodes - evaluated_nodes` ilişkisi kesindir.
- **`cutoffs`:** `alpha >= beta` koşuluyla en az bir kardeş dalın atlandığı **budama olayı sayısıdır**; budanan toplam düğüm sayısını vermez (köke yakın tek bir budama olayı yapraklara yakın çok sayıda budamadan daha fazla düğüm eleyebilir).
- **`elapsed_ms` ve `Heuristic Overhead`:** `SearchStats.elapsed_time` (saniye cinsinden `time.perf_counter()`) `alphabeta_search` içinde sıralamayı zaten kapsar; saniyeden milisaniyeye **yalnızca bir kez** çevrilir. `game.clone()`, ağırlık yükleme, doğruluk kontrolleri ve dosya yazımı zamanlayıcı dışındadır. Sıralama ek yükü (`ordering_overhead_estimate.csv`) ana zamanı etkilememek için ayrı bir tanılama geçişinde ölçülmüş ve **tahmin** olarak etiketlenmiştir.
- **Karşılaştırma Formülleri (her derinlikte aynı 60 eşleştirilmiş konum üzerinde):**
  - $\text{Düğüm Azaltma (\%)} = 100 \times \left(1 - \frac{\sum \text{expanded}_{\text{GA}}}{\sum \text{expanded}_{\text{Ref}}}\right)$
    *(İşaret kuralı — belge genelinde standarttır: **pozitif (`+`) değer GA'nın referansa göre daha az iç düğüm genişlettiğini (iyileşme)**, **negatif (`-`) değer GA'nın daha fazla düğüm genişlettiğini (gerileme)** ifade eder.)*
  - $\text{Hızlanma (Speedup)} = \frac{\sum t_{\text{Ref}}}{\sum t_{\text{GA}}}$ (`< 1.0` olması GA'nın daha yavaş olduğunu gösterir)
  - $\text{Değer Uyumu (\%)} = 100 \times \frac{\text{eşleşen best\_score sayısı}}{\text{beklenen karşılaştırma sayısı}}$ (eksik ve başarısız karşılaştırmalar ayrı raporlanır; `best_move` uyumu ayrı izlenir ve eşitlik durumunda sabit kök perspektifiyle optimallik doğrulanır).
- **Turnuva Metrikleri:** $\text{Win rate} = W/N$ ve $\text{Score rate} = (W + 0.5D)/N$ (`ConnectFourGame.get_winner()` ve `is_draw()` ile GA perspektifinden).

### 5.2 Sabitlenen Tohumlar (Seeds) ve Çalışma Ortamı
- **Test Veri Seti Tohumu:** `20260` | **Geliştirme Veri Seti Tohumu:** `30300`
- **Rastgele Hamle Sıralama Tohumları (`ordering_seed`, 10 adet):** `7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008, 7009, 7010` *(deterministik yöntemlere sentetik tohum atanmaz)*
- **GA Eğitim Tohumları (`training_seed`, 10 adet):** `101, 202, 303, 404, 505, 606, 707, 808, 909, 1010` (`ga_frozen` = `101`)
- **Turnuva Açılış Tohumu:** `9101` (`40` adet 4-ply açılış) | **Bootstrap Tohumu:** `42026` (`5,000` yeniden örnekleme)
- **Zamanlama Protokolü:** Her derinlikte `1` ısınma geçişi + `gc.collect()` ile dönüşümlü dengeli sıralamada `5` zamanlama tekrarı (derinlik bütçesinde `3` tekrar).
- **Kod Bütünlüğü ve Tarihsel `experiments_code_sha256` Kaydı:** Her deney kendi çalıştırıldığı andaki `src/experiments/` ağaç parmak izini (`experiments_code_sha256`) `metadata.json` içine değişmez biçimde kaydeder (`full_fixed_depth_v1` ve `multiseed_ga_eval_v1`: `b3c856da...`, `depth_budget_10ms_v1`: `fd24a25e...`, `tournament_d4_400games_v1`: `c1ec5b51...`, `analysis_report.json`: `3a4c0361...`; `ga_d2_10seeds_v1` bu alan eklenmeden önce tamamlandığı için `null`). Deneyler tamamlandıktan sonra yalnızca sonraki modüllerin eklenmesi ve davranış değiştirmeyen temizlik (kullanılmayan `2` import'un kaldırılması ve `main()` için tek satırlık docstring eklenmesi) nedeniyle güncel `src/experiments/` parmak izi `a349862d...` olmuştur; tarihsel `metadata.json` dosyalarındaki hiçbir parmak izi veya sonuç değiştirilmemiştir.

### 5.3 İstatistiksel Analiz ve Güven Aralıklarının Anlamı
Zamanlama tekrarları asla bağımsız örnek sayılmamıştır; her `(konum, yapılandırma)` için önce **tekrar medyanı** alınmış, ardından bağımsız konumlar (`n = 60`) üzerinde ortalama, örneklem standart sapması (`ddof = 1`) ve **`%95` Bootstrap Güven Aralığı (`95% CI`)** hesaplanmıştır:
- **Konum Kıyaslamaları (`n = 60`):** `early/midgame/late` (`20/20/20`) oranlarını koruyan **katmanlı eşleştirilmiş Bootstrap**. *Ölçtüğü:* Sabit `ga_frozen` modeli için 60 konumluk örneklem belirsizliği. *Ölçmediği:* GA eğitim tohumu varyansı veya `d >= 5` derinliklere genelleme.
- **Turnuva (`n = 40` açılış çifti):** Her açılıştaki `P1` ve `P2` maç çiftini birlikte yeniden örnekleyen **kümeli çift-açılış Bootstrap**. *Ölçtüğü:* Açılış seçimine bağlı skor belirsizliği. *Ölçmediği:* Değer doğruluğu veya zaman bütçeli oyun gücü.
- **Çoklu Tohum GA (`n = 10` eğitim tohumu):** Sabit 60 test konumu üzerinde tohumlar arası ortalama ve `%95` Bootstrap GA. *Ölçtüğü:* GA stokastikliğinden doğan varyans. *Ölçmediği:* Özellik kümesi tasarımı veya konum örnekleme varyansı.

---

## 6. Aşama 8 Referans Bulguları ile Aşama 9 Yeni Ölçümlerinin Ayrımı

Aşama 8 (`docs/genetic_algorithm.md`) içinde aktarılan kıyaslama bulguları, depoda ham CSV/JSON dosyaları bulunmayan ayrı bir veri seti (`benchmark_positions_60.json`, `seed=5000`) ve 5 algoritmalı bir düzenek (bu düzenekte `center_first` yer almıyordu) üzerinde raporlanmıştır. Aşağıdaki tablo aktarılan Aşama 8 sayıları ile **Aşama 9'un yeni, ham dosyalarla doğrulanmış bağımsız ölçümlerini** kesin olarak ayırır:

| Özellik / Ölçüm | Aşama 8 (Aktarılan — `docs/genetic_algorithm.md`) | Aşama 9 (Yeni Bağımsız Ölçüm — `results/`) |
| :--- | :--- | :--- |
| **Test Veri Seti** | `benchmark_positions_60.json` (`seed=5000`, depoda dosya yok) | `results/datasets/test_positions_60.json` (`seed=20260`, 288 anahtar dışlandı) |
| **Karşılaştırılan Yöntemler** | 5 yöntem (`center_first` yok) | **6 yöntem** (`center_first` eklendi) |
| **Ham Dosyalar & Metadata** | Depoda ham CSV/JSON veya nesil geçmişi yok | Tüm ham CSV/JSON + `SHA-256` + `metadata.json` mevcut (`results/`) |
| **`GA vs Handcrafted` (`d=3` / `d=4`)** | `+1.84%` / `+1.07%` (GA Frozen) | **`+0.37%` `[-2.64%, +3.19%]`** / **`+0.55%` `[-2.40%, +3.62%]`** |
| **10-Tohum GA vs Handcrafted (`d=3` / `d=4`)** | `+1.70% ± 0.33%` / `-0.56% ± 1.00%` | **`-0.27% ± 0.45%`** (`2/10`) / **`+0.04% ± 0.43%`** (`4/10`) |
| **Turnuva Boyutu (`d=4`)** | 320 maç (4 rakip) | **400 maç** (5 rakip, `center_first` dahil) |

---

## 7. Aşama 9 Deneysel Sonuçları ve Grafikler

### 7.1 Eğitim Yakınsaması ve Çevrimdışı Eğitim vs. Çevrimiçi Karar Maliyeti
- **Kaynaklar:** `results/training/ga_d2_10seeds_v1/generation_history.csv` (`210` satır), `seed_summaries.csv` (`10` satır), `results/analysis/stage9_analysis_v1/training_convergence_by_generation.csv`.
- **Tekrarlanabilirlik Doğrulaması:** Orijinal `dataset_8d_60_30_45.json` (`60 train / 30 val`, `0 test`) üzerinde `D2 (seed=101)` sıfırdan yeniden eğitildiğinde `artifacts/member3_ga/ga_final_weights.json` ile **`0.0` mutlak farkla (`exact_match = True`)** birebir eşleşmiştir.
- **Yakınsama (10 Bağımsız Tohum, `101..1010`):** Nesil 0'da en iyi uygunluk `-19.1000` (popülasyon ort. `-19.8592`) iken Nesil 20'de en iyi uygunluk **`-18.7783 ± 0.0360`** ve popülasyon ortalaması **`-19.0230 ± 0.0926`** düzeyine ulaşarak tüm popülasyon ortalamasında dahi `DEFAULT_WEIGHTS (-19.1667)` eşiğini aşmıştır. Orijinal doğrulama setinde (`30` konum, `d=3`) 10 tohumun tamamı (`10/10`) iyileşme göstermiştir (`+4.00% ± 0.71%`).
- **Maliyet Ayrımı (Eğitim vs. Çıkarım):**
  - **Çevrimdışı Eğitim Maliyeti (Tek Seferlik):** Bu cihazda tohum başına ortalama **`84.76 ± 5.89` saniye** (medyan `82.50 s`, `seed=101` için `96.34 s`, 10 tohum toplamı `848.17 s`).
  - **Çevrimiçi Arama Maliyeti (Dondurulmuş Ağırlıklarla Hamle Başına):** Yeniden eğitim olmaksızın, dondurulmuş 7 ağırlık kullanılarak yapılan tam Alpha-Beta araması (sıralama dâhil) konum başına ortalama **`3.22 ms`** (`d=3`) ve **`6.71 ms`** (`d=4`) sürmüştür *(bu süreler JSON ağırlık dosyasını diskten yükleme maliyeti değil, dondurulmuş ağırlıklarla arama yürütme süresidir; ağırlıklar başlangıçta bir kez zamanlayıcı dışında yüklenir).*

![GA Eğitim Yakınsaması](../results/analysis/stage9_analysis_v1/plots/fig5_ga_training_convergence.png)

*Şekil 5 — Kaynak: `results/analysis/stage9_analysis_v1/training_convergence_by_generation.csv` (`ga_d2_10seeds_v1`, 10 tohum × 21 nesil).*

---

### 7.2 Sabit Derinlik Kıyaslaması (`d = 3` ve `d = 4`, 60 Bağımsız Test Konumu)
- **Kaynaklar:** `results/runs/full_fixed_depth_v1/raw_runs.csv` (`9,000` satır), `correctness_checks.csv` (`1,800` satır), `ordering_overhead_estimate.csv` (`30` satır), `results/analysis/stage9_analysis_v1/summary_by_algorithm_depth.csv`, `ga_paired_comparisons_by_depth.csv`.
- **Doğruluk Denetimi:** Tüm 6 yöntemde `1,800 / 1,800` karşılaştırmada **`%100.0` Minimax değer uyumu** (`0` eksik, `0` başarısız) ve **`%100.0` yasal/optimal hamle** doğrulanmıştır (`1,584 / 1,800` birebir aynı `best_move`, kalan `216` durum doğrulanmış optimal eşitlik bozmadır).

| Derinlik | Yöntem | `Expanded` Ort. ± SS (`%95 GA`) | `Visited` Ort. | `Evaluated` Ort. | `Cutoffs` Ort. | Süre Ort. ± SS (`ms`, `%95 GA`) | Sıralama Ek Yükü *(Tahmin)* |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3** | `minimax` | `44.93 ± 7.82` `[43.1, 46.8]` | `294.55` | `249.62` | `0.00` | `14.47 ± 3.92` `[13.6, 15.4]` | `0.00 ms (%0.0)` |
| **3** | `alphabeta_default` | `29.90 ± 7.45` `[28.1, 31.6]` | `132.80` | `102.90` | `15.13` | `5.45 ± 2.25` `[4.9, 6.0]` | `0.00 ms (%0.0)` |
| **3** | `random_ordering` *(10 tohum)* | `28.21 ± 6.53` `[26.7, 29.7]` | `123.79` | `95.58` | `14.11` | `5.45 ± 2.19` `[4.9, 6.0]` | `0.09 ms (%1.7)` |
| **3** | `center_first` | `23.77 ± 7.10` `[22.1, 25.4]` | `93.02` | `69.25` | `12.53` | `4.10 ± 1.72` `[3.7, 4.5]` | `0.04 ms (%1.1)` |
| **3** | `handcrafted` (`DEFAULT`) | `18.18 ± 5.71` `[16.9, 19.4]` | `60.07` | `41.88` | `10.73` | `3.82 ± 1.66` `[3.4, 4.2]` | `0.69 ms (%18.0)` |
| **3** | **`ga_frozen` (`D2, 101`)** | **`18.12 ± 5.65`** `[16.9, 19.3]` | **`59.63`** | **`41.52`** | `10.75` | **`3.22 ± 1.38`** `[2.9, 3.5]` | `0.65 ms (%20.3)` |
| **4** | `minimax` | `282.27 ± 68.38` `[266.2, 298.4]` | `1871.50` | `1589.23` | `0.00` | `82.72 ± 21.74` `[77.6, 87.8]` | `0.00 ms (%0.0)` |
| **4** | `alphabeta_default` | `134.17 ± 49.00` `[122.4, 146.1]` | `519.48` | `385.32` | `87.40` | `21.18 ± 9.21` `[19.0, 23.4]` | `0.00 ms (%0.0)` |
| **4** | `random_ordering` *(10 tohum)* | `118.23 ± 36.12` `[109.7, 126.9]` | `428.24` | `310.02` | `77.09` | `17.66 ± 6.64` `[16.1, 19.3]` | `0.39 ms (%2.2)` |
| **4** | `center_first` | `89.10 ± 38.87` `[79.9, 98.4]` | `269.90` | `180.80` | `62.27` | `10.80 ± 5.83` `[9.4, 12.2]` | `0.13 ms (%1.2)` |
| **4** | `handcrafted` (`DEFAULT`) | `60.67 ± 29.02` `[54.2, 67.3]` | `146.50` | `85.83` | `45.30` | `7.61 ± 4.65` `[6.6, 8.7]` | `2.24 ms (%29.4)` |
| **4** | **`ga_frozen` (`D2, 101`)** | **`60.33 ± 28.94`** `[54.1, 66.8]` | **`144.83`** | **`84.50`** | `45.33` | **`6.71 ± 4.10`** `[5.8, 7.6]` | `2.53 ms (%37.6)` |

#### Eşleştirilmiş `ga_frozen` Karşılaştırmaları (`n = 60`, Katmanlı Çift-Bootstrap `%95 GA`)

| Derinlik | Referans Yöntem | Düğüm Azaltma (`%`) `[%95 GA]` | Hızlanma (`Speedup`) `[%95 GA]` | İyileşme / Eşit / Gerileme |
| :-: | :--- | :---: | :---: | :---: |
| **3** | **`handcrafted` (Ablasyon)** | **`+0.37%`** `[-2.64%, +3.19%]` | `1.19×` `[1.10×, 1.28×]`* | `10 / 45 / 5` |
| **3** | `center_first` | **`+23.77%`** `[+18.44%, +28.96%]` | **`1.28×`** `[1.15×, 1.43×]` | `44 / 10 / 6` |
| **3** | `random_ordering` | **`+35.78%`** `[+32.12%, +38.98%]` | **`1.69×`** `[1.57×, 1.83×]` | `58 / 0 / 2` |
| **3** | `alphabeta_default` | **`+39.41%`** `[+34.85%, +43.52%]` | **`1.69×`** `[1.54×, 1.87×]` | `57 / 2 / 1` |
| **3** | `minimax` | **`+59.68%`** `[+57.08%, +62.11%]` | **`4.50×`** `[4.05×, 5.05×]` | `60 / 0 / 0` |
| **4** | **`handcrafted` (Ablasyon)** | **`+0.55%`** `[-2.40%, +3.62%]` | `1.13×` `[1.06×, 1.22×]`* | `15 / 32 / 13` |
| **4** | `center_first` | **`+32.29%`** `[+25.58%, +38.95%]` | **`1.61×`** `[1.41×, 1.85×]` | `49 / 1 / 10` |
| **4** | `random_ordering` | **`+48.97%`** `[+44.99%, +52.92%]` | **`2.63×`** `[2.38×, 2.91×]` | `60 / 0 / 0` |
| **4** | `alphabeta_default` | **`+55.03%`** `[+50.81%, +59.18%]` | **`3.15×`** `[2.73×, 3.67×]` | `59 / 0 / 1` |
| **4** | `minimax` | **`+78.63%`** `[+76.91%, +80.52%]` | **`12.32×`** `[11.25×, 13.62×]` | `60 / 0 / 0` |

*\*`ga_frozen` ve `handcrafted` aynı 7 özellik kodunu neredeyse aynı düğüm sayısında (`3620` vs `3640`) çalıştırdığından, aralarındaki `~0.6–0.9 ms` duvar saati farkı yapısal hızlanmadan ziyade Windows/CPU zamanlama salınımını yansıtmaktadır (ayrı 10-tohum değerlendirmesinde GA ortalaması `7.22 ± 0.23 ms` ile `handcrafted`'a çok yakındır).*

![Sabit Derinlik Kıyaslaması](../results/analysis/stage9_analysis_v1/plots/fig1_nodes_and_time_by_depth.png)

*Şekil 1 — Kaynak: `results/analysis/stage9_analysis_v1/summary_by_algorithm_depth.csv` (`full_fixed_depth_v1`, 60 konum).*

#### Yakın Plan Ablasyon (`GA vs Handcrafted`) ve 10-Tohum Genelleme Özeti
- **Oyun Fazına Göre (`ga_vs_handcrafted_by_phase.csv`):** `d=3` iken GA Erken Oyunda `+3.32%` (`+8/=11/-1`), Orta Oyunda `-4.49%` (`+1/=16/-3`), Oyun Sonunda `+1.58%` (`+1/=18/-1`); `d=4` iken Erken Oyunda `-1.92%` (`+7/=4/-9`), Orta Oyunda `+2.22%` (`+4/=13/-3`), Oyun Sonunda `+4.12%` (`+4/=15/-1`) sonuç vermiştir. Tüm alt faz güven aralıkları `%0` değerini içerir.
- **10 Bağımsız Eğitim Tohumunun Test Setindeki Performansı (`multiseed_ga_summary.csv`, `6,000` satır, `%100` Minimax uyumu — birincil `ga_frozen` modelinden ayrı raporlanır):**
  - `d=3` (`n = 10` eğitim tohumu): Ortalama genişletilen düğüm `18.2317 ± 0.0818` → `handcrafted`'a karşı **`-0.27% ± 0.45%`**, **`%95 GA [-0.52%, -0.01%]`** (`2/10` tohum `handcrafted`'ı geçti; 10 tohum ortalaması bu sabit 60 konumda sıfırın hafifçe altında kalmıştır).
  - `d=4` (`n = 10` eğitim tohumu): Ortalama genişletilen düğüm `60.6450 ± 0.2587` → `handcrafted`'a karşı **`+0.04% ± 0.43%`**, **`%95 GA [-0.22%, +0.27%]`** (`4/10` tohum `handcrafted`'ı geçti; güven aralığı `%0`'ı kapsamaktadır).
  - *(Not: Birincil `ga_frozen` modelinin `%95` güven aralıkları `60` konumluk örnekleme belirsizliğini, 10 tohumlu özetin `%95` güven aralıkları ise sabit test seti üzerinde GA eğitim stokastikliğini ölçer; iki aralık farklı belirsizlik kaynaklarını temsil eder.)*

![Oyun Fazına Göre GA vs El Yapımı](../results/analysis/stage9_analysis_v1/plots/fig2_ga_vs_handcrafted_by_phase.png)

*Şekil 2 — Kaynak: `results/analysis/stage9_analysis_v1/summary_by_algorithm_depth_phase.csv` ve `ga_vs_handcrafted_by_phase.csv`.*

---

### 7.3 Tekdüze 10 ms Zaman Bütçesinde Ulaşılabilir Derinlik
- **Kaynaklar:** `results/runs/depth_budget_10ms_v1/achievable_depth_raw.csv` (`2,700` satır), `results/analysis/stage9_analysis_v1/depth_budget_analysis.csv`.
- **Ölçüm Kuralı:** Kümülatif Iterative Deepening (`d = 1..min(8, 42 - move_count)`). Arama içinde kesme kancası bulunmadığından bütçeyi aşan son çağrı tamamlanır; `achieved_depth` yalnızca 10 ms içinde tamamlanan son derinliği sayar ve aşım (`overshoot_ms`) açıkça raporlanır.

| Yöntem | Ort. Derinlik ± SS (`%95 GA`) | Medyan | `d ≥ 3` Oranı | `d ≥ 4` Oranı | Ort. Aşım (`overshoot_ms`) | Maks. Aşım (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `minimax` | `2.25 ± 0.51` `[2.15, 2.35]` | `2.0` | `%21.67` | `%3.33` | `14.25 ms` | `33.83 ms` |
| `random_ordering` *(10 tohum)* | `3.03 ± 0.88` `[2.87, 3.19]` | `2.75` | `%69.83` | `%21.67` | `10.95 ms` | `28.08 ms` |
| `alphabeta_default` | `3.10 ± 1.08` `[2.87, 3.33]` | `3.0` | `%70.00` | `%25.00` | `12.11 ms` | `45.87 ms` |
| `center_first` | `3.53 ± 1.20` `[3.30, 3.80]` | `3.0` | `%98.33` | `%28.33` | `7.58 ms` | `25.36 ms` |
| **`ga_frozen` (`D2, 101`)** | **`3.97 ± 1.51`** `[3.68, 4.25]` | `3.0` | `%98.33` | `%45.00` | `5.41 ms` | `18.46 ms` |
| **`handcrafted` (`DEFAULT`)** | **`4.02 ± 1.53`** `[3.73, 4.30]` | `3.0` | `%100.00` | `%46.67` | `5.93 ms` | `17.77 ms` |

![10 ms Bütçede Ulaşılabilir Derinlik](../results/analysis/stage9_analysis_v1/plots/fig3_achievable_depth_10ms.png)

*Şekil 3 — Kaynak: `results/analysis/stage9_analysis_v1/depth_budget_analysis.csv` (`depth_budget_10ms_v1`, 60 konum × 3 tekrar).*

---

### 7.4 Adil Turnuva Sonuçları (`d = 4`, 400 Maç)
- **Kaynaklar:** `results/runs/tournament_d4_400games_v1/tournament_games.csv` (`400` maç), `openings.json` (`openings_seed=9101`), `results/analysis/stage9_analysis_v1/tournament_analysis.csv`.
- **Düzenek:** `40` çeşitli 4-ply açılış × `2` rol değişimi (`P1`/`P2`) × `5` rakip = `400` maç.

| Rakip (`N = 80` maç / rakip) | `W / D / L` (GA) | Win Rate (`W/N`) `[%95 GA]` | Score Rate `(W+0.5D)/N` `[%95 GA]` | Maç İçi Ort. `Expanded`/Hamle (GA vs Rakip) |
| :--- | :---: | :---: | :---: | :---: |
| `handcrafted` | `33 / 19 / 28` | `%41.25` `[%33.8, %48.8]` | **`%53.12`** `[%48.1, %58.8]` | `53.88` vs `53.71` |
| `center_first` | `29 / 21 / 30` | `%36.25` `[%27.5, %45.0]` | **`%49.38`** `[%43.1, %55.6]` | `53.27` vs `76.06` |
| `random_ordering` | `32 / 21 / 27` | `%40.00` `[%30.0, %50.0]` | **`%53.12`** `[%46.9, %59.4]` | `53.92` vs `94.25` |
| `alphabeta_default` | `34 / 16 / 30` | `%42.50` `[%35.0, %50.0]` | **`%52.50`** `[%46.2, %58.8]` | `53.53` vs `102.72` |
| `minimax` | `34 / 16 / 30` | `%42.50` `[%35.0, %51.2]` | **`%52.50`** `[%46.2, %58.8]` | `53.53` vs `206.59` |

`minimax` ve `alphabeta_default` aynı `0..6` tarama sırasını kullandıkları için GA karşısında birebir aynı `34/16/30` (`%52.50`) sonucunu vermiştir; ancak GA bu turnuva performansını Minimax'in yaklaşık **dörtte biri kadar** iç düğüm genişleterek (`53.53` vs `206.59`) elde etmiştir. Tüm 5 skor oranının `%95` çift-açılış güven aralığı `%50` çizgisini kapsamaktadır (`[%43.1, %55.6]` ile `[%46.9, %59.4]` arasında). Bu bulgu, 40 açılış çifti (`80` maç/rakip) örnekleminde `%50` eşitlikten **istatistiksel olarak anlamlı bir sapma saptanmadığını** gösterir; ancak sonlu örneklem güven aralığı genişliği nedeniyle oyun gücünde mutlak eşitliğin tek başına kanıtlandığı iddia edilemez. Eşit derinlikte tüm yöntemler aynı Minimax değerini ürettiğinden maç sonuçlarındaki küçük farklar yalnızca eşit puanlı optimal hamleler arasındaki **eşitlik bozma (`tie-breaking`)** davranışından ve açılış varyansından kaynaklanır; dolayısıyla kazanma oranından hareketle GA'nın daha doğru arama değeri ürettiği sonucuna varılmaz.

![Adil Turnuva Sonuçları](../results/analysis/stage9_analysis_v1/plots/fig4_tournament_results_d4.png)

*Şekil 4 — Kaynak: `results/analysis/stage9_analysis_v1/tournament_analysis.csv` (`tournament_d4_400games_v1`, 400 maç).*

---

## 8. Sınırlamalar ve Genel Sonuç

### Sınırlamalar (Limitations)
1. **Genelleme Boşluğu ve Olası Açıklamalar:** GA, eğitim (`-19.10 → -18.78`) ve doğrulama (`+4.00%`) setlerinde tutarlı iyileşme üretse de yeni 60 test konumunda `handcrafted` (`DEFAULT_WEIGHTS`) üzerindeki ek kazanç çok küçüktür (`ga_frozen`: `+0.37% [-2.64%, +3.19%]` ve `+0.55% [-2.40%, +3.62%]`; 10 tohum ortalaması: `-0.27% [-0.52%, -0.01%]` ve `+0.04% [-0.22%, +0.27%]`). Bu fark için **birden fazla olası açıklama** vardır: el yapımı ağırlıkların mevcut 7 doğrusal özellik uzayında zaten güçlü bir doygunluk noktasına yakın olması, 60 konumluk eğitim setine hafif aşırı uyum (**olası overfitting**) ve 60 konumluk test örnekleminin doğal varyansı; mevcut deney bu etkenleri tek başına kesin biçimde birbirinden ayırmamaktadır.
2. **Sıralama Ek Yükü ve İşletim Sistemi Zamanlama Salınımı:** Python tabanlı 7 özellik çıkarımı toplam sürenin `%18–%38`'ini oluşturur; `d=3` ve `d=4` toplamında budama kazancı bu maliyeti fazlasıyla karşılasa da bireysel konumlarda (özellikle `center_first` ile farkın az olduğu durumlarda) ek yük faydayı azaltabilir.
3. **Derinlik ve Zaman Bütçesi Kısıtları:** Sabit derinlik kıyaslaması `d=3, 4` ile sınırlıdır ve `src/search/` içinde arama ortası zaman aşımı kesmesi olmadığı için 10 ms deneyinde aşım (`overshoot_ms`) gözlenmiştir.
4. **Rastgele Sıralama vs. Rastgele Ağırlık Araması:** Kontrol grubumuz rastgele hamle sırasıdır (`random_ordering`); GA'nın tüm alternatif hiperparametre optimizasyon yöntemlerinden (ör. rastgele ağırlık araması, Bayesian Optimization) üstün olduğu iddia edilmemektedir.

### Sonuç
1. **Ne kadar arama tasarrufu sağlandı?** *(İşaret kuralı: `+` daha az genişletilen düğüm, `-` daha fazla genişletilen düğüm.)* Sistem düzeyinde `ga_frozen`, `d=4`'te `minimax`'e karşı **`+78.63%`** (`12.32×`), `alphabeta_default`'a karşı **`+55.03%`** (`3.15×`), `random_ordering`'e karşı **`+48.97%`** (`2.63×`) ve `center_first`'e karşı **`+32.29%`** (`1.61×`) düğüm azaltma sağlamıştır. Ancak bu kazancın büyük bölümü Alpha-Beta budaması ve 7 taktik özelliğin tasarımından gelmektedir; aynı 7 özellik üzerinde GA ağırlıklarının `DEFAULT_WEIGHTS`'e ek düğüm azaltma katkısı **`+0.37%` (`d=3`)** ve **`+0.55%` (`d=4`)** olup `%95` güven aralıkları `%0` değerini içerdiğinden istatistiksel olarak sıfırdan ayırt edilememiştir (10 eğitim tohumu ortalaması: `-0.27%` `d=3`, `+0.04%` `d=4`).
2. **Karar değeri ve oyun performansı nasıl etkilendi?** Sabit derinlikte toplam `3,000` karşılaştırmanın tamamında **`%100.0` Minimax `best_score` uyumu** doğrulanmıştır (`0` eksik, `0` başarısız). 400 maçlık adil turnuvada skor oranları `%49.38–%53.12` aralığında kalmış ve tüm `%95` çift-açılış güven aralıkları `%50` çizgisini kapsayarak 40 açılış çifti düzeyinde eşitlikten anlamlı bir sapma göstermemiştir (bununla birlikte sonlu örneklem güven aralıkları oyun gücünde mutlak eşitlik kanıtı olarak yorumlanmamalıdır).
3. **Süreye ve derinliğe yansıdı mı?** Evet — `center_first` karşısında `%29–%38` sıralama ek yüküne rağmen hem gerçek süre düşmüş (`10.80 ms → 6.71–7.61 ms`) hem 10 ms bütçede ulaşılabilir derinlik `3.53`'ten `~4.0`'a çıkmıştır; `ga_frozen` ile `handcrafted` ise düğüm sayısı, ulaşılabilir derinlik ve pratik çalışma süresi bakımından birbirine çok yakın performans sergilemiştir.

---

## 9. Yeniden Üretim Komutları (PowerShell — Proje Kökünden)

```powershell
# 1) Tüm proje, deney ve entegrasyon testlerini çalıştırma
.\.venv\Scripts\python.exe -m pytest -v

# 2) Bağımsız test ve geliştirme veri setlerini inceleme / yeniden üretme (mevcut dosyaları korumak için --force yok)
.\.venv\Scripts\python.exe -m src.experiments.positions --output-dir results/datasets_check

# 3) Güvenli küçük geliştirme provası (3 geliştirme konumu, d=2 ve d=3)
.\.venv\Scripts\python.exe -m src.experiments.runner --run-id smoke_repro

# 4) Aşama 7: 10 tohumlu D2 GA eğitim tekrarı (~14 dakika)
.\.venv\Scripts\python.exe -m src.experiments.training --run-id ga_d2_10seeds_repro

# 5) Aşama 8: 60 konumda sabit derinlik kıyaslaması (~4 dakika) ve 10 tohum ayrı değerlendirme (~50s)
.\.venv\Scripts\python.exe -m src.experiments.runner --mode full --run-id full_fixed_depth_repro
.\.venv\Scripts\python.exe -m src.experiments.runner --mode multiseed_ga --weights-json results/training/ga_d2_10seeds_v1/trained_weights.json --run-id multiseed_ga_repro

# 6) Aşama 9: 10 ms kümülatif derinlik bütçesi (~1 dakika)
.\.venv\Scripts\python.exe -m src.experiments.depth_budget --mode full --run-id depth_budget_10ms_repro

# 7) Aşama 10: 400 maçlık adil turnuva (~3 dakika)
.\.venv\Scripts\python.exe -m src.experiments.tournament --mode full --run-id tournament_d4_400games_repro

# 8) Aşama 11 & 12: Çevrimdışı istatistiksel analiz ve Türkçe grafiklerin üretimi (arama çalıştırmaz)
.\.venv\Scripts\python.exe -m src.experiments.analysis --analysis-id stage9_analysis_repro
.\.venv\Scripts\python.exe -m src.experiments.plots --analysis-dir results/analysis/stage9_analysis_repro
```
