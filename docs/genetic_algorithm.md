# EvoSearch AI – Evrimsel Oyun Ağacı Arama Optimizasyonu
## Aşama 8: Genetik Algoritma ile Hamle Sıralama Optimizasyonu (Genetic Algorithm Implementation)

> **Belge Bilgileri**  
> **Proje Adı:** EvoSearch AI – Evolutionary Optimization of Game Tree Search  
> **Aşama:** Aşama 8 – Genetik Algoritma ve Evrimsel Optimizasyon (Üye 3 – Roula, Evolutionary AI Developer)  
> **Programlama Dili ve Test Ortamı:** Python 3.11.9, `pytest 9.2.0` (`.venv` sanal ortamı)  
> **Test Sonucu:** 67 / 67 GA Testi Başarılı (`242 passed, 0 failed` – tüm proje test paketi)  
> **Onaylı Nihai Model:** Stage 8.D – `D2 (seed = 101)` (`artifacts/member3_ga/ga_final_weights.json`)  
> **Durum:** Uygulama, doğrulama testleri, deneysel kıyaslamalar ve akademik dokümantasyon tamamlandı — Üye 4 entegrasyonuna hazır

---

## 1. Aşama Özeti ve Kapsam

Aşama 8 kapsamında, Aşama 2 (`docs/requirements_analysis.md`) ve Aşama 3 (`docs/architecture_design.md`) belgelerinde tanımlanan katmanlı mimari ve tek yönlü bağımlılık ilkelerine tam uyumlu biçimde **Genetic Algorithm (GA)** optimizasyon katmanı geliştirilmiştir.

Projenin temel araştırma problemi, derin öğrenme veya yapay sinir ağları kullanmadan klasik **Fail-Soft Alpha-Beta Pruning** algoritmasının arama verimliliğini artırmaktır. Alpha-Beta budamasının etkinliği doğrudan aday hamlelerin incelenme sırasına (**Move Ordering**) bağlıdır. Bu aşamada, Üye 2 tarafından `src/search/move_ordering.py` içinde geliştirilen 7 özellikli doğrusal hamle sıralama modelinin ağırlık vektörü, gerçek kodlu bir **Genetik Algoritma (Real-Coded Genetic Algorithm)** ile evrimleştirilmiştir.

Mimari izolasyon ilkesi kesin olarak korunmuştur:

- **Üye 1 (`src/game/`)** ve **Üye 2 (`src/search/`)** dosyalarında hiçbir değişiklik yapılmamıştır; tüm etkileşim yalnızca onaylı genel API'ler (`ConnectFourGame`, `MoveOrderingWeights`, `DEFAULT_WEIGHTS`, `create_weighted_orderer`, `alphabeta_search`, `minimax_search`) üzerinden gerçekleşir.
- **Üye 3 (`src/ga/` ve `tests/ga/`)** tamamen bağımsız geliştirilmiş ve AST tabanlı statik içe aktarma testiyle doğrulanmıştır.
- **Üye 4 (`src/experiments/`, `src/ui/` ve nihai proje raporu)** sorumluluk alanına müdahale edilmemiştir; nihai ağırlıklar, yapılandırmalar, veri setleri ve çalıştırılabilir betikler Üye 4'ün doğrudan kullanımına hazır olarak teslim paketine alınmıştır.

---

## 2. Uygulanan Modüller ve Dosya Yapısı

### 2.1 Çekirdek Genetik Algoritma Paketi (`src/ga/`)

| Dosya | Sorumluluk |
| :--- | :--- |
| **`src/ga/chromosome.py`** | 7 genli değişmez kromozom temsili (`Chromosome`), gene özgü sınırlar (`GeneBound`, `DEFAULT_GENE_BOUNDS`), sınır doğrulama ve kırpma (`build_gene_bounds`, `validate_bounds`, `clamp_genes`), `bool`/`NaN`/`Inf` reddi, `MoveOrderingWeights` dönüşümü ve hibrit popülasyon başlatma (`initialize_population`). |
| **`src/ga/operators.py`** | Saf (yan etkisiz) genetik operatörler: yerine koymasız turnuva seçimi (`tournament_selection`, isteğe bağlı ikincil `Visited Nodes` eşitlik bozma destekli), aritmetik çaprazlama (`arithmetic_crossover`) ve gene özgü ölçekli Gauss mutasyonu (`gaussian_mutation`). |
| **`src/ga/positions.py`** | Yasal ve sonlanmamış Connect Four konum üretimi (`PositionSpec`, `PositionDataset`, `generate_dataset`), yatay ayna simetrisine duyarsız anahtar (`canonical_board_key`) ile veri sızıntısı önleme (`verify_no_leakage`), taktik çeşitlilik analizi (`analyze_position_tactics`), karma üretim politikası (`mixed`) ve JSON kalıcılığı (`save_dataset`, `load_dataset`). |
| **`src/ga/fitness.py`** | Gerçek `alphabeta_search` çalıştırmasıyla uygunluk değerlendirmesi (`FitnessEvaluator`, `FitnessEvaluation`, `EvaluatorStats`), `Expanded Nodes = visited_nodes - evaluated_nodes` hesabı, kesin demet (**Exact Tuple**) uygunluk önbelleği, referans puan önbelleği, Minimax eşdeğerlik denetimi ve sabit kök perspektifli en iyi hamle doğrulaması (`_verify_chosen_move_score`, `_alphabeta_fixed_root`). |
| **`src/ga/genetic_algorithm.py`** | Yapılandırma doğrulama (`GAConfig`), ana evrim döngüsü (`run_ga`), seçkinlik (`elitism_count`) ve tüm nesiller boyunca en iyi birey takibi (`best_so_far`), çoklu tohum çalıştırıcısı (`run_multi_seed_ga`), `test` bölümünün eğitim/doğrulamada kullanımının engellenmesi (`_assert_no_test_positions`), ağırlık ve sonuç kalıcılığı (`save_weights`, `load_weights`, `save_ga_result`, `save_multi_seed_result`). |
| **`src/ga/pilot.py`** | Aşama 8.A–8.D pilot çalışmaları, hiperparametre ayarlama yardımcıları, ısınmalı ve dönüşümlü adil süre ölçümü (`_measure_interleaved_pair_median_time`, `_measure_interleaved_group_median_time`), Demo tekrar değerlendirmesi ve grafik üretimi. |
| **`src/ga/__init__.py`** | `__all__` aracılığıyla toplam **68** onaylı genel sembolü dışa aktaran birleşik paket arayüzü. |

### 2.2 Testler, Betikler ve Teslim Artefaktları

| Dosya / Klasör | Sorumluluk |
| :--- | :--- |
| **`tests/ga/test_ga.py`** | 43 test fonksiyonu altında toplam **67** parametrik birim, entegrasyon, sınır durum ve AST izolasyon testi. |
| **`artifacts/member3_ga/ga_final_weights.json`** | Tam IEEE-754 hassasiyetinde dondurulmuş nihai GA ağırlık vektörü (`Stage 8.D – D2, seed = 101`). |
| **`artifacts/member3_ga/dataset_8d_60_30_45.json`** | Sızıntısız 60 Eğitim / 30 Doğrulama / 45 Test konum veri seti (`dataset_seed = 1000`, `policy = "mixed"`). |
| **`artifacts/member3_ga/ga_dataset_candidate.json`** | Kıyaslama konumlarının sızıntısız yeniden üretimi için dışlanan 75 konumluk önceki pilot veri seti. |
| **`artifacts/member3_ga/demo_logs/demo_default_weights_log.json`** | Terminal üzerinden `DEFAULT_WEIGHTS` ile oynanan insan–AI referans maç kayıtları (18 AI hamlesi, derinlik 4). |
| **`scripts/member3_ga/demo_play.py`** | Proje kökünden `--weights default` (GA öncesi) ve `--weights ga` (GA sonrası) seçenekleriyle çalıştırılabilen etkileşimli Terminal oyun demosu. |
| **`scripts/member3_ga/run_comprehensive_benchmark.py`** | 5 algoritmayı (Minimax, Default Alpha-Beta, Random, Handcrafted, GA) 60 bağımsız konum, 10ms derinlik bütçesi ve 320 maçlık kazanma oranı turnuvası üzerinden karşılaştıran kapsamlı kıyaslama betiği. |

---

## 3. Matematiksel Formülasyon ve Uygulama Detayları

### 3.1 Doğrusal Hamle Sıralama Modeli (`H(s, a)`)

`src/search/move_ordering.py` içindeki ağırlıklı hamle sıralama mekanizması, herhangi bir $s$ tahta durumundaki geçerli $a \in \{0, \dots, 6\}$ hamlesini aktif oyuncu perspektifinden 7 yerel özelliğin doğrusal bileşimiyle puanlar:

$$H(s, a) = \sum_{i=1}^{7} w_i \, f_i(s, a)$$

Geçerli hamleler $H(s, a)$ değerine göre azalan biçimde kararlı sıralanır (eşitliklerde `0..6` sütun sırası korunur). Kromozomu oluşturan 7 gen, özellikleri, başlangıç el yapımı ağırlıkları (`DEFAULT_WEIGHTS`) ve gene özgü sınırlar (`DEFAULT_GENE_BOUNDS`) aşağıda verilmiştir:

| İndeks | Gen Adı | Özellik $f_i(s, a)$ | `DEFAULT_WEIGHTS` | Gen Sınırı $[l_i, u_i]$ | Nihai GA (`D2, seed=101`) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `w_win` | `immediate_win` (anlık kazanma, `0/1`) | `10000.0` | `[0.0, 20000.0]` | `17195.594165393486` |
| 2 | `w_block` | `immediate_block` (rakip kazanmasını engelleme, `0/1`) | `5000.0` | `[0.0, 15000.0]` | `4688.04324278663` |
| 3 | `w_center` | `center_proximity` ($3 - |a - 3| \in \{0..3\}$) | `10.0` | `[0.0, 100.0]` | `41.46942025028256` |
| 4 | `w_three` | `open_three_created` (yeni açık 3'lü tehdit sayısı) | `80.0` | `[0.0, 500.0]` | `156.91390350562668` |
| 5 | `w_two` | `open_two_created` (yeni açık 2'li sayısı) | `15.0` | `[0.0, 200.0]` | `19.183168887888815` |
| 6 | `w_opp_two` | `opponent_two_blocked` (kesilen rakip 2'li sayısı) | `25.0` | `[0.0, 200.0]` | `104.45691857686528` |
| 7 | `w_gift_penalty` | `gives_opponent_win_above` (üst hücrede rakibe hediye galibiyet, `0/1`) | `-500.0` | `[-5000.0, 0.0]` | `-2406.4598739873322` |

### 3.2 Kromozom Temsili ve Hibrit Popülasyon Başlatma

- **Katı Veri Doğrulama:** `Chromosome` ve `GeneBound` sınıfları donmuş (`frozen=True`) veri yapılarıdır. Python'da `bool` türünün `int` alt sınıfı olmasından kaynaklı sessiz dönüşümleri engellemek için her değer `float` dönüşümünden önce `bool`, `NaN` ve `Inf` açısından reddedilir.
- **Hibrit Başlatma (`initialize_population`):** Nesil 0 popülasyonu üç bileşenden oluşturulur:
  1. `DEFAULT_WEIGHTS` vektörünün değiştirilmemiş birebir kopyası (1 birey — güvenli başlangıç noktası).
  2. Kalan $P - 1$ yuvanın `derived_ratio = 0.4` oranı kadarında `DEFAULT_WEIGHTS` etrafında gene özgü Gauss sarsımı ($\sigma_i = \text{perturbation\_scale} \cdot (u_i - l_i)$) ve kırpma ile türetilen bireyler.
  3. Kalan yuvalarda $[l_i, u_i]$ aralıklarından düzgün rastgele örnekleme (`uniform`) ile üretilen küresel keşif bireyleri.

### 3.3 Uygunluk Fonksiyonu (`Fitness Function`), Önbellekleme ve Arama Eşdeğerliği

`SearchStats` veri şemasını değiştirmeden her aramada genişletilen iç düğüm sayısı (**Expanded Nodes**) matematiksel olarak kesin biçimde şu formülle hesaplanır:

$$\text{Expanded}(s, w, d) = \text{visited\_nodes}(s, w, d) - \text{evaluated\_nodes}(s, w, d)$$

$N$ konumluk bir $D = \{s_1, \dots, s_N\}$ veri setinde $d$ arama derinliği için GA maksimizasyon hedefi **Negatif Ortalama Genişletilen Düğüm Sayısı**dır:

$$\text{Fitness}(w; D, d) = -\frac{1}{N} \sum_{j=1}^{N} \text{Expanded}(s_j, w, d)$$

Onaylı `D2` yapılandırmasında yalnızca birincil uygunluk değerinin birebir eşit olduğu durumlarda eşitliği bozmak amacıyla ikincil ölçüt olarak $-\frac{1}{N}\sum \text{visited\_nodes}$ kullanılır (`use_visited_tiebreak = True`).

`FitnessEvaluator` sınıfı iki bağımsız önbellek ve katı doğruluk garantisi uygular:

1. **Uygunluk Önbelleği (Fitness Cache):** Anahtar olarak yuvarlanmamış kesin gen demeti ve bağlam bilgisi `(genes_tuple, dataset_fingerprint, depth, resolved_ref_alg, verify_best_move)` kullanılır. Yatay simetrik tahtalar önbellekte asla birleştirilmez; çünkü `order_moves` içindeki `0..6` eşitlik bozma sırası nedeniyle aynalanmış iki tahtanın düğüm maliyeti farklı olabilir.
2. **Referans Puan Önbelleği (Reference Score Cache):** Her konumun referans Minimax puanı `(exact_board_key, depth, resolved_ref_alg)` anahtarıyla yalnızca bir kez hesaplanır.
3. **Arama Eşdeğerliği ve Asimetrik Perspektif Doğrulaması:** Her değerlendirmede `result.best_score == ref_score` ve `result.best_move in legal_moves` zorunludur; herhangi bir sapma anında `RuntimeError` fırlatır. `verify_best_move = True` iken, `src/search/evaluator.py` içindeki kasıtlı asimetriyi (`THREE_WEIGHT = 10` vs. `OPP_THREE_WEIGHT = 12`) doğru ele almak amacıyla seçilen çocuk durum, sabit `root_player` bakış açısıyla `_alphabeta_fixed_root` üzerinden doğrulanır (bu yardımcı yalnızca doğrulama içindir; uygunluk ölçümünde her zaman Üye 2'nin özgün `alphabeta_search` fonksiyonu çağrılır).

### 3.4 Genetik Operatörler ve Seçkinlik (Elitism)

- **Turnuva Seçimi (`tournament_selection`):** Popülasyondan yerine koymasız `tournament_size = 3` aday çekilir; en yüksek uygunluklu aday seçilir. Eşitlikler önce ikincil uygunlukla, ardından çekiliş sırasıyla deterministik biçimde kırılır.
- **Aritmetik Çaprazlama (`arithmetic_crossover`):** `crossover_rate = 0.8` olasılıkla $\alpha \sim U(0, 1)$ örneği alınır; $c_1 = \text{clamp}(\alpha p_1 + (1 - \alpha) p_2)$ ve $c_2 = \text{clamp}((1 - \alpha) p_1 + \alpha p_2)$ çocukları üretilir. Çaprazlama gerçekleşmezse ebeveynler genleri değişmeden kopyalanır.
- **Gene Özgü Gauss Mutasyonu (`gaussian_mutation`):** Her gen birbirinden bağımsız olarak `mutation_rate = 0.25` olasılıkla $\mathcal{N}(0, \sigma_i^2)$ ($\sigma_i = 0.15 \cdot (u_i - l_i)$) sarsımına uğrar ve $[l_i, u_i]$ aralığına kırpılır.
- **Seçkinlik (`Elitism`) ve `best_so_far`:** Her nesilde en iyi `elitism_count = 2` kromozom değiştirilmeden sonraki nesle aktarılır. Ayrıca `elitism_count == 0` olsa bile tüm nesiller boyunca bulunan en iyi birey (`best_so_far`) her zaman korunur.

---

## 4. Veri Seti Tasarımı, Ayrıştırma ve Veri Sızıntısı Önleme

Tüm veri setleri `src/ga/positions.py` üzerinden yasal ve sonlanmamış Connect Four oyunlarıyla üretilir. Üçlü ayrım (`Train / Validation / Test`) ve veri sızıntısı önleme (**Data Leakage Prevention**) kod düzeyinde zorunludur:

- **Test İzolasyonu:** `run_ga` ve `run_multi_seed_ga` fonksiyonları `split == "test"` etiketli tek bir konum bile alsa `ValueError` fırlatır.
- **Çok Katmanlı Sızıntı Engeli:** `canonical_board_key` her tahtayı yatay aynasıyla (`col <-> 6 - col`) normalize ederek bölümler arası tam kopya, yatay simetrik kopya ve aynı kaynak oyundan (`source_game_id`) konum sızıntısını sıfırlar. `load_dataset()` yükleme anında da tüm hamle yasallığını ve sızıntısızlığı yeniden doğrular.
- **Karma Üretim Politikası (`generation_policy = "mixed"`):** Gürültülü sığ Alpha-Beta, çeşitli açılışlı Alpha-Beta ve taktik ağırlıklı sezgisel oyunlar arasında dönüşüm yaparak gerçekçi konum çeşitliliği sağlar.
- **Tohum Bağımsızlığı:** Veri seti tohumu (`dataset_seed`) ile GA rastgele tohumu (`seed`) tamamen ayrıdır.

| Veri Seti | Tohum & Politika | Bölüm Boyutları | Faz Dağılımı (`Early/Mid/Late`) | Oyuncu (`P1/P2`) | Taktik Kapsama (`Win/Block/Gift`) | Dışlanan Anahtar & Sızıntı |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`dataset_8d_60_30_45.json`** | `1000` / `mixed` | Train: 60 / Val: 30 / Test: 45 | 20-20-20 / 10-10-10 / 15-15-15 | 30-30 / 15-15 / 23-22 | 6-15-12 / 11-10-10 / 4-11-13 | 93 dışlandı (`0` sızıntı) |
| **`benchmark_positions_60.json`** | `5000` / `mixed` | Bağımsız Test: 60 | 20 / 20 / 20 | 30 / 30 | 12 / 19 / 11 | 228 dışlandı (`0` sızıntı) |

---

## 5. Geliştirme Aşamaları, Ablasyon Çalışması (Ablation) ve `D2 (seed=101)` Seçimi

Aşama 8 deneyleri kademeli ve kontrollü biçimde yürütülmüştür:

1. **Aşama 8.A–8.C (İlk Pilot ve `T1–T7` Ayarlama):** İlk `30/15/30` veri seti üzerinde 7 hiperparametre kombinasyonu (`T1–T7`) yalnızca Validation üzerinde kıyaslanmış ve `T4` (`30×30, d=3`) seçilmiştir. Ancak ilk Test değerlendirmesinde (8.C) `T4` ağırlıklarının `d=3`'te `+0.41%` iyileşme sağlarken `d=4` Test (`-1.30%`) ve `d=4` Demo (`-3.85%`) üzerinde gerilediği dürüstçe tespit edilmiştir.
2. **Aşama 8.D (Performans İyileştirme ve GA Bileşen Ablasyonu):** Genelleme zayıflığını gidermek için daha büyük ve karma politikayla üretilmiş `60/30/45` veri seti oluşturulmuş ve `Test (45)` kilitli tutularak Validation (30) üzerinde 4 aşamalı bileşen ablasyonu (`D1–D4`, tohumlar `101, 202, 303`, `pop=20, gen=20`) uygulanmıştır:

| Deney | Yapılandırma Değişikliği | Val `d=3` Azalma | Val `d=4` Azalma | Birleşik Ortalama ± Std | Eğitim Süresi | Bilimsel Bulgu |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`B0 (Prior T4)`** | Önceki 30/15 veri seti ağırlıkları | `+4.86%` | `+0.57%` | `+2.72%` | — | Yeni veride `d=4` kazancı çok düşük. |
| **`D1`** | Yeni `60/30` karma veri (`d=3`, tie-break yok) | `+4.36%` | `+1.67%` | **`+3.01% ± 0.47%`** | `161.3s` | En büyük genelleme katkısı veri boyutu ve çeşitliliğinden geldi. |
| **`D2` (Seçilen)** | `D1` + `Visited Nodes` ikincil eşitlik bozma | `+4.36%` | `+1.67%` | **`+3.01% ± 0.45%`** | `211.8s` | En yüksek ortalama ve daha düşük tohum varyansı (`seed=101`: `d=3 +4.49%`, `d=4 +2.41%`). |
| **`D3`** | Çoklu Derinlik `(3, 4)` + `Visited` tie-break | `+4.05%` | `-1.19%` | `+1.43% ± 0.35%` | `1192.9s` | 60 konumda `d=4` eğitimi aşırı uyuma (**Overfitting**) yol açtı (`6×` maliyet). |
| **`D4`** | `D3` + daraltılmış sınırlar & `mutation_scale=0.08` | `+4.17%` | `-0.79%` | `+1.69% ± 0.36%` | `1283.8s` | Gerilemeyi hafifçe azalttı ancak `D1/D2`'nin gerisinde kaldı. |

Yalnızca Validation performansı ve kararlılığı temel alınarak **`D2 (seed = 101)`** nihai model olarak dondurulmuştur.

### Onaylı Nihai GA Hiperparametreleri (`D2`)

`population_size = 20`, `generations = 20` (kayıtlı geçmiş uzunluğu 21: Nesil 0..20), `search_depth = 3`, `crossover_rate = 0.8`, `mutation_rate = 0.25`, `mutation_scale = 0.15`, `tournament_size = 3`, `elitism_count = 2`, `derived_ratio = 0.4`, `perturbation_scale = 0.15`, `use_visited_tiebreak = True`, `reference_algorithm = "auto"` (`d <= 4` için `"minimax"`), `verify_best_move_training = False`, `verify_best_move_final = True`, `seed = 101`.  
*(Not: `src/ga/genetic_algorithm.py` içindeki `GAConfig` varsayılan geliştirme değerleri geriye dönük test uyumluluğu için korunmuş, nihai ayarlar ayrı parametre olarak belgelenmiştir.)*

---

## 6. Deneysel Sonuçlar, İstatistiksel Analiz ve Karşılaştırmalar

Tüm süre ölçümleri adil kıyaslama protokolüyle (**Warm-up** + her tekrar öncesi `gc.collect()` + algoritmaların dönüşümlü sırayla çalıştırılması + **Median** ve **IQR**) alınmıştır. **Heuristic Overhead** ise ana süre ölçümünü kirletmemek için ayrı bir geçişte ölçülmüştür.

### 6.1 Stage 8.D Kilitli `Test (45)` ve `Demo (18)` Nihai Değerlendirmesi

| Değerlendirme Seti | Model | Mean Expanded | Mean Visited | Mean Evaluated | Median Time (ms/pos) | Minimax & Best Move |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Test (45)`, `d=3`** | `DEFAULT_WEIGHTS` | `18.7333` | `59.6667` | `40.9333` | `2.1688` | %100 / Doğrulandı |
| **`Test (45)`, `d=3`** | `Prior T4 (8.C)` | `18.0667` (`+3.56%`) | `58.7333` | `40.6667` | `2.1438` | %100 / Doğrulandı |
| **`Test (45)`, `d=3`** | **`GA D2 (seed=101)`** | **`18.3778` (`+1.90%`)** | `59.3111` | `40.9333` | `2.2346` | %100 / Doğrulandı |
| **`Test (45)`, `d=4`** | `DEFAULT_WEIGHTS` | `55.8444` | `127.9556` | `72.1111` | `4.4780` | %100 / Doğrulandı |
| **`Test (45)`, `d=4`** | `Prior T4 (8.C)` | `56.1556` (`-0.56%`) | `129.5111` | `73.3556` | `4.5071` | %100 / Doğrulandı |
| **`Test (45)`, `d=4`** | **`GA D2 (seed=101)`** | **`54.4667` (`+2.47%`)** | **`124.1556` (`+2.97%`)** | **`69.6889` (`+3.36%`)** | **`4.3037` (`-3.89%` hızlı)** | %100 / Doğrulandı |
| **`Demo (18)`, `d=4`** | `DEFAULT_WEIGHTS` | `74.9444` | `171.7778` | `96.8333` | `6.3412` | %100 / Doğrulandı |
| **`Demo (18)`, `d=4`** | `Prior T4 (8.C)` | `77.8333` (`-3.85%`) | `183.2222` | `105.3889` | `7.0631` | %100 / Doğrulandı |
| **`Demo (18)`, `d=4`** | **`GA D2 (seed=101)`** | **`74.3889` (`+0.74%`)** | **`170.1667` (`+0.94%`)** | **`95.7778` (`+1.09%`)** | `6.4881` | %100 / Doğrulandı |

### 6.2 Bağımsız 60 Konum Üzerinde 5 Algoritma Kıyaslaması ve 10 Bağımsız Çalıştırma (`95% CI`)

`benchmark_positions_60.json` üzerinde (`0 / 228` sızıntı) 5 algoritma kıyaslanmış; `Random Ordering` ve `GA` ayrıca **10 bağımsız tohum** (`101..1010`, Student-$t$ `df = 9`, `%95` Güven Aralığı) ile ölçülmüştür:

| Derinlik | Algoritma | Expanded Nodes | Visited Nodes | Leaf (Evaluated) | Budama Verimi (Visited) | Median Time (ms) | Heuristic Overhead | Minimax Uyumu |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d = 3`** | Minimax | `45.45` | `300.95` | `255.50` | `%0.00` | `10.23` | `%0.00` | `%100` |
| **`d = 3`** | Default Alpha-Beta | `29.05` | `130.28` | `101.23` | `%56.71` | `4.05` | `%0.00` | `%100` |
| **`d = 3`** | Random (`10` tohum) | `28.13 ± 0.62` | `121.82` | `93.70` | `%59.52` | `3.93 ± 0.14` | `%1.68` | `%100` |
| **`d = 3`** | Handcrafted (`DEFAULT`) | `18.12` | `58.60` | `40.48` | `%80.53` | `2.15` | `%22.19` | `%100` |
| **`d = 3`** | **GA Frozen (`D2, 101`)** | **`17.78`** | **`57.93`** | **`40.15`** | **`%80.75`** | **`2.14`** | `%22.00` | `%100` |
| **`d = 3`** | **GA 10-Run Ort. (`95% CI`)** | **`17.81 ± 0.06`** `[17.77, 17.85]` | `58.50` | `40.69` | `%80.56` | `2.25 ± 0.21` | `~%22` | `%100` |
| **`d = 4`** | Minimax | `287.47` | `1909.92` | `1622.45` | `%0.00` | `65.22` | `%0.00` | `%100` |
| **`d = 4`** | Default Alpha-Beta | `125.32` | `477.17` | `351.85` | `%75.02` | `14.50` | `%0.00` | `%100` |
| **`d = 4`** | Random (`10` tohum) | `115.86 ± 2.79` | `420.38` | `304.53` | `%77.99` | `13.02 ± 0.44` | `%2.07` | `%100` |
| **`d = 4`** | Handcrafted (`DEFAULT`) | `55.83` | `130.25` | `74.42` | `%93.18` | `4.57` | `%32.78` | `%100` |
| **`d = 4`** | **GA Frozen (`D2, 101`)** | **`55.23`** | `130.27` | `75.03` | **`%93.18`** | `4.68` | `%31.96` | `%100` |
| **`d = 4`** | **GA 10-Run Ort. (`95% CI`)** | `56.14 ± 0.56` `[55.75, 56.54]` | `133.67` | `77.53` | `%93.00` | `4.80 ± 0.14` | `~%32` | `%100` |

**`GA (D2, seed=101)` Göreli İyileşme Özeti:**

- **Minimax'e karşı:** `d=3`'te `%60.87` daha az Expanded (`4.79×` hızlanma); `d=4`'te **`%80.79`** daha az Expanded (`13.93×` hızlanma).
- **Default Alpha-Beta'ya karşı:** `d=3`'te `%38.78` daha az Expanded (`1.90×` hızlanma); `d=4`'te **`%55.93`** daha az Expanded (`3.10×` hızlanma).
- **Random Ordering'e karşı:** `d=3`'te `%36.78` daha az Expanded (`1.84×` hızlanma); `d=4`'te **`%52.33`** daha az Expanded (`2.78×` hızlanma).
- **Handcrafted (`DEFAULT_WEIGHTS`)'e karşı:** `d=3`'te **`%1.84`** azalma (`10/10` GA çalıştırması Handcrafted'ı geçti; 10-run ortalaması **`+%1.70 ± %0.33`**, `95% CI [+%1.47%, +%1.94%]` — istatistiksel olarak anlamlı); `d=4`'te `D2 (seed=101)` **`+%1.07`** azalma sağlarken 10-run ortalaması `-%0.56 ± %1.00` (`3/10` tohum Handcrafted'ı geçti). Konum bazında `d=3`'te `8` iyileşme / `48` eşit / `4` gerileme; `d=4`'te `13` iyileşme / `36` eşit / `11` gerileme (`Late` fazda `5` iyileşme karşılık yalnızca `1` gerileme).

### 6.3 Yakınsama, Maliyet Ayrımı, 10ms Derinlik Bütçesi ve 320 Maçlık Turnuva

- **10 Bağımsız Çalıştırmada GA Yakınsaması (`Train = 60, d = 3`, `DEFAULT` uygunluğu `-19.1667`):** Nesil 20'de En İyi Uygunluk **`-18.7783 ± 0.0360`** (`95% CI [-18.8041, -18.7525]`), Popülasyon Ortalama Uygunluğu ise **`-19.0230 ± 0.0926`** (`95% CI [-19.0892, -18.9568]`) düzeyine yakınsayarak tüm popülasyon ortalamasında dahi `DEFAULT_WEIGHTS` eşiğinin üzerine çıkmıştır. Validation (30) üzerinde 10 çalıştırma ortalaması `d=3`'te `+%4.00 ± %0.71` (`10/10` pozitif) ve `d=4`'te `+%1.23 ± %0.90` (`9/10` pozitif) olmuştur.
- **Tekrarlanabilirlik (Reproducibility):** `D2 (seed=101)` sıfırdan yeniden çalıştırıldığında kayıtlı ağırlıklarla **`0.0` mutlak farkla** birebir eşleşmiştir.
- **Eğitim vs. Çıkarım Maliyeti (Training vs. Inference Cost):** Tek seferlik çevrimdışı eğitim (`D2, seed=101`) `53.82` saniye ve `22.148` özyinelemeli arama çağrısı (`%12.8` uygunluk önbellek isabeti; 10 çalıştırma medyanı `55.43s`) gerektirirken, oyun sırasındaki çevrimiçi çıkarım maliyeti yeniden eğitim olmaksızın hamle başına yalnızca `2.14 ms` (`d=3`) ve `4.68 ms` (`d=4`)'dir.
- **10ms Zaman Bütçesinde Ulaşılabilir Derinlik (Achievable Depth — 60 Konum):** Kümülatif Iterative Deepening altında ortalama derinlik `Minimax` için `2.12`, `Random` için `2.54`, `Default AB` için `2.65`, `Handcrafted` için `3.67` ve **`GA (D2)` için `3.63`** (`d>=3` oranı `%76.67`) olarak ölçülmüştür — temel Alpha-Beta'ya göre yaklaşık `+1.0`, Minimax'e göre `+1.5` katman kazanç sağlanmıştır.
- **Kazanma Oranı Turnuvası (80 Maç/Rakip = 320 Maç, `d = 4`, 40 Çeşitli Açılış × Rol Değişimi):**
  - `GA (D2)` vs `Handcrafted`: `29G / 26B / 25M` → Skor Oranı **`%52.50`** (`95% CI [%43.46, %61.54]`).
  - `GA (D2)` vs `Default AB`: `38G / 15B / 27M` → Skor Oranı **`%56.88`** (maç içi genişletilen düğüm `%51.00` daha az).
  - `GA (D2)` vs `Random`: `37G / 17B / 26M` → Skor Oranı **`%56.88`** (maç içi genişletilen düğüm `%43.92` daha az).
  - `GA (D2)` vs `Minimax`: `38G / 15B / 27M` → Skor Oranı **`%56.88`** (maç içi genişletilen düğüm `%74.46` daha az).
  Eşit Minimax değerine sahip hamleler arasında `0..6` yerine taktiksel sıralamayla eşitlik bozulduğu için oyun gücünde hiçbir kayıp yaşanmamış, aksine pozitif skor korunmuştur.

### 6.4 Güçlü Yönler ve Sınırlamalar (Limitations)

- **Güçlü Yönler:** Sıfır dış müdahale ile temiz modüler tasarım (`67/67` GA, `242/242` proje testi); `%100` Minimax eşdeğerliği ve en iyi hamle doğruluğu; `0.0` farkla deterministik tekrarlanabilirlik; sıfır veri sızıntısı; Minimax/Default AB/Random karşısında çok yüksek budama ve hızlanma (`13.9×` / `3.1×` / `2.8×`) ve `d=3`'te Handcrafted karşısında istatistiksel olarak anlamlı iyileşme.
- **Sınırlamalar:** El yapımı `DEFAULT_WEIGHTS` Connect Four'un 7 yerel özelliği için zaten iyi ayarlanmış olduğundan (`%60–%80` konumda GA ile aynı hamle sırasını üretir), Handcrafted üzerindeki ek kazanç mütevazıdır (`+%1.07` – `+%2.47`). `d=3`'te eğitilen ağırlıkların `d=4`'e aktarımı tohum seçimine duyarlıdır (`3/10` tohum `d=4`'te Handcrafted'ı geçmiştir), bu nedenle çoklu tohum + Validation seçimi kritik önemdedir. Ayrıca Python tabanlı özellik çıkarım maliyeti (`Heuristic Overhead`, `%22–%33`) hem Handcrafted hem GA için ortak olduğundan, iki ağırlıklı yöntem arasındaki duvar saati farkı küçüktür.

---

## 7. Test Stratejisi ve Doğrulama Sonuçları

`tests/ga/test_ga.py` paketi ve tüm proje testleri `.venv` ortamında `python -m pytest -v` ile doğrulanmıştır:

| Test Kapsamı | Test Sayısı | Doğrulanan Temel Senaryolar | Sonuç |
| :--- | :---: | :--- | :---: |
| **Kromozom, Sınırlar ve Hibrit Başlatma** | 34 | 7 gen sınırı, `bool`/`NaN`/`Inf` reddi, kırpma, değişmezlik, `DEFAULT_WEIGHTS`'in birebir korunması, özel oranlar ve determinizm. | **34 Passed** |
| **Genetik Operatörler (`operators.py`)** | 6 | Turnuva seçimi, ikincil eşitlik bozma, `crossover_rate ∈ {0, 1}`, `sigma = 0`, sınır uyumluluğu ve girdi koruması. | **6 Passed** |
| **Konum Üretimi ve Sızıntı Önleme (`positions.py`)** | 6 | Faz/oyuncu/taktik dengesi, yatay ayna ve aynı oyun sızıntısı reddi, `max_attempts` koruması, JSON yükleme doğrulaması. | **6 Passed** |
| **Uygunluk, Önbellek ve Eşdeğerlik (`fitness.py`)** | 5 | Kesin `-Mean(Expanded)`, `Exact Tuple` önbellek izolasyonu, ayna konumların önbellekte birleştirilmemesi, asimetrik `verify_best_move` kontrolü. | **5 Passed** |
| **GA Döngüsü, Entegrasyon ve Pilot (`genetic_algorithm.py`, `pilot.py`)** | 16 | `GAConfig` doğrulama, Elitism & `best_so_far`, `test` bölümü reddi, Validation tabanlı çoklu tohum seçimi, ağırlık JSON kalıcılığı, **AST modül izolasyonu**, çoklu derinlik, adil zamanlama ve grafik üretimi. | **16 Passed** |
| **Üye 3 Toplam (`tests/ga/test_ga.py`)** | **67** | **Tüm GA birim ve entegrasyon doğrulamaları** | **67 Passed / 0 Failed** |
| **Tüm Proje (`tests/`)** | **242** | **Üye 1 (59) + Üye 2 (116) + Üye 3 (67)** | **242 Passed / 0 Failed** |

---

## 8. Çalıştırma ve Yeniden Üretim Kılavuzu

Proje kök dizininden (`evolutionary-game-tree-expansion/`):

```powershell
# 1) GA testlerini ve tüm proje testlerini çalıştırma
.\.venv\Scripts\python.exe -m pytest tests\ga\test_ga.py -v
.\.venv\Scripts\python.exe -m pytest -v

# 2) Terminal oyun demosunu GA öncesi (DEFAULT_WEIGHTS) ve GA sonrası (D2) çalıştırma
.\.venv\Scripts\python.exe scripts\member3_ga\demo_play.py --weights default --depth 4
.\.venv\Scripts\python.exe scripts\member3_ga\demo_play.py --weights ga --depth 4

# 3) 5 algoritmalı kapsamlı kıyaslamayı sıfırdan çalıştırma
.\.venv\Scripts\python.exe scripts\member3_ga\run_comprehensive_benchmark.py
```

### Nihai Ağırlıkların Yeniden Eğitim Olmadan Doğrudan Kullanımı

```python
from src.game import ConnectFourGame
from src.ga import load_weights
from src.search import alphabeta_search, create_weighted_orderer

ga_weights = load_weights("artifacts/member3_ga/ga_final_weights.json")
ga_orderer = create_weighted_orderer(ga_weights)

game = ConnectFourGame()
result = alphabeta_search(game, depth=4, move_orderer=ga_orderer)
expanded_nodes = result.stats.visited_nodes - result.stats.evaluated_nodes
print(result.best_move, result.best_score, expanded_nodes)
```

### `D2 (seed = 101)` Ağırlıklarının Birebir Yeniden Üretimi (`diff = 0.0`)

```python
from src.ga import GAConfig, load_dataset, load_weights, run_ga

ds = load_dataset("artifacts/member3_ga/dataset_8d_60_30_45.json")
cfg = GAConfig(
    population_size=20,
    generations=20,
    search_depth=3,
    crossover_rate=0.8,
    mutation_rate=0.25,
    mutation_scale=0.15,
    tournament_size=3,
    elitism_count=2,
    derived_ratio=0.4,
    perturbation_scale=0.15,
    use_visited_tiebreak=True,
    verify_best_move_training=False,
    verify_best_move_final=True,
    seed=101,
)
result = run_ga(cfg, train_positions=ds.train, val_positions=ds.validation)
saved = load_weights("artifacts/member3_ga/ga_final_weights.json")
assert result.best_weights.to_vector() == saved.to_vector()
```

---

## 9. Sonuç ve Sonraki Aşamaya Geçiş

Aşama 8 (Genetic Algorithm ile Hamle Sıralama Optimizasyonu) teknik uygulama, 67/67 GA testi (`242/242` proje bütünü), kapsamlı kıyaslama deneyleri ve Türkçe akademik dokümantasyon açısından eksiksiz tamamlanmıştır. Nihai ağırlıklar (`artifacts/member3_ga/ga_final_weights.json`) ve tüm modüller, **Üye 4 (Experiments, Evaluation & UI Lead)** tarafından sistem entegrasyonu, arayüz bağlantısı ve nihai raporlama aşamalarında doğrudan kullanılmaya hazırdır.
