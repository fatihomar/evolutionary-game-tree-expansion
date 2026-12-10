# EvoSearch AI – Evrimsel Oyun Ağacı Arama Optimizasyonu
## Aşama 3: Mimari Tasarım (Architecture Design)

> **Belge Bilgileri**  
> **Proje Adı:** EvoSearch AI – Evolutionary Optimization of Game Tree Search  
> **Oyun Alanı:** Connect Four (6 Satır × 7 Sütun)  
> **Programlama Dili ve Test Aracı:** Python, `pytest`  
> **Ekip Yapısı:** 4 Üye  
> **Aşama Durumu:** Aşama 3 (Mimari Tasarım) — Aşama 4 (Oyun Motoru Geliştirme) öncesinde onay belgesi

---

## 1. Genel Mimari

**EvoSearch AI**, derin öğrenme (Deep Learning) veya yapay sinir ağları (Neural Networks) kullanmadan; klasik oyun ağacı arama algoritmalarını (**Minimax**, **Alpha-Beta Pruning**) ve evrimsel hesaplamayı (**Genetic Algorithm**) bir araya getiren **katmanlı ve modüler bir mimari (Layered Modular Architecture)** üzerine kurulmuştur.

Mimari tasarımın temel ilkeleri şunlardır:

1. **Tek Yönlü Bağımlılık (Unidirectional Dependency):** Üst katman modülleri alt katman modüllerinin genel arayüzlerini kullanabilir; ancak alt katmanlar üst katmanlara hiçbir şekilde bağımlı olamaz. Bu yapı döngüsel bağımlılıkları (circular dependencies) tamamen önler.
2. **Sorumlulukların Ayrılması (Separation of Concerns):** Oyun kuralları, arama algoritmaları, evrimsel optimizasyon ve deney/arayüz katmanları birbirinden tamamen izole edilmiştir.
3. **Kapsülleme ve Kararlı Arayüz Sözleşmesi (Encapsulation & Stable API Contract):** **Game Engine** modülü dahili veri yapılarını dış katmanlardan gizler ve diğer tüm modüllerle tek bir standart arayüz üzerinden etkileşir.
4. **Paralel Ekip Geliştirmeye Uygunluk:** Dört ekip üyesinin her biri kendi kaynak ve test klasöründe bağımsız çalışabilir; böylece Git sürüm kontrolünde birleştirme çakışmaları (merge conflicts) en aza indirilir.

Sistem dört ana mimari katmandan oluşur:

- **Katman 1 – Çekirdek Oyun Motoru (`src/game`):** Connect Four kuralları, tahta temsili, hareket yürütme/geri alma ve bitiş kontrolleri (Üye 1).
- **Katman 2 – Arama ve Hamle Sıralama (`src/search`):** Minimax, Alpha-Beta Pruning, sezgisel değerlendirme (Heuristic Evaluation), Move Ordering ve arama istatistikleri (Üye 2).
- **Katman 3 – Evrimsel Yapay Zekâ (`src/ga`):** Move Ordering ağırlıklarını optimize eden Genetic Algorithm bileşenleri (Üye 3).
- **Katman 4 – Deneyler, Değerlendirme ve Arayüz (`src/experiments`, `src/ui`):** Kıyaslama deneyleri, istatistiksel analiz (`pandas`), görselleştirme (`matplotlib`) ve kullanıcı arayüzü (Üye 4).

---

## 2. Proje Klasör Yapısı

Python modül yönetimi ve `pytest` test keşfi ile tam uyumlu olacak şekilde onaylanan proje klasör ve dosya yapısı aşağıda gösterilmiştir:

```text
evolutionary-game-tree-expansion/
│
├── docs/                              # Türkçe akademik dokümantasyon (Markdown)
│   ├── requirements_analysis.md       # Aşama 2: Gereksinim Analizi
│   ├── architecture_design.md         # Aşama 3: Mimari Tasarım
│   └── ...                            # Sonraki aşamaların dokümantasyonu ve final raporu
│
├── src/                               # Projenin kaynak kodları
│   ├── __init__.py
│   │
│   ├── game/                          # [Üye 1] Game Engine (Oyun Motoru)
│   │   ├── __init__.py                # Genel dışa aktarımlar (ConnectFourGame, sabitler, istisnalar)
│   │   ├── constants.py               # Oyun sabitleri (ROWS, COLS, CONNECT_N, EMPTY, PLAYER_1, PLAYER_2, GameStatus)
│   │   ├── exceptions.py              # Özel alan istisnaları (GameEngineError ve alt sınıfları)
│   │   ├── board.py                   # Board sınıfı (2D List, sütun yükseklikleri, yerçekimi, yerel kazanma kontrolü)
│   │   └── engine.py                  # ConnectFourGame sınıfı (oyun kuralları, make/undo, clone, durum yönetimi, API)
│   │
│   ├── search/                        # [Üye 2] Search Algorithms & Move Ordering
│   │   ├── __init__.py
│   │   ├── stats.py                   # Arama istatistikleri veri yapısı (visited_nodes, cutoffs, elapsed_time)
│   │   ├── evaluator.py               # Statik sezgisel değerlendirme (Heuristic Evaluation)
│   │   ├── move_ordering.py           # Statik ve GA ağırlıklı hamle sıralama (Move Ordering)
│   │   ├── minimax.py                 # Referans Minimax algoritması
│   │   └── alphabeta.py               # Move Ordering destekli Alpha-Beta Pruning algoritması
│   │
│   ├── ga/                            # [Üye 3] Genetic Algorithm (Evolutionary AI)
│   │   ├── __init__.py
│   │   ├── chromosome.py              # Move Ordering ağırlıklarının kromozom temsili
│   │   ├── fitness.py                 # Alpha-Beta sonuçlarına dayalı uygunluk (Fitness) değerlendirmesi
│   │   ├── operators.py               # Seçim (Selection), çaprazlama (Crossover) ve mutasyon (Mutation)
│   │   └── genetic_algorithm.py       # Ana evrim döngüsü ve yakınsama (Convergence) kaydı
│   │
│   ├── experiments/                   # [Üye 4] Experiments & Evaluation
│   │   ├── __init__.py
│   │   ├── positions.py               # Deneyler için sabit ve standart Connect Four test konumları
│   │   ├── runner.py                  # Minimax, Alpha-Beta, Statik Ordering ve GA Ordering kıyaslama çalıştırıcısı
│   │   └── analysis.py                # İstatistiksel tablolar (pandas) ve grafik üretimi (matplotlib)
│   │
│   └── ui/                            # [Üye 4] User Interface
│       ├── __init__.py
│       └── cli.py                     # Etkileşimli oyun arayüzü (İnsan–AI ve AI–AI)
│
├── tests/                             # pytest test paketi (src/ yapısını yansıtır)
│   ├── __init__.py
│   ├── game/                          # [Üye 1] Game Engine birim testleri
│   │   ├── test_board.py              # Tahta, yerçekimi ve kazanma kontrolü testleri
│   │   ├── test_engine.py             # Oyun kuralları, make/undo, clone ve beraberlik testleri
│   │   └── test_edge_cases.py         # Sınır durumları ve özel istisna testleri
│   ├── search/                        # [Üye 2] Arama ve eşdeğerlik testleri
│   │   ├── test_minimax.py
│   │   ├── test_alphabeta.py
│   │   ├── test_equivalence.py        # Search Equivalence doğrulama testleri
│   │   └── test_move_ordering.py
│   ├── ga/                            # [Üye 3] Genetic Algorithm birim testleri
│   │   └── test_ga.py
│   └── integration/                   # Modüller arası uçtan uca entegrasyon testleri
│       └── test_pipeline.py
│
├── results/                           # Deney çıktıları (CSV tabloları ve grafikler)
├── main.py                            # Arayüz veya deneyleri başlatmak için birleşik giriş noktası
├── pytest.ini                         # pytest yapılandırması (testpaths ve pythonpath ayarları)
├── requirements.txt                   # Proje Python bağımlılıkları
├── .gitignore                         # Git tarafından yok sayılan dosya ve klasörler
└── README.md                          # Proje genel tanıtım belgesi
```

### Klasör ve Dosya Sorumluluk Özeti

| Klasör / Dosya | Sorumlu | Temel Sorumluluk |
| :--- | :--- | :--- |
| **`src/game/`** | Üye 1 | Connect Four oyun motoru; diğer hiçbir `src/` modülüne bağımlı değildir. |
| **`src/search/`** | Üye 2 | Minimax, Alpha-Beta Pruning, Heuristic Evaluation, Move Ordering ve arama sayaçları. |
| **`src/ga/`** | Üye 3 | Move Ordering ağırlıklarını evrimleştiren Genetic Algorithm bileşenleri. |
| **`src/experiments/`** | Üye 4 | Kıyaslama deneyleri, veri toplama, istatistiksel analiz ve görselleştirme. |
| **`src/ui/`** | Üye 4 | Oyun kurallarını barındırmadan kullanıcı etkileşimini yöneten arayüz katmanı. |
| **`tests/`** | Tüm Ekip | Modül bazlı birim testleri ve modüller arası entegrasyon testleri (`pytest`). |
| **`results/`** | Üye 4 | Deney aşamasında üretilen CSV verileri ve Matplotlib grafikleri. |
| **`main.py` & `pytest.ini`** | Ortak | Uygulamanın birleşik giriş noktası ve `pytest` için tutarlı test/import yapılandırması. |
| **`docs/`** | Tüm Ekip | Aşamaların Türkçe akademik dokümantasyonu ve final raporu. |

---

## 3. Game Engine Architecture

**Üye 1 (Game Engine Lead)** sorumluluğundaki `src/game/` modülü için onaylanan sekiz temel mimari karar aşağıda belgelenmiştir:

### 3.1 Tahta Temsili (Board Representation)
- Oyun tahtası harici kütüphane bağımlılığı olmaksızın saf Python **2D List** (`6 × 7`) yapısıyla temsil edilecektir.
- Her hücre `EMPTY (0)`, `PLAYER_1 (1)` veya `PLAYER_2 (2)` tam sayı sabitlerinden birini taşır.

### 3.2 Koordinat Sistemi (Coordinate System)
- **Satırlar (`rows`):** `row = 0` tahtanın **en üst satırını**, `row = 5` ise **en alt satırını (tabanı)** temsil eder (`0 → 5` yukarıdan aşağıya).
- **Sütunlar (`columns`):** `col = 0` **en sol sütunu**, `col = 6` **en sağ sütunu** temsil eder (`0 → 6` soldan sağa; merkez sütun `col = 3`).
- Bu düzen, `2D List` bellekteki yerleşimi ile görsel tahta düzenini birebir eşleştirir; geçerli hamle kontrolü doğrudan `(row = 0, col)` hücresi üzerinden yapılır.

### 3.3 Hamle Geri Alma ve Durum Kopyalama (Undo Move vs State Cloning)
- **Arama Ağacı İçin Birincil Mekanizma – `Undo Move`:** Minimax ve Alpha-Beta Pruning aramalarında bellek ayırma maliyetini önlemek amacıyla yerinde hamle uygulama (`make_move`) ve `O(1)` zamanlı geri alma (`undo_move`) kullanılacaktır.
- **Tam Durum Geri Yükleme Kuralı:** `undo_move()` çağrısı, yalnızca son taşı kaldırmakla kalmayıp **tüm oyun durumu verilerini** (tahta hücresi, sütun yüksekliği `col_heights`, aktif oyuncu `current_player`, hamle geçmişi `move_history`, son hamle, hamle sayacı, oyun durumu `status` ve kazanan `winner`) hamleden önceki hâline birebir geri döndürmelidir.
- **Yardımcı Mekanizma – `clone()`:** Testler, deney kurulumları ve kullanıcı arayüzü için tamamen bağımsız bir **derin kopya (Deep Copy)** üreten `clone()` metodu sağlanacaktır. Kopyalanan nesne üzerinde yapılan değişiklikler orijinal durumu kesinlikle etkilemeyecektir.

### 3.4 Oyun Durumu Tasarımı (Game State Design)
Sorumluluklar iki sınıf arasında ayrılmıştır:
- **`Board` (`src/game/board.py`):** 6 × 7 `2D List` ızgarasını, her sütundaki taş sayısını tutan `col_heights` listesini (7 elemanlı), sınır kontrollerini, yerçekimiyle taş yerleştirme/kaldırma işlemlerini ve yerel kazanma kontrolünü yönetir.
- **`ConnectFourGame` (`src/game/engine.py`):** Oyun kurallarını ve yaşam döngüsünü yönetir; aktif oyuncuyu (`current_player`), hamle geçmişi yığınını (`move_history`), oyun durumunu (`status`), kazananı (`winner`), bitiş kilidini, `make_move`, `undo_move`, `clone` ve `reset` işlemlerini dış katmanlara tek bir arayüz olarak sunar.

### 3.5 Kazanma Kontrolü (Win Detection)
- **Yerel Kazanma Kontrolü (Local Win Detection):** Her geçerli hamleden sonra tüm tahtayı taramak yerine yalnızca son bırakılan taşın `(row, col)` koordinatından geçen **4 yön** kontrol edilir:
  1. Yatay (`Horizontal`)
  2. Dikey (`Vertical`)
  3. Pozitif Çapraz (`Positive Diagonal / ↗`)
  4. Negatif Çapraz (`Negative Diagonal / ↘`)
- Her eksende iki yöndeki ardışık eşleşen taşlar sayılır (`1 + ileri + geri >= 4`); böylece 4, 5, 6 veya 7 ardışık taş doğal olarak kazanma kabul edilir.
- **Erken Hamle Atlaması:** Matematiksel olarak 7. hamleden önce kazanma mümkün olmadığından, `move_count < 7` iken kazanma kontrolü atlanır.

### 3.6 Beraberlik Kontrolü (Draw Detection)
- Her hamle sonrasında kesin bir öncelik sırası uygulanır (**Win First, Then Draw**):
  1. Önce yerel kazanma kontrolü çalıştırılır; kazanan varsa oyun durumu `WIN_PLAYER_1` veya `WIN_PLAYER_2` olarak güncellenir.
  2. Yalnızca kazanan yoksa (`winner == EMPTY`) **ve** toplam hamle sayısı 42'ye ulaşmışsa (`move_count == 42`) oyun durumu `DRAW` ilan edilir.
- Böylece 42. hamlede oluşan kazanmalar kesinlikle beraberlik değil kazanma olarak değerlendirilir ve beraberlik kontrolü `O(1)` zaman karmaşıklığıyla tamamlanır.

### 3.7 Hata ve İstisna Yönetimi (Exception Handling)
- **Ayrıştırılmış Sözleşme:** `is_valid_move(col)` istisna fırlatmadan her zaman mantıksal değer (`bool`) döndürür; `make_move(col)` ise kural ihlallerinde özel alan istisnaları fırlatır.
- **Atomik Doğrulama (Atomic Validation):** Tüm doğrulama kontrolleri tahta üzerinde herhangi bir değişiklik yapılmadan önce gerçekleştirilir; hata durumunda oyun durumu bozulmaz.
- **Python'a Özel Güvenlik Kontrolleri:** Negatif indekslerin (`-1`) son sütuna sessizce erişmesi ve `bool` türünün `int` alt sınıfı olması nedeniyle tür/sınır doğrulamaları açıkça yapılır.
- **Özel İstisna Hiyerarşisi (`src/game/exceptions.py`):**
  - Temel istisna: `GameEngineError`
  - `InvalidColumnError` (`ValueError` türevi): Aralık dışı (`< 0` veya `> 6`) veya geçersiz türdeki sütun girdisi.
  - `ColumnFullError` (`ValueError` türevi): 6 taşla tamamen dolmuş sütuna hamle girişimi.
  - `InvalidCoordinateError` (`ValueError` türevi): `get_cell(row, col)` sorgusunda geçersiz satır veya sütun indeksi.
  - `GameOverError` (`RuntimeError` türevi): Kazanma veya beraberlik ile bitmiş oyunda yeni hamle girişimi.
  - `EmptyHistoryError` (`RuntimeError` türevi): Hiç hamle yapılmamışken `undo_move()` çağrısı.

### 3.8 Oyun Motoru Arayüz Sözleşmesi (Game Engine API Contract)
- Dış modüller yalnızca `ConnectFourGame` sınıfı, paylaşılan sabitler, `GameStatus` ve özel istisnalar üzerinden oyun motoruyla iletişim kurar; `Board` sınıfının dahili alanlarına doğrudan erişim yasaktır.

---

## 4. API Contract

### 4.1 Paylaşılan Sabitler ve `GameStatus` (`src/game/constants.py`)
- **Tahta ve Kural Sabitleri:**
  - `ROWS = 6`
  - `COLS = 7`
  - `CONNECT_N = 4`
- **Hücre ve Oyuncu Sabitleri:**
  - `EMPTY = 0`
  - `PLAYER_1 = 1`
  - `PLAYER_2 = 2`
- **Oyun Durumu Numaralandırması (`GameStatus` Enum):**
  - `IN_PROGRESS` — Oyun devam ediyor.
  - `WIN_PLAYER_1` — 1. oyuncu kazandı.
  - `WIN_PLAYER_2` — 2. oyuncu kazandı.
  - `DRAW` — Tahta doldu ve kazanan yok.

### 4.2 `ConnectFourGame` Genel Metot Sözleşmesi (`src/game/engine.py`)

| Metot Adı | Girdiler (Inputs) | Çıktılar (Outputs) | Davranış ve Sözleşme |
| :--- | :--- | :--- | :--- |
| **`reset`** | `starting_player` *(isteğe bağlı, varsayılan `PLAYER_1`)* | `None` | Tahtayı, sütun yüksekliklerini, geçmişi, kazananı ve durumu tamamen sıfırlar. |
| **`get_legal_moves`** | — | `list[int]` | Oynanabilir sütunları artan sabit sırada (`0..6`) döndürür; oyun bittiyse `[]` döndürür. |
| **`is_valid_move`** | `col: int` | `bool` | İstisna fırlatmadan hamlenin geçerli olup olmadığını döndürür (bitiş, tür, aralık ve sütun doluluğu kontrolü). |
| **`make_move`** | `col: int` | `tuple[int, int]` | Geçerli hamleyi yerçekimi kuralıyla uygular, durumu ve aktif oyuncuyu günceller, yerleşilen `(row, col)` bilgisini döndürür; geçersiz hamlede ilgili özel istisnayı fırlatır. |
| **`undo_move`** | — | `tuple[int, int]` | Son hamleyi geri alır, tüm oyun durumu alanlarını hamle öncesine eksiksiz döndürür ve kaldırılan `(row, col)` bilgisini döndürür; geçmiş boşsa `EmptyHistoryError` fırlatır. |
| **`clone`** | — | `ConnectFourGame` | Tahta ve tüm durum verilerinin tamamen bağımsız bir derin kopyasını (Deep Copy) döndürür. |
| **`get_cell`** | `row: int, col: int` | `int` | Belirtilen hücrenin değerini (`EMPTY`, `PLAYER_1`, `PLAYER_2`) döndürür; geçersiz koordinatta `InvalidCoordinateError` fırlatır. |
| **`get_board_copy`** | — | `list[list[int]]` | 6 × 7 tahtanın güvenli bir kopyasını döndürür (dışarıdan dahili tahtanın bozulmasını engeller). |
| **`get_current_player`** | — | `int` | Sıradaki aktif oyuncuyu (`PLAYER_1` veya `PLAYER_2`) döndürür. |
| **`get_status`** | — | `GameStatus` | Mevcut oyun durumunu döndürür. |
| **`get_winner`** | — | `int` | Kazanan oyuncuyu (`PLAYER_1` veya `PLAYER_2`) veya kazanan yoksa `EMPTY` döndürür. |
| **`is_terminal`** | — | `bool` | Oyun kazanma veya beraberlik ile sona erdiyse `True`, devam ediyorsa `False` döndürür. |
| **`is_draw`** | — | `bool` | Yalnızca oyun beraberlikle bittiyse `True` döndürür. |
| **`get_move_count`** | — | `int` | Oynanan toplam hamle sayısını (`0..42`) döndürür. |
| **`get_last_move`** | — | `tuple[int, int] \| None` | Son bırakılan taşın `(row, col)` koordinatını, henüz hamle yoksa `None` döndürür. |

---

## 5. Team Responsibilities

Proje sorumlulukları, modül sınırlarıyla birebir örtüşecek şekilde 4 ekip üyesi arasında paylaşılmıştır:

| Üye | Rol | Sorumlu Olduğu Modüller | Sorumluluk Sınırları |
| :--- | :--- | :--- | :--- |
| **Üye 1** | **Game Engine Lead** | `src/game/`, `tests/game/` | Tahta temsili, koordinat sistemi, geçerli hamleler, `make_move`/`undo_move`, `clone`, kazanma/beraberlik kontrolü, istisna yönetimi, API sözleşmesi ve kapsamlı motor birim testleri. Arama veya GA mantığı içermez. |
| **Üye 2** | **Search Algorithms Lead** | `src/search/`, `tests/search/` | Minimax, Alpha-Beta Pruning, statik sezgisel değerlendirme (Heuristic Evaluation), Move Ordering, arama sayaçları (`SearchStats`) ve Search Equivalence testleri. Oyun kurallarını yeniden yazmaz; `src/game/` arayüzünü kullanır. |
| **Üye 3** | **Evolutionary AI (GA) Lead** | `src/ga/`, `tests/ga/` | Move Ordering ağırlıkları için kromozom temsili, uygunluk (Fitness) fonksiyonu, seçim/çaprazlama/mutasyon operatörleri, evrim döngüsü ve yakınsama takibi. Doğrudan oyun kurallarına müdahale etmez. |
| **Üye 4** | **Evaluation, Experiments & UI Lead** | `src/experiments/`, `src/ui/`, `results/` | Kıyaslama deneylerinin çalıştırılması, standart test konumlarının yönetimi, `pandas` ve `matplotlib` ile istatistiksel analiz/grafikler, kullanıcı arayüzü ve final entegrasyonu. |

**Ortak Sorumluluklar:** Mimari sözleşmeye uyum, `tests/integration/` testlerinin doğrulanması, GitHub Pull Request incelemeleri ve Türkçe akademik dokümantasyonun tutarlılığı.

---

## 6. Module Dependencies & Integration

### 6.1 Katmanlı Bağımlılık Akışı

```text
Katman 4:   src/experiments  &  src/ui      (Üye 4 – Evaluation & Integration)
                    │              │
                    ▼              ▼
Katman 3:       src/ga                      (Üye 3 – Evolutionary AI)
                    │
                    ▼
Katman 2:     src/search                    (Üye 2 – Search Algorithms)
                    │
                    ▼
Katman 1:      src/game                     (Üye 1 – Game Engine)  [Bağımlılık: YOK]
```

### 6.2 Modüller Arası Entegrasyon Noktaları

1. **Game Engine (`src/game`) ↔ Search Algorithms (`src/search`):**
   - Arama algoritmaları her düğümde `is_terminal()` ve `get_winner()` ile uç durum kontrolü yapar.
   - Maksimum derinlikte (`depth == 0`) `evaluator.py`, oyun tahtasını `get_cell(r, c)` veya `get_board_copy()` aracılığıyla salt okunur şekilde puanlar.
   - `get_legal_moves()` ile elde edilen sütun listesi `move_ordering.py` üzerinden sıralanır.
   - Her aday hamle için sırasıyla `make_move(col)` → özyinelemeli arama → `undo_move()` döngüsü çalıştırılır (Alpha-Beta budaması gerçekleşse dahi `undo_move()` çağrısının eksiksiz yapılması garanti edilir).

2. **Search Algorithms (`src/search`) ↔ Evolutionary AI (`src/ga`):**
   - `src/ga/chromosome.py`, Move Ordering için kullanılan ağırlık vektörünü tanımlar ve `src/search/move_ordering.py` ile `src/search/alphabeta.py` modüllerine girdi olarak sağlar.
   - `src/ga/fitness.py`, her kromozomun performansını standart test konumları üzerinde Alpha-Beta çalıştırıp dönen `SearchStats` (özellikle ziyaret edilen düğüm sayısı ve budama verimliliği) verilerine göre hesaplar.

3. **Tüm Modüller ↔ Evaluation, Experiments & UI (`src/experiments`, `src/ui`):**
   - `experiments/runner.py`, Minimax, temel Alpha-Beta, Statik Move Ordering destekli Alpha-Beta ve GA Move Ordering destekli Alpha-Beta algoritmalarını karşılaştırırken her test konumundan `game.clone()` ile bağımsız kopyalar üretir.
   - Böylece **Search Equivalence** doğrulaması **aynı arama derinliği, aynı değerlendirme fonksiyonu ve aynı test koşulları** altında adil ve tekrarlanabilir biçimde yürütülür.
   - `ui/cli.py`, kullanıcı girişlerini doğrulamak için `is_valid_move()`, hamle uygulamak için `make_move()` kullanır ve özel istisnaları (`InvalidColumnError`, `ColumnFullError`, `GameOverError`) yakalayarak kullanıcıya anlaşılır geri bildirim verir.

---

## 7. Technical Decisions

Aşama 3 kapsamında alınan tüm mimari kararların gerekçeleri ve elenen alternatifleri aşağıdaki tabloda özetlenmiştir:

| Karar Alanı | Seçilen Çözüm | Elenen Alternatifler | Seçim Gerekçesi |
| :--- | :--- | :--- | :--- |
| **Board Representation** | **2D List (`6 × 7`)** | `NumPy Array`, `Bitboard` | 42 hücrelik küçük tahtada saf Python listesi tekil hücre erişiminde NumPy'ın sarmalama (overhead) maliyetinden kaçınır; harici bağımlılık gerektirmez; Bitboard'a kıyasla 4 kişilik ekipte geliştirme, Heuristic yazımı ve `pytest` testi çok daha sade ve güvenilirdir. |
| **Coordinate System** | **`row = 0` Üst, `row = 5` Alt; `col = 0..6` Sol→Sağ** | `row = 0` Alt (Bottom-Up) | `2D List` yapısı ile görsel tahta düzenini birebir örtüştürür; hata ayıklama, test yazımı ve arayüz gösteriminde ters çevirme (mental flip) hatalarını önler. |
| **Backtracking & State Isolation** | **Arama için `Undo Move` + Yardımcı `clone()` (Deep Copy)** | Sadece `Clone` veya Sadece `Undo` | `Undo Move` arama ağacında `O(1)` hız ve sıfır nesne tahsisi sağlarken, `clone()` deneylerde, testlerde ve GA değerlendirmelerinde tam yalıtılmış durum kopyaları sunar. |
| **Game State Design** | **`Board` + `ConnectFourGame` Ayrımı (`col_heights` & `move_history` ile)** | Tek Birleşik Sınıf (Monolithic Class) | Tek sorumluluk ilkesini korur, tahta mekaniği ile oyun yaşam döngüsünü ayrıştırır; `col_heights` ve `move_history` sayesinde hamle uygulama ve geri alma `O(1)` olurken dış katmanlara tek bir temiz arayüz sunulur. |
| **Win Detection** | **Local Win Detection (Son Hamle Çevresinde 4 Yön) + `< 7` Hamle Atlaması** | Her Hamlede Full Board Scan (69 Pencere) | Kazanma yalnızca son bırakılan taş üzerinden oluşabileceğinden `O(1)` sabit maliyetle çalışır, 4/5/6/7 ardışık taşları doğal olarak yakalar ve arama performansını korur. |
| **Draw Detection** | **Win First, Then `move_count == 42`** | Üst Satırı Döngüyle Tarama | 42. hamlede oluşan kazanmanın beraberliğe üstün gelmesini garanti eder ve döngüsüz `O(1)` kontrol sağlar. |
| **Exception Handling** | **`GameEngineError` Altında Özel Alan İstisnaları + `is_valid_move` İçin `bool`** | Sessiz Hata Dönüşleri veya Yalnızca Ham `ValueError` | Sessiz durum bozulmalarını ve Python'daki negatif indeks (`-1`) / `bool` tuzaklarını engeller; testlerin ve arayüzün hata türlerini net biçimde ayırt etmesini sağlar. |
| **Proje Yapısı** | **Katmanlı `src/` (`game`, `search`, `ga`, `experiments`, `ui`) + Eşleşen `tests/` + `pytest.ini`** | Düz (Flat) Tek Klasör Yapısı | Dört ekip üyesinin paralel çalışmasını kolaylaştırır, Git çakışmalarını azaltır, döngüsel bağımlılıkları engeller ve `pytest` ile modül bazlı test yürütmeyi standartlaştırır. |
