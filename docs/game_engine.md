# EvoSearch AI – Evrimsel Oyun Ağacı Arama Optimizasyonu
## Aşama 4: Connect Four Oyun Motoru Uygulaması (Game Engine Implementation)

> **Belge Bilgileri**  
> **Proje Adı:** EvoSearch AI – Evolutionary Optimization of Game Tree Search  
> **Aşama:** Aşama 4 – Connect Four Oyun Motoru (Üye 1 – Game Engine Lead)  
> **Programlama Dili ve Test Ortamı:** Python 3.13.7, `pytest 9.2.0` (`.venv` sanal ortamı)  
> **Test Sonucu:** 59 / 59 Başarılı (`59 passed, 0 failed` – 0.18s)  
> **Durum:** Uygulama ve birim testleri tamamlandı — inceleme ve GitHub onayı bekleniyor

---

## 1. Aşama Özeti ve Kapsam

Aşama 4 kapsamında, Aşama 2 (`docs/requirements_analysis.md`) ve Aşama 3 (`docs/architecture_design.md`) belgelerinde onaylanan tüm gereksinimler ve sekiz temel mimari karar doğrultusunda **Connect Four Game Engine** modülü saf Python ile geliştirilmiş ve `pytest` birim testleriyle doğrulanmıştır.

Bu aşamada yalnızca **Üye 1 (Game Engine)** kapsamındaki çekirdek oyun katmanı (`src/game/`) ve ilgili birim test paketi (`tests/game/`) oluşturulmuştur. Üst katmanlara (`src/search`, `src/ga`, `src/experiments`, `src/ui`) veya üçüncü parti kütüphanelere (`numpy`, `pandas`, `matplotlib`) çalışma zamanında **sıfır bağımlılık** korunmuştur.

---

## 2. Uygulanan Modüller ve Dosya Yapısı

### 2.1 Çekirdek Oyun Motoru (`src/game/`)

| Dosya | Sorumluluk |
| :--- | :--- |
| **`src/game/constants.py`** | Tahta boyutları (`ROWS = 6`, `COLS = 7`, `CONNECT_N = 4`), hücre/oyuncu sabitleri (`EMPTY = 0`, `PLAYER_1 = 1`, `PLAYER_2 = 2`) ve `GameStatus` numaralandırması (`IN_PROGRESS`, `WIN_PLAYER_1`, `WIN_PLAYER_2`, `DRAW`). |
| **`src/game/exceptions.py`** | `GameEngineError` temel istisnası ve beş özel alan istisnası: `InvalidColumnError`, `ColumnFullError`, `InvalidCoordinateError` (`ValueError` türevleri) ile `GameOverError`, `EmptyHistoryError` (`RuntimeError` türevleri). |
| **`src/game/board.py`** | `Board` sınıfı: 6 × 7 `2D List` ızgara temsili, `col_heights` yönetimi, sınır/tür doğrulama, yerçekimiyle taş bırakma (`drop_disc`), yalnızca sütundaki son taşı kaldırma (`remove_top_disc`), yerel kazanma kontrolü (`check_win_at`), `get_grid_copy()` ve `clone()`. |
| **`src/game/engine.py`** | `ConnectFourGame` sınıfı: ekip genelinde kullanılan tek genel arayüz; oyun yaşam döngüsü, aktif oyuncu yönetimi, `move_history` yığını, `move_count` sahipliği, kazanma/beraberlik öncelik sırası, `make_move`, `undo_move`, `clone` ve tüm 15 API sözleşmesi metodu. |
| **`src/game/__init__.py`** | `__all__` aracılığıyla yalnızca onaylı genel arayüzün (`ConnectFourGame`, sabitler, `GameStatus`, özel istisnalar) dışa aktarılması; dahili `Board` sınıfının kapsüllenmesi. |

### 2.2 Paket Yapılandırması ve Test Dosyaları
- **`pytest.ini`:** `testpaths = tests` ve `pythonpath = .` ayarlarıyla tutarlı test keşfi ve modül içe aktarımı sağlar.
- **`src/__init__.py`, `tests/__init__.py`, `tests/game/__init__.py`:** Python paket yapısını tanımlar.
- **`tests/game/test_board.py`, `tests/game/test_engine.py`, `tests/game/test_edge_cases.py`:** Toplam 59 birim ve sınır durum testini içerir.

---

## 3. Uygulama Detayları ve Mimari Uyumluluk

Aşama 3'te kararlaştırılan tüm teknik ilkeler kod düzeyinde birebir uygulanmıştır:

1. **Tahta Temsili ve Koordinat Sistemi:**  
   `Board` sınıfı, `row = 0` en üst satır ve `row = 5` taban satırı olacak şekilde 6 × 7 saf Python `2D List` kullanır; sütunlar soldan sağa `0..6` olarak indekslenir.
2. **Yerçekimi ve `col_heights` Yönetimi:**  
   Her sütundaki mevcut taş sayısı 7 elemanlı `_col_heights` listesinde tutulur. Yeni bırakılan taşın hedef satırı `row = ROWS - 1 - _col_heights[col]` formülüyle `O(1)` zaman karmaşıklığında hesaplanır. `remove_top_disc(col)` yalnızca sütundaki en üst (son eklenen) taşı kaldırır ve yerçekimi tutarlılığını korur.
3. **`move_count` Sahipliği:**  
   `Board` sınıfı içinde ayrı bir `move_count` sayacı tutulmaz; hamle sayısı yalnızca `ConnectFourGame` içinde `len(self._move_history)` üzerinden hesaplanarak olası senkronizasyon hataları önlenir.
4. **Yerel Kazanma Kontrolü (Local Win Detection) ve Erken Atlatma:**  
   Matematiksel olarak 7. hamleden önce kazanma mümkün olmadığından `move_count < 7` iken `check_win_at()` çağrılmaz. 7. hamleden itibaren yalnızca son bırakılan `(row, col)` hücresinden geçen 4 eksen (yatay, dikey, pozitif çapraz `/`, negatif çapraz `\`) çift yönlü sayılarak `1 + ileri + geri >= 4` kontrolü yapılır; böylece 4, 5, 6 ve 7 ardışık taş doğal olarak kazanma sayılır.
5. **Beraberlik Kontrolü ve Kazanma Önceliği:**  
   Her hamlede önce kazanma kontrolü yapılır. Kazanma gerçekleşmezse ve toplam hamle sayısı 42'ye ulaşmışsa `GameStatus.DRAW` atanır. Bu sayede 42. hamlede oluşan kazanmalar kesinlikle beraberlik değil galibiyet olarak işlenir. Oyun bittiğinde (`WIN` veya `DRAW`) aktif oyuncu değiştirilmez.
6. **Geri Alma (`undo_move`) ve Derin Kopyalama (`clone`):**  
   - `undo_move()` son `(row, col, player)` kaydını `_move_history` yığınından çıkarır, `Board.remove_top_disc(col)` ile taşı ve sütun yüksekliğini geri alır; ayrıca `_current_player`, `_status` (`IN_PROGRESS`) ve `_winner` (`EMPTY`) alanlarını hamleden önceki hâline eksiksiz döndürür.
   - `clone()` ise hem `Board` (`_grid` ve `_col_heights`) hem de `ConnectFourGame` (`_move_history` ve durum alanları) için tamamen bağımsız bir derin kopya (Deep Copy) üretir.
7. **Atomik Doğrulama ve Python Güvenlik Kontrolleri:**  
   - `is_valid_move(col)` geçersiz girdilerde asla istisna fırlatmadan her zaman `bool` döndürür.
   - `make_move(col)` herhangi bir tahta değişikliği yapmadan önce bitiş durumunu (`GameOverError`), sütun türü ve aralığını (`InvalidColumnError`) ve sütun doluluğunu (`ColumnFullError`) doğrular.
   - Python'da negatif indekslerin (`-1`) son sütuna erişmesini ve `bool` türünün `int` alt sınıfı olarak kabul edilmesini engellemek için katı tam sayı doğrulaması (`isinstance(v, int) and not isinstance(v, bool)`) uygulanmıştır.

---

## 4. API Sözleşmesi Doğrulaması

`src/game/__init__.py` üzerinden dışa aktarılan genel arayüz ve `ConnectFourGame` sınıfının 15 genel metodu, `docs/architecture_design.md` (Bölüm 4) ile birebir eşleşmektedir:

- **Dışa Aktarılan Sabitler ve Enum:** `ROWS`, `COLS`, `CONNECT_N`, `EMPTY`, `PLAYER_1`, `PLAYER_2`, `GameStatus`
- **Dışa Aktarılan İstisnalar:** `GameEngineError`, `InvalidColumnError`, `ColumnFullError`, `InvalidCoordinateError`, `GameOverError`, `EmptyHistoryError`
- **Genel Sınıf:** `ConnectFourGame` *(dahili `Board` sınıfı `__all__` dışındadır)*
- **Onaylı 15 Metot:** `reset`, `get_legal_moves`, `is_valid_move`, `make_move`, `undo_move`, `clone`, `get_cell`, `get_board_copy`, `get_current_player`, `get_status`, `get_winner`, `is_terminal`, `is_draw`, `get_move_count`, `get_last_move`

---

## 5. Test Stratejisi ve Sonuç Analizi

Test paketi `.venv` sanal ortamında `python -m pytest -v` komutuyla çalıştırılmış ve **59 testin tamamı 0.18 saniyede hatasız geçmiştir**.

| Test Dosyası | Test Sayısı | Kapsanan Temel Senaryolar | Sonuç |
| :--- | :---: | :--- | :---: |
| **`tests/game/test_board.py`** | 17 | Başlangıç 6 × 7 durumu, `Board` içinde `move_count` bulunmaması, yerçekimi ve `col_heights`, yalnızca son taşın kaldırılması, her iki oyuncu için 4 yönde kazanma, kenar/köşe ve 5–6–7'li kazanmalar, yanlış pozitiflerin (`XX_XX`, karışık taşlar) önlenmesi, kopya bağımsızlığı, sınır doğrulama. | **17 Passed** |
| **`tests/game/test_engine.py`** | 9 | `__all__` ve 15 metotluk API sözleşmesi doğrulaması, `reset()`, sıra değişimi ve geçerli hamleler, 7. hamleden önce `check_win_at` çağrısının atlanması (`monkeypatch` ile doğrulandı), 42. hamlede beraberlik ve geri alma, kazanma sonrası tam durum geri yükleme (`undo_move`), `clone()` / `get_board_copy()` bağımsızlığı, 3 derinlikli arama ağacı ve erken budama (`make_move`/`undo_move`) simülasyonu, AST tabanlı sıfır dış bağımlılık kontrolü. | **9 Passed** |
| **`tests/game/test_edge_cases.py`** | 33 | Aralık dışı (`-1`, `-5`, `7`, `100`) ve geçersiz türde (`None`, `bool`, `float`, `str`, `list`) sütunlar, dolu sütuna hamle, oyun bittikten sonra hamle, geçersiz `get_cell` koordinatları, boş tahtada `undo_move()`, geçersiz `starting_player`, **42. hamlede kazanmanın beraberliğe önceliği**, tek hamlede çift yönlü eşzamanlı kazanma, kısa köşe çaprazları (3'lü) ve determinizm. | **33 Passed** |
| **Toplam** | **59** | **Tüm fonksiyonel gereksinimler, sınır durumları ve arama ağacı uyumluluğu** | **59 Passed / 0 Failed** |

### Analiz Özeti
- **Arama Algoritmalarına Hazırlık:** 3 derinlikli özyinelemeli ağaç gezintisi (100+ düğüm ve erken çıkış/budama simülasyonu) sonunda tahta, aktif oyuncu, hamle sayacı, son hamle ve oyun durumu başlangıç değerleriyle birebir örtüşmüştür. Bu sonuç, motorun Aşama 5 (Minimax) ve Aşama 6 (Alpha-Beta Pruning) için güvenilir ve yan etkisiz olduğunu doğrular.
- **Kapsülleme ve Bağımsızlık:** AST tabanlı statik içe aktarma testi, `src/game/` içindeki hiçbir dosyanın üst katman modüllerini veya harici kütüphaneleri içe aktarmadığını doğrulamıştır.

---

## 6. Sonuç ve Sonraki Aşamaya Geçiş

Aşama 4 (Connect Four Game Engine) teknik uygulama, doğrulama testleri ve akademik dokümantasyon açısından tamamlanmıştır. İnceleme onayının ve kalan yapılandırma/dokümantasyon dosyalarının GitHub'a aktarılmasının ardından, proje **Aşama 5: Minimax Algoritması** aşamasına geçmeye hazırdır.
