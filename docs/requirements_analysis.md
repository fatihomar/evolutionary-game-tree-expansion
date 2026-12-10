# EvoSearch AI – Evrimsel Oyun Ağacı Arama Optimizasyonu
## Aşama 2: Gereksinim Analizi (Requirements Analysis)

> **Belge Bilgileri**  
> **Proje Adı:** EvoSearch AI – Evolutionary Optimization of Game Tree Search  
> **Oyun Alanı:** Connect Four (6 Satır × 7 Sütun)  
> **Programlama Dili:** Python  
> **Ekip Yapısı:** 4 Üye  
> **Kapsam Odağı:** Üye 1 – Oyun Motoru (Game Engine) Gereksinim Analizi ve Genel Proje Planı  
> **Aşama Durumu:** Aşama 2 (Gereksinim Analizi) — Mimari Tasarım (Aşama 3) öncesinde onay belgesi

---

## 1. Proje Tanımı

**EvoSearch AI – Evolutionary Optimization of Game Tree Search**, iki oyunculu, deterministik ve tam bilgili (perfect-information) bir strateji oyunu olan **Connect Four** (6 satır × 7 sütun) üzerinde oyun ağacı arama performansını artırmayı hedefleyen bir yapay zekâ araştırma ve geliştirme projesidir.

Projenin temel yaklaşımı, klasik **Minimax** ve **Alpha-Beta Pruning** (Alfa-Beta Budama) algoritmalarında arama verimliliğini doğrudan belirleyen **Move Ordering** (Hamle Sıralama) mekanizmasını, bir **Genetic Algorithm** (Genetik Algoritma – GA) kullanarak evrimsel olarak optimize etmektir. Sistem, Python programlama dili kullanılarak 4 kişilik bir ekip tarafından modüler biçimde geliştirilecektir.

---

## 2. Problem Tanımı

Connect Four oyununda standart 6 × 7 boyutlu oyun tahtası, arama derinliği arttıkça üstel olarak büyüyen geniş bir oyun ağacı (game tree) oluşturur. Klasik **Minimax** algoritması tüm dalları incelediği için derin aramalarda yüksek hesaplama maliyeti üretir. **Alpha-Beta Pruning** algoritması ise sonucu etkilemeyecek dalları budayarak arama alanını önemli ölçüde daraltır; ancak bu budamanın etkinliği, çocuk düğümlerin hangi sırayla incelendiğine (**Move Ordering**) doğrudan bağlıdır.

- Hamleler kötü bir sırada incelendiğinde Alpha-Beta Pruning beklenen budama oranına ulaşamaz ve ziyaret edilen düğüm sayısı (visited nodes) yüksek kalır.
- Sabit ve elle belirlenmiş (static/hand-crafted) hamle sıralama kuralları farklı oyun konumlarında her zaman en iyi budama performansını sağlamayabilir.
- Bu nedenle, derin öğrenme (Deep Learning) veya yapay sinir ağları (Neural Networks) kullanmadan, **Genetic Algorithm** ile hamle sıralama parametrelerinin/ağırlıklarının evrimsel olarak optimize edilmesi ve bu optimizasyonun güvenilir, hızlı ve hatasız bir **Game Engine** (Oyun Motoru) altyapısı üzerinde deneysel olarak doğrulanması gerekmektedir.

---

## 3. Projenin Amaçları

Projenin temel akademik ve teknik amaçları şunlardır:

1. **Güvenilir Oyun Motoru Geliştirme:** Connect Four kurallarını eksiksiz, deterministik ve test edilebilir biçimde uygulayan bağımsız bir **Game Engine** oluşturmak.
2. **Klasik Arama Algoritmalarının Uygulanması:** Aynı oyun motoru üzerinde **Minimax**, **Alpha-Beta Pruning** ve **Move Ordering** mekanizmalarını gerçekleştirmek.
3. **Evrimsel Hamle Sıralama Optimizasyonu:** **Genetic Algorithm** kullanarak Alpha-Beta Pruning içindeki Move Ordering stratejisini optimize etmek ve ziyaret edilen düğüm sayısını azaltarak budama verimliliğini artırmak.
4. **Deneysel Karşılaştırma ve Analiz:** Minimax, temel Alpha-Beta Pruning, sabit Move Ordering destekli Alpha-Beta ve GA ile optimize edilmiş Move Ordering destekli Alpha-Beta yaklaşımlarını objektif metriklerle karşılaştırmak.
5. **Akademik Dokümantasyon ve Sunum:** Her aşamayı düzenli test, analiz, Türkçe akademik dokümantasyon ve GitHub sürüm kontrolü disipliniyle tamamlamak.

---

## 4. Proje Kapsamı ve Sınırlamaları

### 4.1 Proje Kapsamı
- **Oyun:** Standart Connect Four (6 satır × 7 sütun, toplam 42 hücre).
- **Teknoloji:** Python (sanal ortam `.venv` içinde `numpy`, `pandas`, `matplotlib`, `pytest` kütüphaneleri).
- **Algoritmalar:** Minimax, Alpha-Beta Pruning, statik sezgisel değerlendirme (Heuristic Evaluation), Move Ordering ve Genetic Algorithm.
- **Doğrulama:** Birim testleri (`pytest`), deneysel kıyaslamalar, istatistiksel analiz ve görselleştirme.
- **Arayüz ve Raporlama:** Temel etkileşimli arayüz (CLI veya uygun arayüz) ve nihai akademik proje raporu.

### 4.2 Proje Sınırlamaları
- **Deep Learning ve Neural Networks Kullanılmayacaktır:** Proje tamamen klasik oyun ağacı arama ve evrimsel hesaplama (Genetic Algorithm) teknikleriyle sınırlıdır.
- **Standart Kurallar Dışına Çıkılmayacaktır:** Farklı tahta boyutları veya alternatif Connect Four varyantları bu projenin kapsamı dışındadır.
- **Tasarım Kararlarının Zamanlaması:** Dahili veri yapısı seçimi (ör. 2D liste, NumPy dizisi veya bitboard), koordinat ekseni yönü ve durum geri alma mekanizması (**Undo** veya **Clone**) bu aşamada kesinleştirilmeyecek; **Aşama 3 (Architecture Design)** kapsamında karara bağlanacaktır.

---

## 5. Fonksiyonel Gereksinimler

Bu bölümde, özellikle **Üye 1 (Game Engine Lead)** sorumluluğundaki **Connect Four Game Engine** modülünün fonksiyonel gereksinimleri ayrıntılı olarak tanımlanmıştır.

### 5.1 Tahta Temsili (Board Representation)
- **Boyut:** Oyun motoru, tam olarak **6 satır × 7 sütun** (42 ayrık hücre) boyutunda standart bir Connect Four ızgarasını temsil etmelidir.
- **Hücre Durumları:** Her hücre, birbirini dışlayan tam olarak üç durumdan birine sahip olmalıdır:
  - `EMPTY` (boş hücre)
  - `PLAYER_1` (1. oyuncu taşı)
  - `PLAYER_2` (2. oyuncu taşı)
- **Koordinat Sistemi:** Satırlar (`0..5`) ve sütunlar (`0..6`) için tek anlamlı ve belgelenmiş bir indeksleme kuralı tanımlanmalıdır (satır `0` değerinin en üst mü yoksa en alt mı olduğu Mimari Tasarım aşamasında kesinleştirilecektir).
- **Durum Üst Verisi (State Metadata):** Oyun durumu; sıradaki aktif oyuncuyu (`current player`), hamle sayısını (veya son oynanan hamleyi) ve oyunun bitiş durumuna (**Terminal State**) ulaşıp ulaşmadığını tutmalıdır.

### 5.2 Geçerli Hamlelerin Üretilmesi (Legal Moves Generation)
- Oyun motoru, herhangi bir geçerli oyun tahtası durumunda oynanabilir sütunların tam kümesini döndürmelidir.
- Bir sütunun `c ∈ {0, 1, 2, 3, 4, 5, 6}` geçerli (legal) kabul edilebilmesi için şu iki koşulun **birlikte** sağlanması gerekir:
  1. Oyun henüz bir bitiş durumuna (`WIN` veya `DRAW`) ulaşmamış olmalıdır.
  2. `c` sütununun en üst hücresi `EMPTY` olmalıdır (yani sütunda 6'dan az taş bulunmalıdır).
- **Deterministik Sıralama:** Geçerli hamleler her zaman öngörülebilir ve sabit bir temel sırada (ör. artan sütun indeksi `0 → 6`) döndürülmelidir; böylece üst katmandaki **Move Ordering** bileşeni bu listeyi tekrarlanabilir biçimde yeniden sıralayabilir.

### 5.3 Hamle Uygulama ve Yerçekimi Kuralı (Execute Move & Gravity Rule)
- Bir hamle uygulandığında, aktif oyuncunun taşı seçilen `c` sütununa bırakılmalıdır.
- **Yerçekimi Kısıtı (Gravity Constraint):** Bırakılan taş, `c` sütunundaki **en alttaki boş satıra** yerleşmelidir (taşlar havada kalamaz ve mevcut taşların üzerine yazılamaz).
- **Durum Geçişi (State Transition):** Geçerli bir hamle sonrasında:
  - Hedef hücre `EMPTY` durumundan aktif oyuncunun kimliğine dönüşür.
  - Oyun sona ermediyse aktif oyuncu sırası değişir (`PLAYER_1 ↔ PLAYER_2`).
  - Hamle sayacı ve ilgili hamle kaydı doğru biçimde güncellenir.
- **Geçersiz Hamle Yönetimi:** Aralık dışı sütun, dolu sütun veya oyun bittikten sonra hamle yapma girişimleri, mevcut oyun durumunu bozmadan açık ve kontrollü biçimde reddedilmelidir.
- **Geri Alınabilirlik / Durum İzolasyonu:** Arama ağaçlarında güvenli dallanma ve geri izleme (backtracking) yapılabilmesi için motor, ya **durum kopyalama (State Cloning)** ya da **hamle geri alma (Undo Move)** mekanizmasını desteklemelidir. Bu iki yaklaşımdan hangisinin (veya her ikisinin birden) seçileceği **Aşama 3 (Architecture Design)** aşamasında kararlaştırılacaktır.

### 5.4 Kazanma Kontrolü (Win Detection)
- Oyun motoru, bir oyuncunun kendi renginden **en az 4 ardışık taşı** kesintisiz bir doğru boyunca dizip dizmediğini tespit etmelidir.
- **Dört Zorunlu Yön:**
  1. **Yatay (Horizontal):** Aynı satırda 4 ardışık sütun.
  2. **Dikey (Vertical):** Aynı sütunda 4 ardışık satır.
  3. **Pozitif Çapraz (Positive Diagonal / `↗`):** Sol alttan sağ üste doğru 4 ardışık hücre.
  4. **Negatif Çapraz (Negative Diagonal / `↘`):** Sol üstten sağ alta doğru 4 ardışık hücre.
- **Kazananın Belirlenmesi:** Motor, kazanan oyuncuyu (`PLAYER_1` veya `PLAYER_2`) açıkça bildirmeli; kazanan yoksa `NONE` döndürmelidir.
- **4'ten Fazla Ardışık Taş:** Tek bir hamleyle 5, 6 veya 7 taşın aynı hizada birleşmesi durumu da geçerli bir kazanma olarak algılanmalıdır.

### 5.5 Beraberlik Kontrolü (Draw Detection)
- Oyun motoru, aşağıdaki iki koşul **birlikte** sağlandığında beraberlik (`DRAW`) ilan etmelidir:
  1. Tahtadaki 42 hücrenin tamamı doludur (geçerli hamle kalmamıştır).
  2. Ne `PLAYER_1` ne de `PLAYER_2` kazanma koşulunu sağlamıştır.
- **Öncelik Kuralı:** Kazanma kontrolü, beraberlik kontrolüne göre kesin önceliğe sahiptir. 42. taş tahtayı tamamen doldururken aynı zamanda 4'lü bir hat oluşturuyorsa sonuç **beraberlik değil, kazanma (Win)** olmalıdır.

### 5.6 Oyun Kuralları ve Yaşam Döngüsü Yönetimi (Game Rules & Lifecycle)
- **Başlangıç Durumu:** Oyun tamamen boş bir tahta (42 `EMPTY` hücre) ile başlar ve ilk hamleyi `PLAYER_1` yapar.
- **Kesin Sıra Değişimi:** Oyuncular her turda tam olarak bir taş bırakarak sırayla oynar; sıra atlama veya art arda çift hamle yasaktır.
- **Bitiş Kilidi (Terminal Lock):** Oyun `WIN` veya `DRAW` durumuna ulaştığında aynı oyun durumu üzerinde yeni hamle yapılmasına izin verilmez.
- **Sıfırlama (Reset):** Oyun motoru, önceki oyunlardan kalan hiçbir veri taşımadan temiz bir yeni oyun başlatabilmelidir.

---

## 6. Fonksiyonel Olmayan Gereksinimler

1. **Performans (Performance):**  
   Alpha-Beta Pruning ve Genetic Algorithm deneyleri sırasında oyun motoru işlevleri (hamle uygulama, geri alma/kopyalama, geçerli hamle üretme ve kazanma kontrolü) çok yüksek sayıda çağrılacaktır. Bu nedenle motor, gereksiz hesaplamalardan kaçınacak şekilde verimli tasarlanmalıdır. Kesin bir sabit süre (ör. mikrosaniye) zorunlu koşul olarak dayatılmamakta; performans, **Aşama 9 (Experiments & Benchmarking)** sürecinde deneysel ölçümlerle değerlendirilecektir.
2. **Determinizm (Determinism):**  
   Aynı başlangıç durumu ve aynı hamle dizisi, her çalıştırmada birebir aynı tahta durumunu, aynı geçerli hamle listesini ve aynı oyun sonucunu üretmelidir.
3. **Bağımsızlık ve İzolasyon (Isolation & Low Coupling):**  
   Game Engine modülü; Search Algorithms, Genetic Algorithm, `matplotlib` veya kullanıcı arayüzü bileşenlerine karşı **sıfır bağımlılığa** sahip olmalıdır.
4. **Test Edilebilirlik (Testability):**  
   Tüm oyun kuralları, durum geçişleri ve sınır durumları `pytest` ile bağımsız birim testleri (unit tests) aracılığıyla doğrulanabilir olmalıdır.
5. **Okunabilirlik ve Bakım Kolaylığı (Maintainability):**  
   Modül arayüzü açık, tutarlı ve 4 kişilik ekibin tüm üyeleri tarafından kolayca anlaşılabilecek netlikte belgelenmiş olmalıdır.

---

## 7. Girdi ve Çıktı Tanımları

Aşağıdaki tablo, Game Engine bileşeninin temel işlevleri için girdi, çıktı ve davranışsal kısıt tanımlarını özetlemektedir:

| No | İşlev / Yetenek | Girdiler (Inputs) | Çıktılar (Outputs) | Kısıtlar ve Yan Etkiler |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Tahtayı Başlatma / Sıfırlama** | İsteğe bağlı başlangıç oyuncusu (varsayılan: `PLAYER_1`) | Boş 6 × 7 tahta durumu, aktif oyuncu = `PLAYER_1`, durum = `IN_PROGRESS` | Önceki oyunlardan kalan veri bulunmamalıdır |
| **2** | **Tahta / Hücre Sorgulama** | Oyun durumu (ve isteğe bağlı `(row, col)` koordinatı) | 6 × 7 tahtanın salt okunur görünümü/kopyası veya hücre değeri (`EMPTY`, `PLAYER_1`, `PLAYER_2`) | Dışarıdan kazara veri bozulmasına izin vermemelidir |
| **3** | **Geçerli Hamleleri Alma** | Mevcut oyun durumu | Geçerli sütun indekslerinin sıralı listesi (`0..6` alt kümesi); oyun bittiyse boş liste `[]` | Saf sorgudur; oyun durumunu değiştirmez |
| **4** | **Hamle Doğrulama** | Mevcut oyun durumu, `column` (tam sayı) | Mantıksal değer (`True`: geçerli, `False`: geçersiz) | Bitiş durumu, aralık (`0..6`) ve sütun doluluğunu kontrol eder |
| **5** | **Hamle Uygulama (Execute Move)** | Mevcut oyun durumu, `column` (tam sayı) | Güncellenmiş oyun durumu (ve isteğe bağlı yerleşilen `(row, col)` bilgisi), değişmiş aktif oyuncu | Yerçekimi kuralını uygular; geçersiz hamleyi hata ile reddeder |
| **6** | **Durum Geri Alma / Kopyalama (Undo veya Clone)** | Mevcut oyun durumu (Undo seçilirse ilgili hamle üst verisi) | Önceki durumun birebir geri yüklenmiş hâli **veya** bağımsız derin kopyası | Kardeş arama dalları arasında veri sızıntısı olmamalıdır *(Undo/Clone seçimi Aşama 3'te kararlaştırılacaktır)* |
| **7** | **Kazanma Kontrolü / Kazananı Bulma** | Mevcut oyun durumu (isteğe bağlı olarak hız için son hamle koordinatı) | Kazanan kimliği (`PLAYER_1`, `PLAYER_2` veya `NONE`) | 4 yönü kontrol eder; 4+ ardışık taşı kazanma sayar |
| **8** | **Beraberlik Kontrolü** | Mevcut oyun durumu | Mantıksal değer (`True`: tahta dolu ve kazanan yok; aksi hâlde `False`) | 42. hamlede kazanma önceliklidir |
| **9** | **Oyun Durumu / Bitiş Kontrolü** | Mevcut oyun durumu | Oyun durumu (`IN_PROGRESS`, `WIN_PLAYER_1`, `WIN_PLAYER_2`, `DRAW`) ve bitiş bilgisi (`is_terminal`) | Kazanma ve beraberlik kontrolleriyle tutarlı olmalıdır |
| **10** | **Aktif Oyuncuyu Sorgulama** | Mevcut oyun durumu | Sıradaki oyuncu (`PLAYER_1` veya `PLAYER_2`) | Her geçerli hamle sonrası güncel oyuncuyu yansıtır |

---

## 8. Sınır Durumları ve Özel Durumlar

Oyun motorunun tasarım ve test aşamalarında mutlaka ele alması gereken sınır durumları (edge cases) şunlardır:

1. **Aralık Dışı ve Geçersiz Türde Sütun Girdisi:**  
   `column < 0` (ör. `-1`), `column > 6` (ör. `7`, `100`) veya tam sayı olmayan girdiler (`None`, ondalıklı sayı, metin) reddedilmelidir. Özellikle Python'da negatif indekslerin (`-1`) sessizce son sütuna erişmesini engellemek için `0 <= col <= 6` kontrolü açıkça yapılmalıdır.
2. **Dolu Sütuna Hamle Girişimi:**  
   Halihazırda 6 taş içeren bir sütuna yeni taş bırakma girişimi reddedilmeli ve tahta durumu değişmemelidir.
3. **Oyun Bittikten Sonra Hamle Girişimi:**  
   Kazanma veya beraberlik gerçekleşmiş bir oyun durumunda yeni hamle reddedilmeli ve geçerli hamle listesi `[]` döndürmelidir.
4. **42. Hamlede Eşzamanlı Kazanma ve Tahta Doluluğu:**  
   Tahtadaki son boş hücreye bırakılan taş 4'lü hat oluşturuyorsa, oyun **Beraberlik (Draw)** değil **Kazanma (Win)** olarak sonuçlanmalıdır.
5. **4'ten Fazla Ardışık Taş (Overline Win):**  
   İki ayrı grubu birleştirerek 5, 6 veya 7 ardışık taş oluşturan hamleler kazanma olarak doğru biçimde tespit edilmelidir.
6. **Birden Fazla Yönde Eşzamanlı Kazanma:**  
   Tek bir hamlenin aynı anda hem yatay hem çapraz 4'lü oluşturması durumunda, kazanan oyuncu tutarlı biçimde tek bir geçerli galibiyet olarak bildirilmelidir.
7. **Tahta Kenarları ve Köşe Çaprazları:**  
   - 0. ve 6. sütunlardaki yatay/dikey kazanmalar hatasız algılanmalıdır.
   - Uzunluğu 4'ten kısa olan köşe çaprazlarında indeks taşması (out-of-bounds) veya yanlış eşleşme oluşmamalıdır.
8. **Boş Tahta ve Erken Oyun Kontrolleri:**  
   Tahta boşken veya matematiksel olarak kazanmanın mümkün olmadığı ilk 6 hamlede kazanma/beraberlik kontrolleri güvenli biçimde `NONE` / `False` döndürmelidir.
9. **Arama Sırasında Durum Sızıntısı (State Aliasing / Mutation):**  
   Bir çocuk düğümde yapılan değişiklikler, ebeveyn düğümün veya kardeş düğümlerin tahta durumunu kesinlikle bozmamalıdır.
10. **Boş Tahtada Geri Alma (Undo on Empty Board):**  
    Eğer Mimari Tasarım aşamasında Undo yaklaşımı benimsenirse, hiç hamle yapılmamışken geri alma çağrısı güvenli biçimde reddedilmelidir.

---

## 9. Kabul Kriterleri ve Test Koşulları

Aşağıdaki kabul kriterleri (Acceptance Criteria), Aşama 4 sonrasında `pytest` ile doğrulanacak temel test koşullarını belirler:

| Bileşen | Kabul Kriterleri ve Test Koşulları |
| :--- | :--- |
| **Board Representation** | • Yeni başlatılan tahta tam olarak 6 × 7 boyutunda, 42 hücresi `EMPTY` ve aktif oyuncusu `PLAYER_1` olmalıdır.<br>• Geçerli her `(row, col)` sorgusu tahtadaki gerçek değeri döndürmelidir.<br>• Kopyalanan/izole edilen bir durum üzerindeki değişiklik orijinal durumu etkilememelidir. |
| **Legal Moves** | • Boş tahtada `[0, 1, 2, 3, 4, 5, 6]` listesini döndürmelidir.<br>• Bir sütun 6 taşla dolduğunda yalnızca o sütun listeden çıkmalıdır.<br>• Oyun kazanıldığında veya tüm tahta dolduğunda `[]` döndürmelidir. |
| **Execute Move** | • Boş bir sütundaki ilk taş en alt satıra yerleşmelidir.<br>• Aynı sütuna yapılan sonraki hamleler üst üste 6. sıraya kadar doğru yerleşmelidir.<br>• Her geçerli hamle sonrası aktif oyuncu değişmelidir.<br>• Geçersiz sütun (`-1`, `7`, dolu sütun veya bitmiş oyun) durumunda hata fırlatılmalı ve tahta bozulmamalıdır. |
| **Win Detection** | • Her iki oyuncu için yatay, dikey, pozitif çapraz (`↗`) ve negatif çapraz (`↘`) 4'lüleri tespit etmelidir.<br>• Kenar ve köşe bölgelerinde indeks hatası olmadan doğru çalışmalıdır.<br>• 5, 6 ve 7'li dizilimleri kazanma olarak algılamalıdır.<br>• 3'lü dizilim, kesintili hatlar (`XX_XX`) veya karışık oyuncu taşları için yanlış pozitif (false positive) üretmemelidir. |
| **Draw Detection** | • 42 hücre dolu ve kazanan yoksa `True` döndürmelidir.<br>• En az bir boş hücre varsa `False` döndürmelidir.<br>• 42. taş kazanma oluşturuyorsa `False` döndürmeli (kazanma öncelikli olmalıdır). |
| **Game Rules & Reversibility** | • Baştan sona simüle edilen bir oyunda kesin sıra değişimi ve bitiş kilidi korunmalıdır.<br>• Arama ağacında `N` hamle ilerleyip geri dönüldüğünde (Undo veya Clone ile) başlangıç durumu ve aktif oyuncu birebir korunmalıdır. |

---

## 10. Modüller Arası Etkileşim

### 10.1 Game Engine ↔ Search Algorithms (Üye 1 ↔ Üye 2)
Üye 2 tarafından geliştirilecek **Minimax**, **Alpha-Beta Pruning** ve **Move Ordering** algoritmaları, arama ağacındaki her düğümde Game Engine ile şu şekilde etkileşime girecektir:

1. **Bitiş Durumu Kontrolü:** Arama algoritması her düğümde oyunun bitip bitmediğini (`is_terminal` / `status`) ve kazananı sorgulayarak özyinelemeyi sonlandırıp uç değer (terminal utility) döndürüp döndürmeyeceğine karar verir.
2. **Sezgisel Değerlendirme (Heuristic Evaluation) Erişimi:** Arama maksimum derinliğe (`depth == 0`) ulaştığında, sezgisel değerlendirme fonksiyonu tahta durumunu salt okunur biçimde inceleyerek tehditleri, merkez kontrolünü ve açık 2'li/3'lü pencereleri puanlar.
3. **Dallanma ve Hamle Sıralama:** Arama algoritması Game Engine'den geçerli hamle listesini alır, ardından bu listeyi **Move Ordering** bileşeninden geçirerek en umut verici hamleleri öne alır.
4. **Ağaç Gezintisi ve Geri İzleme:** Sıralanmış her hamle için durum geçişi uygulanır ve alt ağaç tarandıktan sonra ebeveyn duruma geri dönülür (Aşama 3'te seçilecek Undo veya Clone mekanizması aracılığıyla).

### 10.2 Search Algorithms ↔ Genetic Algorithm (Üye 2 ↔ Üye 3)
- **Genetic Algorithm (Üye 3)**, Move Ordering mekanizmasında kullanılan ağırlık/özellik vektörlerini (kromozomları) üretir ve evrimleştirir.
- Her kromozomun uygunluk değeri (**Fitness**), bu sıralama parametreleriyle çalıştırılan **Alpha-Beta Pruning (Üye 2)** aramasının **Game Engine (Üye 1)** üzerinde elde ettiği performans metriklerine (özellikle ziyaret edilen düğüm sayısı ve budama verimliliği) göre hesaplanır.

### 10.3 Experiments & UI ↔ Tüm Modüller (Üye 4 ↔ Üye 1, 2, 3)
- **Experiments & Evaluation (Üye 4)** modülü; Game Engine üzerinde maç ve konum testleri çalıştırır, Search modülünden düğüm/budama/süre verilerini toplar, GA modülünün yakınsama (convergence) sonuçlarını kaydeder ve bunları `pandas` / `matplotlib` ile analiz edip görselleştirir.
- **Kullanıcı Arayüzü (UI)** ise insan–yapay zekâ veya yapay zekâ–yapay zekâ karşılaşmalarını yönetmek için doğrudan Game Engine ve Search katmanlarını çağırır.

### 10.4 Arayüz Sözleşmesi İlkeleri (Interface Contract Principles)
Mimari Tasarım (Aşama 3) öncesinde kabul edilen temel entegrasyon kuralları şunlardır:
- **Tek Yönlü Bağımlılık:** Search, Experiments ve UI modülleri Game Engine'e bağımlı olabilir; ancak Game Engine bu modüllerin hiçbirine bağımlı olmayacaktır.
- **Ortak Sabitler:** Sütun indeksleri (`0..6`), oyuncu sabitleri (`EMPTY`, `PLAYER_1`, `PLAYER_2`) ve oyun durumları tüm modüller arasında standartlaştırılacaktır.
- **Dahili Temsilin Gizlenmesi (Encapsulation):** Dış modüller tahtayı standart arayüz üzerinden sorgulayacak, dahili saklama yapısına sıkı bağımlılık geliştirmeyecektir.
- **Öngörülebilir Hata Sözleşmesi:** Geçersiz hamle ve kural ihlalleri belirsiz dönüş değerleri yerine açık ve belgelenmiş hata mekanizmalarıyla bildirilecektir.

---

## 11. Ekip Görev Dağılımı

| Üye | Rol | Temel Sorumluluklar | Ana Çıktılar |
| :--- | :--- | :--- | :--- |
| **Üye 1** | **Game Engine Lead** | Board Representation, Legal Moves, Execute Move (ve Undo/Clone), Win Detection, Draw Detection, Game Rules ve motor birim testleri. | Game Engine modülü, kapsamlı `pytest` test paketi, Aşama 2 ve Aşama 4 dokümantasyonu. |
| **Üye 2** | **Search Algorithms Lead** | Minimax, Alpha-Beta Pruning, statik sezgisel değerlendirme (Heuristic Evaluation), Move Ordering mekanizması ve arama sayaçları (düğüm/budama sayımı). | Minimax, Alpha-Beta, Heuristic ve Move Ordering modülleri ile doğruluk/eşdeğerlik testleri. |
| **Üye 3** | **Genetic Algorithm Lead** | Move Ordering ağırlıkları için kromozom temsili, uygunluk (Fitness) fonksiyonu tasarımı, seçim (Selection), çaprazlama (Crossover), mutasyon (Mutation) ve yakınsama takibi. | Genetic Algorithm optimizasyon modülü, parametre ayarlama ve GA doğrulama testleri. |
| **Üye 4** | **Experiments, Evaluation & UI Lead** | Kıyaslama deneyleri (Minimax vs. Alpha-Beta vs. Statik Ordering vs. GA Ordering), `pandas` ile istatistiksel analiz, `matplotlib` grafikleri, oynanabilir arayüz ve nihai rapor birleştirme. | Deney çalıştırıcı, veri tabloları, grafikler, kullanıcı arayüzü ve final raporu. |

**Ortak Ekip Sorumlulukları:** Tüm ekip üyeleri Aşama 2 gereksinim incelemesi, Aşama 3 mimari ve arayüz sözleşmesi onayı, GitHub kod incelemeleri (Pull Request Reviews) ve Aşama 10 final sunumu süreçlerine ortak katılım sağlar.

---

## 12. Değerlendirme Metrikleri

Projenin başarısını bilimsel ve ölçülebilir biçimde değerlendirmek için aşağıdaki metrikler kullanılacaktır:

1. **Ziyaret Edilen Düğüm Sayısı (Visited Nodes Count):** Belirli bir arama derinliğinde incelenen toplam düğüm sayısı (temel verimlilik metriği).
2. **Budama Oranı (Pruning Rate / Cutoff Ratio):** Alpha-Beta Pruning ve Move Ordering sayesinde incelenmeden elenen dalların oranı.
3. **Etkin Dallanma Faktörü (Effective Branching Factor):** Arama ağacındaki ortalama dallanma yükünün düşüş oranı.
4. **Arama Çalışma Süresi (Search Execution Time):** Hamle başına veya deney seti başına geçen gerçek çalışma süresi (deneysel olarak ölçülüp karşılaştırılacaktır).
5. **GA Yakınsama Performansı (GA Fitness Convergence):** Nesiller (generations) boyunca en iyi ve ortalama uygunluk değerlerinin gelişimi.
6. **Karar Doğruluğu / Eşdeğerlik (Search Equivalence):** Minimax ile Alpha-Beta Pruning (ve Move Ordering destekli Alpha-Beta) algoritmalarının; **aynı arama derinliği**, **aynı değerlendirme fonksiyonu (evaluation function)** ve **aynı test koşulları** altında karşılaştırılmasıdır. Bu karşılaştırma ile Alpha-Beta Pruning uygulamasının doğruluğu ve hamle sıralamasının (Move Ordering) aramanın optimal değerini değiştirmediği doğrulanır.
7. **Birim Test Başarı Oranı (Unit Test Pass Rate):** Game Engine ve diğer modüller için `pytest` testlerinin geçme oranı ve sınır durum kapsayıcılığı.

---

## 13. Proje Aşamaları

### 13.1 Ana Uygulama Aşamaları (10 Aşama)

| Aşama | Başlık | Durum |
| :---: | :--- | :---: |
| **1** | Çalışma Ortamı Kurulumu (Environment Setup) | Tamamlandı |
| **2** | Gereksinim Analizi (Requirements Analysis) | **Aktif Aşama** |
| **3** | Mimari Tasarım (Architecture Design) | Beklemede |
| **4** | Connect Four Oyun Motoru (Connect Four Game Engine) | Beklemede |
| **5** | Minimax Algoritması (Minimax Implementation) | Beklemede |
| **6** | Alfa-Beta Budama (Alpha-Beta Pruning Implementation) | Beklemede |
| **7** | Hamle Sıralama (Move Ordering Implementation) | Beklemede |
| **8** | Genetik Algoritma (Genetic Algorithm Implementation) | Beklemede |
| **9** | Deneyler ve Karşılaştırma (Experiments & Benchmarking) | Beklemede |
| **10** | Arayüz ve Sonuç Raporu (UI & Final Report) | Beklemede |

### 13.2 Her Aşamada Tekrarlanan 8 Adımlı Metodoloji

Her proje aşaması aşağıdaki standart döngü ile yürütülür:

1. **Understanding (Kavrama):** Kavramların teknik ve akademik terimlerle anlaşılması.
2. **Planning (Planlama):** Aşama hedefinin ve diğer aşamalarla ilişkisinin belirlenmesi.
3. **Implementation (Uygulama):** Hedef dosyaların belirlenmesi ve modüler uygulamanın gerçekleştirilmesi (Aşama 4 itibarıyla).
4. **Testing (Test Etme):** Birim testleri ve sınır durumlarının çalıştırılması.
5. **Analysis (Analiz):** Elde edilen sonuçların ve nedenlerinin incelenmesi.
6. **Documentation (Dokümantasyon):** Markdown formatında Türkçe akademik dokümantasyon hazırlanması.
7. **GitHub (Sürüm Kontrolü):** Değişikliklerin incelenmesi, düzenli `commit` ve `push` işlemleri.
8. **Review (Gözden Geçirme):** Bir sonraki aşamaya geçmeden önce ekip onayı alınması.

---

## Ek: Aşama 3 (Architecture Design) Öncesinde Ekip Kararı Bekleyen Noktalar

Aşağıdaki teknik kararlar bu aşamada bilinçli olarak açık bırakılmıştır ve **Aşama 3 (Architecture Design)** aşamasında ekipçe kesinleştirilecektir:

- **Durum Geri Alma Stratejisi:** Arama ağacı için `Undo Move` (yerinde geri alma) mı, `State Cloning` (durum kopyalama) mı, yoksa her ikisinin birlikte mi destekleneceği.
- **Tahta Veri Yapısı:** İç temsilde standart Python 2D listesi, NumPy dizisi veya Bitboard yaklaşımlarından hangisinin seçileceği.
- **Koordinat Konvansiyonu:** `row = 0` değerinin tahtanın en üst satırını mı yoksa en alt satırını mı temsil edeceği.
- **Hata Sınıfları:** Geçersiz hamleler için standart Python istisnalarının (`ValueError`) mı yoksa özel istisna sınıflarının mı kullanılacağı.
- **Kazanma Kontrolü Optimizasyonu:** Her hamlede tüm tahtanın mı taranacağı yoksa son oynanan taş çevresinde yerel kontrol mü yapılacağı.
- **Arayüz Türü (Aşama 10):** Nihai kullanıcı arayüzünün CLI mı yoksa grafiksel arayüz mü olacağı.
