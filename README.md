# EvoSearch AI

**Connect Four’da evrimsel hamle sıralaması ve oyun ağacı araması**

Bir hamlenin değerini değiştirmeden daha az olasılığı inceleyebilir miyiz? EvoSearch AI, aynı oyun konumunu altı farklı yöntemle çözerek bu soruyu araştırır. Türkçe web arayüzünde yapay zekâya karşı oynayabilir, iki yöntemi karşı karşıya getirebilir ve her kararın hesaplama maliyetini inceleyebilirsiniz.

[Kurulum](#kurulum) · [Uygulama turu](#demo) · [Sonuçlar](#sonuclar) · [Dizin yapısı](#dizinler) · [Ekip](#ekip)

> **Kurulum hazırsa** proje ana klasöründe PowerShell açın, `.\scripts\start_ui.ps1` komutunu çalıştırın ve [uygulamayı açın](http://127.0.0.1:8000/). Sunucu çalışırken terminali açık tutun. Durdurmak için **Ctrl+C** tuşlarına basın.

![Oyun ekranında örnek konum, hamle sırası ve arama ayarları](docs/images/oyun.png)

<details>
<summary><strong>İçindekiler · 14 bölüm</strong></summary>

| Projeyi kullanma | Teknik ayrıntılar |
| --- | --- |
| [1. Proje ve araştırma sorusu](#proje) | [8. Kullanılan teknolojiler](#teknoloji) |
| [2. Kurulum ve çalıştırma](#kurulum) | [9. Proje dizin yapısı](#dizinler) |
| [3. Bir dakikada uygulama turu](#demo) | [10. Testler ve deneylerin tekrarı](#testler) |
| [4. Oyun kuralları ve motoru](#oyun) | [11. Deneysel sonuçlar](#sonuclar) |
| [5. Arama algoritmaları](#arama) | [12. Kapsam ve sınırlamalar](#sinirlar) |
| [6. Genetik algoritma ve eğitim](#ga) | [13. Proje ekibi ve iş bölümü](#ekip) |
| [7. Sistem mimarisi ve API](#mimari) | [14. Teknik belgeler](#belgeler) |

</details>

<a id="proje"></a>

## 1. Proje ve araştırma sorusu

İki oyunculu bir oyunda her yasal hamle, rakibin verebileceği yeni yanıtlar doğurur. Örneğin tüm sütunlar açıksa dört hamlede en fazla 7⁴ = 2.401 hamle dizisi oluşur. Alpha-Beta budaması, sonucu değiştiremeyecek dalları atlar. Güçlü bir hamle erken incelendiğinde daha fazla dal elenebilir.

**Araştırma sorusu** — Genetik algoritmayla öğrenilen hamle sıralama ağırlıkları, aynı arama derinliğinde Minimax puanını koruyarak genişletilen düğüm sayısını azaltabilir mi?

Bu soruyu iki karşılaştırmayla inceliyoruz. Minimax ile karşılaştırma tüm sistemin kazancını, aynı yedi özelliği kullanan elle ayarlanmış yöntemle karşılaştırma ise öğrenilen ağırlıkların ek katkısını ölçer.

<a id="kurulum"></a>

## 2. Kurulum ve çalıştırma

İlk kurulumda internet bağlantısı gerekir. Arayüz derlendikten sonra oyun, canlı karşılaştırma ve kayıtlı sonuçlar aynı bilgisayarda çevrimdışı çalışır. Eğitim ve deney çıktıları depoda hazırdır.

### 1. Kaynak kodunu indirin

Ekip Windows üzerinde **Python 3.11.9** ve **Node.js 22.19.0** kullandı. Node.js ile birlikte npm de kurulur. Aşağıdaki iki indirme yönteminden birini seçin.

- **ZIP ile** [ana dalı indirin](https://github.com/fatihomar/evolutionary-game-tree-expansion/archive/refs/heads/main.zip), arşivi çıkarın ve `requirements-ui.txt` ile `frontend` klasörünün bulunduğu dizinde terminal açın.
- **Git ile** aşağıdaki komutları çalıştırın.

```bash
git clone https://github.com/fatihomar/evolutionary-game-tree-expansion.git
cd evolutionary-game-tree-expansion
```

### 2. Windows’ta ilk çalıştırma

PowerShell’de komutları sırayla çalıştırın. Bir komut hata verirse sonraki adıma geçmeden önce aşağıdaki sorun giderme tablosuna bakın.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\scripts\start_ui.ps1
```

Tarayıcıda **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** adresini açın. FastAPI aynı bağlantı noktasından hem arayüzü hem de API’yi sunar. İkinci bir sunucu başlatmanız gerekmez.

`requirements-ui.txt` temel Python bağımlılıklarını da içerir. `.venv`, `frontend/node_modules` ve `frontend/dist` ilk kurulum sırasında oluşturulur. Kaynak kodu başka bir bilgisayara taşıdığınızda bu adımları o bilgisayarda tekrarlayın.

<details>
<summary><strong>Linux ve macOS için kurulum</strong></summary>

Proje ana klasöründe Python 3.11’i çalıştıran bir `python3` komutu ve Node.js 22 kullanın.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ui.txt
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn src.ui.app:app --host 127.0.0.1 --port 8000
```

Sonraki açılışlarda yalnızca son komutu çalıştırın ve [uygulamayı açın](http://127.0.0.1:8000/).

</details>

<details>
<summary><strong>Sorun giderme ve alternatif başlatma</strong></summary>

| Belirti | Çözüm |
| --- | --- |
| Windows’ta `py` bulunamadı | `python --version` ile sürümü kontrol edin. Python 3.11 yüklüyse ilk komut yerine `python -m venv .venv` kullanın. |
| `npm.cmd` bulunamadı | Node.js ve npm kurulumunu kontrol edin. Yeni bir terminalde `node --version` ve `npm.cmd --version` komutlarını deneyin. |
| FastAPI veya Uvicorn bulunamadı | Proje ana klasöründe `.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt` çalıştırın. |
| `frontend/dist/index.html` eksik | İlk kurulumdaki iki npm komutunu sırayla çalıştırın. Ardından sunucuyu yeniden başlatın. |
| 8000 bağlantı noktası kullanımda | `.\scripts\start_ui.ps1 -Port 8001` çalıştırın ve [8001 numaralı bağlantıyı](http://127.0.0.1:8001/) açın. |
| Oyun açılıyor ama sonuçlar yüklenmiyor | [Analiz klasöründeki](results/analysis/stage9_analysis_v1/) CSV dosyalarının eksiksiz olduğunu kontrol edin. |

PowerShell betiği çalıştırılamıyorsa kurulumdan sonra sunucuyu doğrudan başlatabilirsiniz.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.ui.app:app --host 127.0.0.1 --port 8000
```

Varsayılan bağlantı noktasında [API durumunu](http://127.0.0.1:8000/api/health) açın. `status` alanı `ok`, `frozen_ga_loaded` alanı `true` olmalıdır.

</details>

<details>
<summary><strong>Geliştirme sırasında arayüzü ve API’yi ayrı çalıştırma</strong></summary>

Sunum sunucusunu durdurun. Proje ana klasöründe iki PowerShell penceresi açın.

İlk terminalde API’yi başlatın.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.ui.app:app --host 127.0.0.1 --port 8000 --reload
```

İkinci terminalde Vite’ı başlatın.

```powershell
npm.cmd --prefix frontend run dev
```

[Geliştirme arayüzü](http://127.0.0.1:5173/) API isteklerini 8000 numaralı bağlantı noktasına yönlendirir. Arayüz değişikliklerini sunum sürümüne aktarmak için `npm.cmd --prefix frontend run build` komutunu yeniden çalıştırın.

</details>

<a id="demo"></a>

## 3. Bir dakikada uygulama turu

| Ekran | Ne yapmalı? | Neye bakmalı? |
| --- | --- | --- |
| **Oyun** | **Örnek Konum** düğmesine basın ve **Arama Derinliği** değerini **4** seçin. | Tahtada sekiz taş vardır. Hamle sırası kırmızıdadır. |
| **Karşılaştırma** | **Algoritmaları Karşılaştır** düğmesine basın. **Genişletilen düğümler** ile **Arama süresi** arasında geçiş yapın. | Altı yöntem aynı tahtayı inceler. Karşılaştırma oyundaki taşları değiştirmez. |
| **Sonuçlar** | **Derinlik 4** seçeneğini açın. Minimax ve elle ayarlanmış ağırlıklarla yapılan karşılaştırmaları inceleyin. | Grafikler bağımsız 60 test konumundan elde edilen kayıtlı ölçümleri gösterir. |

**Örnek konumda ne beklenir?** Derinlik 4’te altı yöntem de 3. sütunu seçer ve 5 puan bulur. Minimax 399, standart Alpha-Beta 174, elle ayarlanmış sıralama 84, GA destekli sıralama 90 düğüm genişletir. Bu konumda en az düğümü elle ayarlanmış yöntem genişletir. Genel performansı değerlendirmek için farklı oyun aşamalarını içeren test kümesini kullanırız.

![Derinlik 4’te aynı oyun konumunun altı yöntemle karşılaştırılması](docs/images/karsilastirma.png)

<details>
<summary><strong>60 konumun sonuçlarını gösteren ekranı açın</strong></summary>

![Altı yöntemin düğüm sayıları, arama süreleri ve güven aralıkları](docs/images/sonuclar.png)

</details>

Kendi oyununuzu başlatmak için **Yeni Oyun** düğmesine basın. **Sen vs AI** modunda bir sütun seçerek oynayın. **AI vs AI** modunda iki oyuncu için ayrı yöntem ve derinlik seçip **Tek Hamle** ile kararları adım adım inceleyin.

<a id="oyun"></a>

## 4. Oyun kuralları ve motoru

İki oyuncu 6 satır ve 7 sütundan oluşan tahtaya sırayla taş bırakır. Taş, seçilen sütundaki en alt boş hücreye düşer. Yatay, dikey veya çapraz doğrultuda en az dört taşı birleştiren oyuncu kazanır. En fazla 42 hamle yapılabilir.

| Motor işlemi | Uygulanan kural |
| --- | --- |
| Tahta ve sıra | Satır 0 en üstte, satır 5 en alttadır. Sütunlar soldan sağa 0–6 olarak tutulur. Kullanıcı ekranda 1–7 görür. |
| Geçerli hamleler | `get_legal_moves()` dolu sütunları dışarıda bırakır. Oyun bittiğinde boş liste döndürür. |
| Hamle ve geri alma | `make_move()` taşın konumunu belirler. `undo_move()` önceki sırayı, sonucu ve hamle geçmişini geri yükler. |
| Kazanma ve beraberlik | Yedinci hamleden itibaren son taşın çevresindeki dört eksen denetlenir. Son hücre dolduğunda önce kazanma, ardından beraberlik kontrol edilir. |
| Bağımsız karşılaştırma | `clone()` her yönteme aynı konumun bağımsız bir kopyasını verir. Oyun sırasında geçersiz sütun, dolu sütun ve oyun bittikten sonraki hamleler reddedilir. |

[Oyun motoru](src/game/engine.py) · [Tahta işlemleri](src/game/board.py) · [Kural ihlalleri](src/game/exceptions.py)

<a id="arama"></a>

## 5. Arama algoritmaları

| Arayüzdeki ad | Yöntem | Hamleler nasıl incelenir? |
| --- | --- | --- |
| Minimax | `minimax` | Belirlenen derinliğe veya oyun sonuna kadar tüm yasal devam yollarını inceler. |
| Alpha-Beta | `alphabeta_default` | Standart sütun sırasını kullanır. Kararı etkileyemeyecek dalları budar. |
| Rastgele Sıralama | `random_ordering` | Alpha-Beta araması sırasında yasal hamlelerin sırasını rastgele değiştirir. |
| Merkez Öncelikli | `center_first` | Merkeze yakın sütunları önce inceler. |
| Elle Ayarlanmış | `handcrafted` | Yedi taktik özelliği elle belirlenmiş ağırlıklarla puanlar. |
| GA + Alpha-Beta | `ga_frozen` | Aynı yedi özelliği genetik algoritmayla öğrenilen ağırlıklarla puanlar. |

**Minimax.** [Arama motoru](src/search/minimax.py) kökteki oyuncunun puanını en yüksek, rakibin ise en düşük yapacak hamleyi seçeceğini varsayar. Derinlik 4, iki oyuncunun toplam dört hamlesini kapsar. Oyun bitmişse kazanma veya kaybetme puanı kalan derinliğe göre hesaplanır. Beraberlik puanı sıfırdır. Derinlik sınırında oyun sürüyorsa [değerlendirme fonksiyonu](src/search/evaluator.py) merkez sütunu ve dört hücreden oluşan 69 olası dizilimi inceler.

**Alpha-Beta.** [Budama algoritması](src/search/alphabeta.py) en yüksek puanı arayan oyuncu için alt sınırı (α), en düşük puanı arayan oyuncu için üst sınırı (β) günceller. `α ≥ β` olduğunda kalan kardeş dalların incelenmesi üst düğümdeki kararı değiştiremez. En az bir dal atlandıysa `cutoffs` sayacı bir artar.

**Hamle sıralaması.** Merkez öncelikli yöntem boş tahtada ekrandaki sütunları `4, 3, 5, 2, 6, 1, 7` sırasıyla inceler. Bunun [Python kodundaki](src/search/move_ordering.py) karşılığı `[3, 2, 4, 1, 5, 0, 6]` dizisidir. Ağırlıklı yöntemler her hamle için aşağıdaki özellikleri hesaplar.

<details>
<summary><strong>Yedi özellik ve sıralama puanı</strong></summary>

| Sıra | Kodda kullanılan ad | Ölçülen özellik |
| ---: | --- | --- |
| 1 | `immediate_win` | Hamle oyunu hemen kazandırıyor mu? |
| 2 | `immediate_block` | Rakibin hemen kazanabileceği bir hamle engelleniyor mu? |
| 3 | `center_proximity` | Sütun merkeze ne kadar yakın? Merkezde 3, kenarlarda 0 puan alır. |
| 4 | `open_three_created` | Hamle kaç açık üçlü oluşturuyor? |
| 5 | `open_two_created` | Hamle kaç açık ikili oluşturuyor? |
| 6 | `opponent_two_blocked` | Rakibin kaç açık ikilisi engelleniyor? |
| 7 | `gives_opponent_win_above` | Bırakılan taşın hemen üstü rakibe kazanma fırsatı veriyor mu? |

Her özelliğin değeri ilgili ağırlıkla çarpılır. Bu yedi çarpımın toplamı sıralama puanıdır. Hamleler yüksek puandan düşük puana doğru incelenir. Eşit sıralama puanlarında önceki sıra korunur. Bu puan, Minimax’in döndürdüğü `best_score` değerinden ayrı hesaplanır.

</details>

<a id="ga"></a>

## 6. Genetik algoritma ve eğitim

Genetik algoritma (GA), ortalama genişletilen düğüm sayısını azaltan ağırlıkları arar. D2 deneyinde popülasyon büyüklüğü 20, nesil sayısı 20, arama derinliği 3 olarak belirlenmiştir. Eğitimde 60, doğrulamada 30 konum kullanılmıştır. Canlı uygulama, eğitim tohumu `101` olan [sabit ağırlıkları](artifacts/member3_ga/ga_final_weights.json) yükler. Her hamlede eğitim tekrarlanmaz.

Ağırlıklar Alpha-Beta’nın **hangi hamleyi önce inceleyeceğini** belirler. Yaprak değerlendirme fonksiyonu sabit kalır. Eşit puan alan birden fazla hamle varsa sıralamaya bağlı olarak farklı sütunlar seçilebilir.

<details>
<summary><strong>Ağırlıklar nasıl seçiliyor?</strong></summary>

1. **Başlangıç.** Her kromozom yedi gerçek sayıdan oluşur. İlk popülasyonda elle belirlenmiş ağırlıklar, bunların değiştirilmiş türevleri ve sınırlar içinden rastgele seçilen adaylar bulunur.
2. **Uygunluk.** Aday, Alpha-Beta içinde denenir. Ortalama genişletilen düğüm sayısı azaldıkça uygunluk yükselir. D2 yapılandırmasında eşitlik durumunda ziyaret edilen düğüm sayısı da dikkate alınır.
3. **Yeni nesil.** Turnuva seçimiyle ebeveynler belirlenir. Aritmetik çaprazlama ağırlıkları birleştirir, Gauss mutasyonu çeşitliliği korur. En iyi iki aday bir sonraki nesle aktarılır.
4. **Doğrulama.** Eğitim ve doğrulama verileriyle belirlenen ağırlıklar bağımsız testten önce sabitlenir. Test kümesinin sonuçlarına bakarak yeniden model seçilmez.

[Kromozom](src/ga/chromosome.py) · [Uygunluk](src/ga/fitness.py) · [Genetik işlemler](src/ga/operators.py) · [Eğitim döngüsü](src/ga/genetic_algorithm.py)

</details>

<a id="mimari"></a>

## 7. Sistem mimarisi ve API

Aşağıdaki şema canlı hamle isteğinin, deneylerin ve kayıtlı sonuçların izlediği yolları gösterir.

```mermaid
flowchart TD
    UI["React arayüzü"] -->|HTTP| API["FastAPI"]
    API -->|Hamle geçmişi| Oyun["Oyun motoru"]
    API -->|Hamle veya karşılaştırma| Calis["Deney çalıştırıcısı"]
    API -->|Sonuçları oku| CSV["Analiz tabloları"]
    Calis --> Arama["Minimax ve Alpha-Beta"]
    Arama -->|Geçerli hamleler| Oyun
    GA["Genetik algoritma"] -->|Eğitim| Agirlik["Sabit ağırlıklar"]
    Agirlik -->|Hamle sıralaması| Arama
    Calis -->|Deney kayıtları| Analiz["İstatistiksel analiz"]
    Analiz --> CSV
```

Tarayıcı hamle geçmişini gönderir. Sunucu her istekte tahtayı Python oyun motoruyla yeniden kurar. Bu sayede iki tarayıcı oturumu aynı oyun durumunu paylaşmaz. Arayüz sütunları 1–7, Python ve API ise 0–6 arasında numaralandırır.

| İstek | İşlev |
| --- | --- |
| `GET /api/health` | Sunucu durumunu, yöntemleri ve GA ağırlıklarının yüklenip yüklenmediğini bildirir. |
| `POST /api/state` | Hamle geçmişini doğrular ve tahta durumunu döndürür. |
| `POST /api/ai-move` | Seçilen yöntemin hamlesini uygular ve arama ölçümlerini döndürür. |
| `POST /api/compare` | Altı yöntemi aynı konum ve derinlikte çalıştırır, sonuçları Minimax ile karşılaştırır. |
| `GET /api/results` | Kayıtlı deney tablolarını CSV dosyalarından okur. |

**Ölçümlerin anlamı.** Ziyaret edilen düğümler aramanın ulaştığı tüm konumlardır. Genişletilen düğüm sayısı, ziyaret edilen düğüm sayısından değerlendirilen yaprak sayısı çıkarılarak bulunur (`expanded_nodes = visited_nodes − evaluated_nodes`). `cutoffs` sayacı budama işlemlerini sayar. Tek bir budama birçok alt dalı atlayabilir.

<a id="teknoloji"></a>

## 8. Kullanılan teknolojiler

**React, TypeScript ve Tailwind CSS** oyun ekranını oluşturur. **Recharts** sonuçları görselleştirir. **Vite** tarayıcı dosyalarını derler. **FastAPI** istekleri doğrular ve **Uvicorn** uygulamayı sunar. **NumPy** yeniden örneklemede, **pandas** ölçümleri gruplamada, **Matplotlib** grafik üretiminde ve **pytest** otomatik testlerde kullanılır.

Kaynak kodunun sürüm geçmişi **Git** ile izlenir. **GitHub** kod incelemeleri ve ekip içi birleştirme istekleri için kullanılır.

<a id="dizinler"></a>

## 9. Proje dizin yapısı

```text
evolutionary-game-tree-expansion/
├── artifacts/
│   └── member3_ga/               # Eğitim verileri ve sabit GA ağırlıkları
├── docs/
│   ├── images/                   # Üç uygulama ekranı
│   ├── requirements_analysis.md
│   ├── architecture_design.md
│   ├── game_engine.md
│   ├── genetic_algorithm.md
│   └── experimental_evaluation.md
├── frontend/
│   ├── src/
│   │   ├── api/                  # FastAPI istemcisi
│   │   ├── components/           # Tahta, taşlar ve ayarlar
│   │   ├── pages/                # Oyun, Karşılaştırma ve Sonuçlar
│   │   ├── styles/
│   │   ├── types/
│   │   ├── utils/
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.ts
├── results/
│   ├── datasets/                 # 60 test ve 6 geliştirme konumu
│   ├── training/                 # On eğitim koşusunun kayıtları
│   ├── runs/                     # Ham ölçümler ve maç kayıtları
│   └── analysis/
│       └── stage9_analysis_v1/   # Özet tablolar ve grafikler
├── scripts/
│   ├── member3_ga/
│   └── start_ui.ps1
├── src/
│   ├── __init__.py
│   ├── game/                     # Oyun motoru
│   ├── search/                   # Arama ve hamle sıralaması
│   ├── ga/                       # Genetik algoritma
│   ├── experiments/              # Deneyler, analiz ve grafikler
│   └── ui/                       # FastAPI uygulaması
├── tests/
│   ├── game/                     # 59 test
│   ├── search/                   # 116 test
│   ├── ga/                       # 67 test
│   ├── experiments/              # 31 test
│   ├── integration/              # 1 test
│   └── ui/                       # 36 test
├── .gitignore
├── pytest.ini
├── README.md
├── requirements.txt
└── requirements-ui.txt
```

<details>
<summary><strong>Kaynak klasörlerine ve betiklere git</strong></summary>

| Dizin | İçerik |
| --- | --- |
| [`frontend/`](frontend/) | Oyun, karşılaştırma ve deney sonuçları ekranları |
| [`src/game/`](src/game/) | Tahta, geçerli hamleler ve oyun sonu denetimi |
| [`src/search/`](src/search/) | Minimax, Alpha-Beta, değerlendirme ve hamle sıralaması |
| [`src/ga/`](src/ga/) | Kromozomlar, uygunluk hesabı, seçilim, çaprazlama ve mutasyon |
| [`src/experiments/`](src/experiments/) | Ölçüm, turnuva, istatistiksel analiz ve grafik üretimi |
| [`src/ui/`](src/ui/) | FastAPI uç noktaları, istek doğrulama ve kayıtlı sonuçların okunması |
| [`artifacts/member3_ga/`](artifacts/member3_ga/) | Eğitim verileri ve sabitlenmiş model ağırlıkları |
| [`results/`](results/) | Test konumları, ham ölçümler, analiz tabloları ve grafikler |
| [`tests/`](tests/) | Birim, bütünleştirme ve API testleri |
| [`scripts/`](scripts/) | [Windows başlatma betiği](scripts/start_ui.ps1) ve deney araçları |

</details>

<a id="testler"></a>

## 10. Testler ve deneylerin tekrarı

Tam kurulumdan sonra proje ana klasöründe yeni bir terminal açın. Python testleri oyun kurallarını, arama doğruluğunu, genetik algoritmayı, deneyleri, katmanlar arası veri akışını ve web API’sini kapsar.

| Windows PowerShell | Linux ve macOS | Amaç |
| --- | --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q` | `.venv/bin/python -m pytest -q` | 310 Python testini çalıştırır. |
| `npm.cmd --prefix frontend run typecheck` | `npm --prefix frontend run typecheck` | TypeScript türlerini denetler. |
| `npm.cmd --prefix frontend run build` | `npm --prefix frontend run build` | Web arayüzünü yeniden derler. |

**Kısa deney.** Aşağıdaki PowerShell komutu üç geliştirme konumunda küçük bir deneme çalıştırır. Sonuçlar `results/smoke/` altına yazılır. Her çalıştırmada farklı bir kimlik kullanmak önceki sonuçları korur.

```powershell
$runId = "deneme_" + (Get-Date -Format "yyyyMMdd_HHmmss")
.\.venv\Scripts\python.exe -m src.experiments.runner --run-id $runId
```

Yalnızca komut satırı deneyleri için [temel Python paketleri](requirements.txt) yeterlidir. Web arayüzü ve tam test paketi için [arayüz bağımlılıklarını](requirements-ui.txt) kurun. Uzun deneylerin ayarları ve yeniden üretim komutları [deney raporunda](docs/experimental_evaluation.md) yer alır.

<details>
<summary><strong>Kayıtlı ölçümlerden analiz ve grafik üretme</strong></summary>

Bu komutlar depodaki ölçümleri okuyarak yeni bir analiz klasörü oluşturur. Oyun aramasını ve eğitimi tekrarlamaz. PowerShell’i proje ana klasöründe açın.

```powershell
$id = "analiz_" + (Get-Date -Format "yyyyMMdd_HHmmss")
.\.venv\Scripts\python.exe -m src.experiments.analysis --analysis-id $id
.\.venv\Scripts\python.exe -m src.experiments.plots --analysis-dir "results/analysis/$id"
```

Web arayüzündeki **Sonuçlar** sayfası kayıtlı `stage9_analysis_v1` klasörünü okumaya devam eder.

</details>

<details>
<summary><strong>Tüm deneyleri yeni kimliklerle çalıştırma</strong></summary>

Bu bölüm isteğe bağlıdır. Eğitim ve 400 maçlık turnuva zaman alır. Komutları aynı PowerShell oturumunda sırayla çalıştırın. Bir ölçüm başarısız olursa analizden önce hatayı giderin.

```powershell
$py = ".\.venv\Scripts\python.exe"
$id = Get-Date -Format "yyyyMMdd_HHmmss"

# On eğitim tohumu ve yeni ağırlıkların değerlendirilmesi
& $py -m src.experiments.training --run-id "egitim_$id"
& $py -m src.experiments.runner --mode multiseed_ga --weights-json "results/training/egitim_$id/trained_weights.json" --run-id "tohum_$id"

# Sabit derinlik, toplam 10 ms süre bütçesi ve 400 maçlık turnuva
& $py -m src.experiments.runner --mode full --run-id "sabit_$id"
& $py -m src.experiments.depth_budget --mode full --run-id "sure_$id"
& $py -m src.experiments.tournament --mode full --run-id "turnuva_$id"

# Analiz için yalnızca bu oturumda üretilen klasörleri seçin
$girdiler = @(
    "--fixed-depth-dir", "results/runs/sabit_$id",
    "--multiseed-eval-dir", "results/runs/tohum_$id",
    "--training-dir", "results/training/egitim_$id",
    "--depth-budget-dir", "results/runs/sure_$id",
    "--tournament-dir", "results/runs/turnuva_$id",
    "--analysis-id", "rapor_$id"
)
& $py -m src.experiments.analysis @girdiler
& $py -m src.experiments.plots --analysis-dir "results/analysis/rapor_$id"
```

</details>

<a id="sonuclar"></a>

## 11. Deneysel sonuçlar

Test kümesinde oyunun başlangıç, orta ve son aşamalarından 20’şer konum bulunur. Bu 60 konum eğitim ve doğrulama için kullanılmamıştır. Her yöntem aynı konumlarda 3 ve 4 hamle ileriye bakacak şekilde sınanmıştır. Zaman ölçümlerinde önce her konum için tekrarların ortancası, ardından konumlar arasındaki ortalama alınmıştır.

Test konumlarının üretim tohumu `20260` olarak sabitlendi. Rastgele sıralamada `7001–7010` aralığındaki on tohum kullanıldı. Isınma turundan sonra beş zaman ölçümü yapıldı. Bu tekrarlar ayrı test konumları olarak sayılmadı.

**Doğruluk.** Ana deneydeki 1.800 karşılaştırma ve on eğitim tohumuyla yapılan 1.200 ek karşılaştırma Minimax puanıyla uyumluydu. Ana deneydeki 216 karşılaştırmada farklı bir sütun seçildi. Bu hamlelerin aynı puanı verdiği ayrıca doğrulandı. [Doğruluk kayıtları](results/analysis/stage9_analysis_v1/correctness_audit_summary.csv)

### Derinlik 4 · 60 test konumunun ortalaması

| Yöntem | Genişletilen düğüm | Arama süresi (ms) |
| --- | ---: | ---: |
| Minimax | 282,27 | 82,72 |
| Alpha-Beta | 134,17 | 21,18 |
| Rastgele Sıralama | 118,23 | 17,66 |
| Merkez Öncelikli | 89,10 | 10,80 |
| Elle Ayarlanmış | 60,67 | 7,61 |
| **GA + Alpha-Beta** | **60,33** | **6,71** |

**Sistemin toplam kazancı.** GA destekli Alpha-Beta, Minimax’e göre ortalama **%78,63 daha az düğüm** genişletti. Ölçülen hızlanma **12,32 kat** oldu. Bu karşılaştırma budama ve hamle sıralamasının birleşik etkisini gösterir. Süreler kullanılan bilgisayara ve sistem yüküne bağlıdır.

**Öğrenilen ağırlıkların ek katkısı.** Aynı yedi özelliği kullanan elle ayarlanmış yönteme göre düğüm sayısındaki azalma **%0,55** oldu. %95 güven aralığı **−%2,40 ile +%3,62** arasında kaldı. Aralık sıfırı içerdiği için bu örneklemde öğrenilen ağırlıkların düğüm sayısı açısından üstünlüğü gösterilemedi.

![Derinlik 3 ve 4 için genişletilen düğüm sayıları ve arama süreleri](results/analysis/stage9_analysis_v1/plots/fig1_nodes_and_time_by_depth.png)

<details>
<summary><strong>Her iki derinlikte altı yöntemin ortalamaları ve güven aralıkları</strong></summary>

Her satırda ortalama ve parantez içinde %95 güven aralığı yer alır. Son sütun hamle sıralamasına ayrılan tahmini süre payını gösterir. Güven aralıkları doğrudan [ölçüm tablosundan](results/analysis/stage9_analysis_v1/summary_by_algorithm_depth.csv) alınmıştır.

| Derinlik | Yöntem | Düğüm sayısı | Süre (ms) | Sıralama payı |
| ---: | --- | ---: | ---: | ---: |
| 3 | Minimax | 44,93 (42,98–46,83) | 14,47 (13,52–15,43) | %0,00 |
| 3 | Alpha-Beta | 29,90 (27,82–31,93) | 5,45 (4,89–6,01) | %0,00 |
| 3 | Rastgele Sıralama | 28,21 (26,65–29,78) | 5,45 (5,02–5,88) | %1,69 |
| 3 | Merkez Öncelikli | 23,77 (22,22–25,33) | 4,10 (3,66–4,56) | %1,09 |
| 3 | Elle Ayarlanmış | 18,18 (16,78–19,57) | 3,82 (3,33–4,33) | %17,97 |
| 3 | GA + Alpha-Beta | 18,12 (16,73–19,53) | 3,22 (2,83–3,62) | %20,30 |
| 4 | Minimax | 282,27 (266,82–298,33) | 82,72 (77,06–88,15) | %0,00 |
| 4 | Alpha-Beta | 134,17 (122,05–145,97) | 21,18 (18,58–23,94) | %0,00 |
| 4 | Rastgele Sıralama | 118,23 (109,29–127,03) | 17,66 (16,01–19,31) | %2,19 |
| 4 | Merkez Öncelikli | 89,10 (81,35–97,20) | 10,80 (9,39–12,26) | %1,17 |
| 4 | Elle Ayarlanmış | 60,67 (54,37–66,88) | 7,61 (6,71–8,53) | %29,37 |
| 4 | GA + Alpha-Beta | 60,33 (54,17–66,35) | 6,71 (5,94–7,51) | %37,61 |

</details>

<details>
<summary><strong>Derinlik 4’te GA destekli aramanın beş yöntemle karşılaştırılması</strong></summary>

Düğüm azalması, 100 × (1 − GA ile genişletilen toplam düğüm sayısı / karşılaştırılan yöntemle genişletilen toplam düğüm sayısı) olarak hesaplanır. Pozitif sonuç daha az, negatif sonuç daha fazla düğüm genişletildiğini gösterir. Hızlanma, karşılaştırılan yöntemin toplam arama süresinin GA destekli yöntemin toplam süresine oranıdır.

| Karşılaştırılan yöntem | Düğüm azalması | %95 güven aralığı | Hızlanma |
| --- | ---: | ---: | ---: |
| Minimax | %78,63 | +%76,91 ile +%80,52 | 12,32× |
| Alpha-Beta | %55,03 | +%50,81 ile +%59,18 | 3,15× |
| Rastgele Sıralama | %48,97 | +%44,99 ile +%52,92 | 2,63× |
| Merkez Öncelikli | %32,29 | +%25,58 ile +%38,95 | 1,61× |
| Elle Ayarlanmış | %0,55 | −%2,40 ile +%3,62 | 1,13× |

Konumlar oyun aşamasına göre gruplandı. Yöntemler aynı konumda eşleştirilerek 5.000 kez yeniden örneklendi. Derinlik 4’te elle ayarlanmış yönteme karşı GA 15 konumda daha az, 13 konumda daha fazla düğüm genişletti. 32 konumda sonuç eşitti.

[Eşleştirilmiş ölçümler](results/analysis/stage9_analysis_v1/ga_paired_comparisons_by_depth.csv) · [Oyun aşamalarına göre grafik](results/analysis/stage9_analysis_v1/plots/fig2_ga_vs_handcrafted_by_phase.png)

</details>

<details>
<summary><strong>Eğitim maliyeti ve on farklı tohumun etkisi</strong></summary>

Eğitim, tohum başına ortalama **84,76 ± 5,89 saniye** sürdü. `101` tohumuyla üretilen yedi ağırlık, depodaki kayıtla tam olarak eşleşti. Oyun sırasında arama, hamle sıralaması dâhil ortalama 3. derinlikte 3,22 ms, 4. derinlikte 6,71 ms sürdü. Ağırlıkların dosyadan yüklenmesi bu ölçüme dâhil edilmedi.

| Elle ayarlanmış yönteme göre düğüm azalması | Derinlik 3 | Derinlik 4 |
| --- | ---: | ---: |
| Sabit model, 60 konum | +%0,37 | +%0,55 |
| Sabit model için %95 güven aralığı | −%2,64 ile +%3,19 | −%2,40 ile +%3,62 |
| On tohumun ortalaması ± standart sapma | −%0,27 ± %0,45 | +%0,04 ± %0,43 |
| On tohum için %95 güven aralığı | −%0,52 ile −%0,01 | −%0,22 ile +%0,27 |
| Daha az düğüm genişleten tohum sayısı | 2/10 | 4/10 |

İlk karşılaştırmada model sabit tutulup konumlar yeniden örneklenir. İkincisinde aynı 60 konum üzerinde farklı eğitim tohumlarının etkisi ölçülür. Derinlik 3’te on tohumun ortalama farkı hafifçe elle ayarlanmış yöntem lehinedir.

[Tohumlara göre özet](results/analysis/stage9_analysis_v1/multiseed_ga_summary.csv) · [Eğitim grafiği](results/analysis/stage9_analysis_v1/plots/fig5_ga_training_convergence.png)

</details>

<details>
<summary><strong>10 ms süre bütçesi ve 400 maçlık turnuva</strong></summary>

**10 ms süre bütçesi.** Arama derinliği birer hamle artırılır. Her derinlikte harcanan zaman aynı bütçeden düşülür. Bütçe içinde tamamlanan son derinliğin ortalaması Minimax için 2,25, rastgele sıralama için 3,03, Alpha-Beta için 3,10, merkez öncelikli yöntem için 3,53, GA için 3,97 ve elle ayarlanmış yöntem için 4,02 oldu.

**400 maçlık turnuva.** Derinlik 4’te 40 açılışın her biri beş rakibe karşı iki kez oynandı. İkinci maçta oyuncular renk değiştirdi. Galibiyet bir puan, beraberlik yarım puan değerindedir. Güven aralığı hesaplanırken aynı açılışın iki maçı birlikte örneklendi.

| Rakip | GA galibiyet / beraberlik / mağlubiyet | GA puan oranı | %95 güven aralığı |
| --- | ---: | ---: | ---: |
| Elle Ayarlanmış | 33 / 19 / 28 | %53,12 | %48,12–%58,75 |
| Merkez Öncelikli | 29 / 21 / 30 | %49,38 | %43,12–%55,62 |
| Rastgele Sıralama | 32 / 21 / 27 | %53,12 | %46,88–%59,38 |
| Alpha-Beta | 34 / 16 / 30 | %52,50 | %46,25–%58,75 |
| Minimax | 34 / 16 / 30 | %52,50 | %46,25–%58,75 |

Beş güven aralığının tamamı %50’yi içerir. Bu örneklemde belirgin bir üstünlük gözlenmedi. Oyun güçlerinin tam eşit olduğu sonucu çıkarılamaz.

[Derinlik ölçümleri](results/analysis/stage9_analysis_v1/depth_budget_analysis.csv) · [Derinlik grafiği](results/analysis/stage9_analysis_v1/plots/fig3_achievable_depth_10ms.png) · [Turnuva tablosu](results/analysis/stage9_analysis_v1/tournament_analysis.csv) · [Turnuva grafiği](results/analysis/stage9_analysis_v1/plots/fig4_tournament_results_d4.png)

</details>

<a id="sinirlar"></a>

## 12. Kapsam ve sınırlamalar

Proje klasik iki oyunculu oyun ağacı aramasına ve yedi doğrusal ağırlığın evrimsel optimizasyonuna odaklanır. Sinir ağı veya derin öğrenme kullanılmaz.

- **Genelleme.** Eğitim sırasında doğrulama kümesinde görülen ortalama %4,00 iyileşme bağımsız test kümesinde aynı düzeyde tekrarlanmadı. Güçlü başlangıç ağırlıkları, sınırlı örneklem veya aşırı uyum olası açıklamalardır. Bu deney nedenleri birbirinden ayırmaz.
- **Süre.** Yedi özelliği hesaplamak zaman alır. Daha az düğüm açmak her konumda hızlanmayı garanti etmez. Küçük süre farkları sistem yükünden de etkilenebilir.
- **Derinlik.** Sabit derinlik deneyleri 3 ve 4 ile sınırlıdır. 10 ms deneyinde başlamış bir arama çağrısı kesilmez. Bütçeyi aşan çağrı tamamlanır, süre aşımı kaydedilir ve o derinlik başarı olarak sayılmaz.
- **Karşılaştırma kapsamı.** Rastgele sıralama deneyinde hamlelerin sırası karıştırılır. Alternatif ağırlık optimizasyon yöntemleriyle karşılaştırma yapılmamıştır.

<a id="ekip"></a>

## 13. Proje ekibi ve iş bölümü

| Ekip üyesi | Sorumluluk |
| --- | --- |
| **Fatih** | Connect Four oyun motoru, kurallar, tahta yönetimi ve oyun testleri |
| **Raha** | Minimax, Alpha-Beta, değerlendirme fonksiyonu, hamle sıralaması ve arama testleri |
| **Roula** | Genetik algoritma, eğitim verileri, uygunluk ölçümü ve ağırlık optimizasyonu |
| **Mohamad** | Deney tasarımı, performans ölçümü, istatistiksel analiz, web arayüzü ve sistem bütünleştirmesi |

Ekip her bileşeni ayrı bir Git dalında geliştirir. Değişiklikler GitHub üzerinden incelenir ve birim testleri ile bütünleştirme testlerinden sonra `main` dalına alınır.

<a id="belgeler"></a>

## 14. Teknik belgeler

| Aşama | Belge | İçerik |
| ---: | --- | --- |
| 2 | [Gereksinim analizi](docs/requirements_analysis.md) | Proje hedefleri ve kabul ölçütleri |
| 3 | [Mimari tasarım](docs/architecture_design.md) | Katmanlar ve bileşenler arası veri akışı |
| 4 | [Oyun motoru](docs/game_engine.md) | Oyun kuralları, hamle doğrulama ve testler |
| 8 | [Genetik algoritma](docs/genetic_algorithm.md) | Kromozom, uygunluk, eğitim ve ağırlık seçimi |
| 9 | [Deneysel değerlendirme](docs/experimental_evaluation.md) | Deney düzeni, istatistiksel yöntemler ve grafikler |
| 10 | [Web arayüzü ve uygulama turu](#demo) | Oyun, canlı karşılaştırma ve kayıtlı sonuçlar |
