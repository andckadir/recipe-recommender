# v2 güncellemeleri (8 Aralık 2026)

Bu dosya, 7 Aralık'taki sürümden (v1) sonra 8 Aralık'ta yapılan değişiklikleri, sonuçlara etkisini, raporda
nelerin yazılması gerektiğini ve silinebilecek dosyaları anlatır. Bütün sayılar `results/report_tables.md`
dosyasından (scripts/16 tarafından üretilen) kopyalandı; raporda da sayıları oradan alın.

---

## 1. Kısa özet

Demodaki "benzer tarifler" listesi incelenirken içerik tabanlı modelin (CB) üç kusuru bulundu ve düzeltildi:

1. **Malzeme isimleri bozuluyordu.** `simplemma` her kelimeyi lemmatize ediyordu ve tarif kelimelerini fiil sanıyordu:
   "seasoning" → "season", "shortening" → "shorten", "topping" → "top", "dill weed" → "dill wee",
   "creamed corn" → "cream corn" (kremayla karışıyordu), "mixed" → "mixe", "bay leaves" → "bay leave".
   Ayrıca "garlic" ile "garlic clove", "chicken breast" ile "boneless skinless chicken breast" hiç eşleşmiyordu.
2. **Tarif adı neredeyse kayboluyordu.** Ad, etiket ve açıklamayla aynı metin bloğundaydı ve bu blok 64 boyuta
   sıkıştırılıyordu (SVD, açıklanan varyans 0.176). "tikka masala" gibi yemek adı bilgisi bu sıkıştırmada gidiyordu.
3. **Besin değeri bloğu (ağırlık 0.2) alakasız yemekleri öne çekiyordu.** Kalorisi benzer ama başka hiçbir ortak
   noktası olmayan tarifler (ör. tikka masala için tavuk ragu, tajin) listenin üstüne çıkıyordu.

Düzeltmeden sonra CB ve CB'ye bağlı bütün modeller (üç hybrid) yeniden çalıştırıldı; tablolar, grafikler, rapor
özeti ve demo metinleri yeniden üretildi. **Yeni tarif senaryosunda CB/Hybrid NDCG@10: 0.0124 → 0.0171**
(güven aralıkları ayrık, net iyileşme). Raporun ana bulguları değişmedi.

---

## 2. Neler değişti

### 2.1 Kod
| Dosya | Değişiklik |
|---|---|
| `recsys/ingredients.py` | **Yeni.** Malzeme normalizasyonu: sadece çoğul kelimeler lemmatize edilir (leaves → leaf, halves → half gibi sabit istisnalarla); `core()` hazırlama/boyut/tazelik kelimelerini atar ("boneless skinless chicken breast halves" → "chicken breast", "garlic cloves" → "garlic"); `tokens()` içerik kelimelerini verir. |
| `scripts/02_preprocess.py` | Malzemeler yeni modülle normalize ediliyor; "≥ 5 tarifte geçen" kesimi artık 04'te (min_df = 5). Split kısmına dokunulmadı. |
| `scripts/04_build_cb_features.py` | 5 blok: malzeme (çekirdek isim + kelimeler), **tarif adı (yeni, TF-IDF, kelime + kelime çifti)**, etiket + açıklama (SVD 64, ad artık burada değil), besin, süre. Tarif adının başındaki sahip kısmı atılıyor ("kittencal s famous greek salad" → "famous greek salad"), yoksa aynı yazarın tarifleri birbirine benziyordu. Script her seferinde bütün blokları baştan kuruyor (~20 sn). |
| `recsys/content_based.py` | `ContentFeatures` 5 blokla çalışıyor (`sparse` = malzeme + ad, `dense` = metin + besin + süre); `sim_to(i)` eklendi (bir tarifin bütün tariflere benzerliği). |
| `scripts/05_tune_cb.py` | 5 ağırlıklı grid (26 nokta); parça parça çalıştırma seçeneği; `rest` aşaması `cb_params.json`'daki diğer anahtarları silmiyor. |
| `scripts/05b_tune_similar.py` | **Yeni.** Demodaki "Similar recipes → By content" listesinin ağırlıklarını seçer (bkz. 3.3). |
| `scripts/18_collect_results.py` | **Yeni.** `results/all_models_test.csv` dosyasını üretir (önceden elle birleştiriliyordu). |
| `scripts/15_figures.py` | fig5 başlığındaki yeni tarif değeri (0.0155) elle yazılmıştı, artık veriden okunuyor; fig4'te üst üste binen etiket düzeltildi. |
| `scripts/16_report_tables.py` | T11 (5 ağırlık + demo ağırlıkları), T15 (ad sütunu), **yeni T16** (demo ağırlık grid'i), **yeni T17** (önce/sonra karşılaştırması). |
| `app/service.py` | "Similar recipes → By content" artık kendi ağırlıklarıyla doğrudan benzerlik hesaplıyor; her sonuca `similarity_top_pct` ekleniyor. |
| `app/streamlit_app.py` | Benzerlik kartında "top x%" satırı (tüm tariflerin yüzde kaçı en az bu kadar benzer); yardım metinleri ve etiketler "recipe name" bilgisiyle güncellendi. |
| `app/compare_text.py`, `app/compare.py` | Karşılaştırma sekmesindeki elle yazılmış sayılar yeni sonuçlara göre güncellendi (11× rastgele, +%1120, 0.0192 …); CB ağırlık tablosu 5 sütunlu. |
| `tests/test_ingredients.py` | **Yeni.** 17 normalizasyon örneği. |
| `tests/test_api.py`, `tests/test_ui.py` | Yeni kontroller: benzerlik sırası, "top %" alanı, tikka masala için ilk 6 sonucun en az 5'inin tikka masala olması, kartlarda similarity + top satırı. |
| `docs/report_brief_text.md` → `REPORT_BRIEF.md` | Bütün etkilenen sayılar, 5.2 bölümü, sapma listesi (madde 14), sınırlılıklar, demo açıklaması, yeniden üretme komutları ve geliştirme günlüğü güncellendi. |
| `DEMO.md` | "By content" açıklaması güncellendi. |

### 2.2 Veri ve sonuç dosyaları
- `data/recipes_clean.parquet`: sadece `ingredients_norm` sütunu değişti. **Split dosyaları birebir aynı** (hash ile doğrulandı).
- `data/cb_*`: yeniden üretildi; `data/cb_name.npz` yeni.
- `results/cb_params.json`: yeni ağırlıklar, `lam_s` 20 → 10, yeni `sim_weights` anahtarı.
- Yeniden üretilen: `cb_val/test.csv`, `cb_tuning_weights.csv`, `hybrid_grid_[abc].csv`, `hybrid_test.csv`,
  `hybrid_svd_test.csv`, `all_models_test.csv`, `report_tables.md`, bütün figürler.
- Yeni: `cb_similar_weights*.csv`, `05_tune_cb_*.log`, `05b_tune_similar.log`,
  `results/before_2026-12-08/` (eski CB/hybrid sonuçları; T17 bunları kullanır, **silmeyin**).
- Değişmeyenler: baseline, SVD, item-kNN sonuçları ve parametreleri (03 yeniden çalıştırılıp birebir aynı çıktığı görüldü).

---

## 3. Sayılar

### 3.1 Test sonuçları, önce → sonra (T17)
NDCG@10, relevant = puan ≥ 4. Köşeli parantez: %95 bootstrap güven aralığı.

| Model | Warm | Yeni kullanıcı k=1 | k=3 | k=5 | Yeni tarif |
|---|---|---|---|---|---|
| CB (önce) | 0.0027 | 0.0045 | 0.0064 | 0.0064 | 0.0124 [0.0109, 0.0138] |
| CB (sonra) | 0.0033 | 0.0045 | 0.0079 | 0.0087 | **0.0171 [0.0154, 0.0189]** |
| Hybrid (önce) | 0.0220 | 0.0379 | 0.0552 | 0.0615 | 0.0124 |
| Hybrid (sonra) | 0.0222 | 0.0386 | 0.0554 | 0.0616 | **0.0171** |
| Hybrid, SVD ile (Part 1, önce) | 0.0028 | 0.0043 | 0.0071 | 0.0089 | 0.0124 |
| Hybrid, SVD ile (Part 1, sonra) | 0.0031 | 0.0051 | 0.0095 | 0.0110 | 0.0171 |

- Yeni tarifte CB artık rastgelenin yaklaşık **11**, popülerliğin yaklaşık **12** katı (önce 8 ve 9).
- Warm ve yeni kullanıcıda hybrid'in değişimi güven aralıklarının çok içinde: **pratikte aynı**.
- RMSE/MAE değişmedi (CB hâlâ bias-only ile aynı; düz Eq. 3.2 hâlâ yeni kullanıcıda global ortalamadan kötü).
- Coverage hemen hemen aynı (CB 24–31%, yeni tarifte %88; önce %89).

### 3.2 Validation'da seçilen CB ağırlıkları (T15)
| | malzeme | ad | metin | besin | süre | geo (val) |
|---|---|---|---|---|---|---|
| Önce (4 blok) | 0.5 | – | 0.3 | 0.2 | 0.0 | 0.0075 |
| Sonra (5 blok) | 0.3 | 0.3 | 0.3 | 0.1 | 0.0 | 0.0112 |

T15'in tepesi bir plato (ilk dört ayar 0.0110–0.0112); tek başına en iyi blok tarif adı.

### 3.3 Demo "Similar recipes" ağırlıkları (T16, yalnızca demo)
Tek bir tarife benzeyen tarifleri bulmak, bir kullanıcıya öneri sıralamaktan farklı bir görev; bu yüzden ayrı seçildi.
İki kontrol kullanıldı (test seti kullanılmadı):
- **crowd@10** (ana ölçüt): bir tarif ile en benzer 10 tarifi arasındaki birlikte puanlanma cosine'ı (warm_train).
  İçerik özelliklerinden bağımsız.
- **same-dish@10**: en benzer 10 tarifin kaçının adında aynı yemek kelimesi geçiyor (29 yemek kelimesi). Ad bloğunu
  kayırır, bu yüzden ikincil.

Seçilen: malzeme 0.3, ad 0.4, metin 0.2, besin 0.1, süre 0 → crowd@10 **0.0222**, same-dish@10 **0.749**.
Eski özellik ve ağırlıklarla aynı ölçümler: 0.0193 ve 0.326 (8 Aralık'ta yedekten ölçüldü, sonuç dosyalarında yok).
**Bu ağırlıklar hiçbir değerlendirme tablosunda kullanılmıyor.**

### 3.4 Hybrid ayarı
Grid yeniden çalıştırıldı (T12, fig5); tablo aynı: en yüksek ortalama γ = 5'te (0.0416), seçilen γ = 0.6 (0.0392),
β = 1. Seçim gerekçesi aynı (büyük γ hybrid'i popülerlik sıralamasına çeviriyor) ve değiştirilmedi.

---

## 4. Raporda ne yazılmalı (checklist)

- [ ] **Veri / ön işleme:** malzeme normalizasyonu: lemmatizasyon sadece çoğul kelimelere; çekirdek isim + kelimeler;
      sözlük sayıları (14,942 ham → 13,615 normalize isim → 11,424 çekirdek isim, ≥ 5 tarifte 5,932; ≥ 5 tarifte 2,355 kelime).
- [ ] **Yöntem, CB:** 5 blok (malzeme 8,287 boyut, ad 44,360 boyut, metin 64 boyut SVD, besin, süre), Eq. 3.1 ağırlıklı
      cosine; ağırlıklar 0.3/0.3/0.3/0.1/0 (validation, T15); λ_s = 10.
- [ ] **Sonuç tabloları:** T1–T10 güncel sayılarla (yeni tarif 0.0171). Eski sayıları (0.0124 vb.) ana tablolarda kullanmayın.
- [ ] **Part 1'den sapmalar:** madde 14 (içerik özellikleri 8 Aralık'ta değişti, tarif adı ayrı blok oldu).
- [ ] **Sınırlılıklar / geçerlilik tehditleri:** değişiklik test sonuçları görüldükten sonra yapıldı (aşağıdaki not).
- [ ] **Ek / ablasyon:** T17 (önce/sonra) bir "özellik mühendisliğinin etkisi" ablasyonu olarak sunulabilir.
- [ ] **Demo bölümü:** similarity değeri ve "top x%" satırı; demo item-to-item ağırlıkları (T16) değerlendirmede yok.
- [ ] **Ekip / yapay zekâ kullanımı:** çalışma 6–8 Aralık arası AI asistanla yapıldı (brief, Bölüm 0, kural 6).

### Rapora uyarlanabilecek İngilizce metinler

**Methodology (CB):**
> The content representation has five L2-normalised blocks combined as a weighted cosine (Eq. 3.1): ingredients
> (TF-IDF over the core name of each ingredient and its content words; 8,287 terms used in at least five recipes),
> recipe name (TF-IDF over words and word pairs, 44,360 terms), tags and description (TF-IDF reduced to 64 dimensions
> with truncated SVD), nutrition (log-transformed, z-scored) and preparation time / complexity. The block weights
> (0.3 / 0.3 / 0.3 / 0.1 / 0.0) were chosen on the validation split by the geometric mean of NDCG@10 over the warm,
> new-user and new-item scenarios.

**Preprocessing (ingredients):**
> Ingredient strings were lowercased and only plural words were lemmatised (simplemma), because lemmatising every
> word turned recipe terms into verbs (e.g. "seasoning" → "season", "creamed corn" → "cream corn"). Each ingredient
> was then reduced to its core name by removing preparation, size and freshness words ("boneless skinless chicken
> breast halves" → "chicken breast").

**Threats to validity:**
> The content features were revised after the first test results had been seen: an inspection of the demo's
> similar-recipe lists revealed ingredient-normalisation errors and the loss of the recipe name in the compressed text
> block. All weights were again selected on the validation split, and Table T17 reports both versions. The revision
> improved new-item NDCG@10 from 0.0124 to 0.0171 with non-overlapping confidence intervals, while warm and new-user
> results stayed within their confidence intervals.

---

## 5. Dikkat edilmesi gerekenler

1. **Test sonuçları görüldükten sonra yapılan değişiklik.** Değişikliğin sebebi test sayıları değil demo listeleriydi
   ve ağırlıklar yine validation'da seçildi; ama bu dürüstçe yazılmalı (yukarıdaki İngilizce paragraf). T17 iki
   sürümü de gösterdiği için şeffaflık sağlanıyor.
2. **Eski sayılar.** 7 Aralık'ta not alınmış ya da rapora yazılmış sayılar varsa CB ve hybrid'e ait olanlar artık
   geçersiz. Sayıları yalnızca `results/report_tables.md` dosyasından (veya `REPORT_BRIEF.md` Ek A'dan) kopyalayın.
3. **T16 bir vekil (proxy) ölçüm.** crowd@10 tat benzerliğini değil birlikte puanlanmayı ölçer; same-dish@10 ad bloğunu
   kayırır. "Benzer tarif doğruluğu %75" gibi bir iddia yazmayın.
4. **Demodaki "Both (hybrid)" benzer tarif modu** popüler tarifleri öne çıkarıyor (örnek: tikka masala için "Pam spray").
   Bu bir hata değil, popularity bias'ın canlı örneği; raporda tartışma bölümünde örnek olarak kullanılabilir.
   Benzer tarif için anlamlı mod "By content".
5. **Similarity değeri.** Çoğu tarifin benzerliği 0.1'in altında; 0.5 ve üstü "neredeyse aynı yemek" demek. Bu yüzden
   kartta "top x%" satırı var: tüm tariflerin yüzde kaçı en az bu kadar benzer. Listedeki sıra ile "top" değeri
   farklı görünebilir çünkü "Minimum number of ratings" filtresi az puanlı tarifleri gizliyor, "top" ise hepsine bakıyor.
6. **Python sürümü.** Bütün testler Python 3.10.12 ile geçti (brief'teki ortam). Sizin `.venv` Python 3.14; yeni paket
   gerekmiyor ama ilk çalıştırmada "Similar recipes" sekmesini bir kez deneyin.
7. **Git.** Klasörde bir git deposu açılmış ve 134 dosya stage edilmiş, ama bunlar **değişiklikten önceki dosya
   listesi**: yeni dosyalar (`recsys/ingredients.py`, `scripts/05b_tune_similar.py`, `scripts/18_collect_results.py`,
   `tests/test_ingredients.py`, `data/cb_name.npz`, `results/before_2026-12-08/` …) stage edilmemiş. Ayrıca
   `RAW_interactions.csv` (334 MB) ve `RAW_recipes.csv` (281 MB) GitHub'ın 100 MB dosya sınırını aşıyor, push reddedilir;
   `__pycache__` dosyaları da stage edilmiş. Commit etmeden önce aşağıdaki `.gitignore`'u ekleyip yeniden stage edin.
8. **Demo açıksa yeniden başlatın.** API özellik dosyalarını açılışta yüklüyor.

---

## 6. Nasıl yeniden üretilir (8 Aralık'ta çalıştırılan adımlar)

```
python scripts/02_preprocess.py          # split'ler aynı kalır, sadece malzemeler değişir
python scripts/04_build_cb_features.py
python scripts/05_tune_cb.py weights ; python scripts/05_tune_cb.py rest
python scripts/05b_tune_similar.py run 0:3 ; ... run 3:6 ; run 6:9 ; run 9:12 ; run 12:13
python scripts/05b_tune_similar.py pick
python scripts/06_run_cb.py val ; python scripts/06_run_cb.py test
python scripts/13_tune_hybrid.py 3,10 0 results/hybrid_grid_a.csv
python scripts/13_tune_hybrid.py 0.3,1,3 0,0.1,0.3 results/hybrid_grid_b.csv
python scripts/13_tune_hybrid.py 1 0.6,1,2,5 results/hybrid_grid_c.csv
python scripts/14_run_hybrid.py test
python scripts/17_run_hybrid_svd.py test
python scripts/18_collect_results.py
python scripts/15_figures.py ; python scripts/16_report_tables.py
```

## 7. Doğrulama

- Testlerin hepsi geçti: `test_metrics`, `crosscheck_evaluator`, `test_itemknn`, `test_ingredients`, `test_api`,
  `test_ui`, `test_compare_toggles`.
- 04, 06, 18 ve 16 ikinci kez çalıştırıldı: özellik dosyaları, sonuç dosyaları ve tablolar **bayt bayt aynı** çıktı.
- 03 (baseline) yeniden çalıştırıldı: eski sonuçlarla birebir aynı, yani ortam eski sayıları da aynen üretiyor.
- Split dosyalarının hash'leri değişiklikten önce ve sonra aynı.
- Bütün figürler açılıp tek tek kontrol edildi; demo (API + Streamlit) ayağa kaldırılıp denendi.

---

## 8. Silinebilecek dosyalar (silmeyi siz yapın)

### Güvenle silinebilir
| Yol | Boyut | Neden |
|---|---|---|
| `_to_delete/` | 4 KB | 8 Aralık çalışmasından kalan geçici bir parça dosyası; hiçbir yerde kullanılmıyor. |
| `app/__pycache__/`, `recsys/__pycache__/`, `scripts/__pycache__/`, `tests/__pycache__/` | ~0.5 MB | Python'un otomatik ürettiği önbellek; çalıştırınca yeniden oluşur. Git'e girmemeli. |
| `backup_before_cb_fix_2026-12-08/` | 155 MB | 8 Aralık öncesinin tam yedeği. Yeni sürümden emin olunca silin; T17 için gereken eski sonuçlar zaten `results/before_2026-12-08/` içinde. |

### İsteğe bağlı
| Yol | Boyut | Not |
|---|---|---|
| `data/cb_text_tfidf.npz` | 32 MB | 04'ün ara çıktısı, hiçbir kod okumuyor; 04 her çalıştığında yeniden yazılır. Silinirse bir şey bozulmaz. |
| `results/cb_similar_weights_part_*.csv` | birkaç KB | Sadece `05b ... pick` yeniden çalıştırılacaksa gerekli. Tutmanız önerilir (küçük). |

### Silmeyin
- `results/before_2026-12-08/` (T17 tablosu buna bakıyor; silinirse `16_report_tables.py` hata verir)
- `data/` içindeki diğer her şey, `results/` içindeki diğer her şey
- `RAW_interactions.csv`, `RAW_recipes.csv` (02 ve 07 bunları okuyor; ama git'e koymayın)
- `.venv/` (demo bunu kullanıyor; git'e koymayın)

### Önerilen `.gitignore`
```
.venv/
__pycache__/
*.pyc
RAW_interactions.csv
RAW_recipes.csv
backup_before_cb_fix_2026-12-08/
_to_delete/
data/cb_text_tfidf.npz
```
`data/cb_text.npy` 57 MB: GitHub'a gider ama uyarı verir (50 MB üstü). İsterseniz `data/` klasörünü de git dışında
tutup README'de "scripts 02 ve 04 ile üretilir" diyebilirsiniz.
