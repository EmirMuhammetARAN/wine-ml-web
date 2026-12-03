# Makine Öğrenmesi Modeli Web Dağıtım Raporu

**Proje Adı:** Şarap Kültivarı Sınıflandırma Web Uygulaması  
**Kullanılan Veri Seti:** UCI Wine Recognition Dataset (`sklearn.datasets.load_wine`)  
**Seçilen Model:** Destek Vektör Makineleri (`SVC` - RBF Çekirdek + `StandardScaler` Pipeline)  
**Web Çatısı:** Python Flask

---

## 1. Problem Tanımı ve Amaç

Bu çalışmanın amacı, laboratuvar ortamında ölçülen kimyasal özelliklere dayanarak bir şarap örneğinin hangi üzüm kültivarına (3 farklı İtalyan şarap sınıfından hangisine) ait olduğunu tahmin eden bir makine öğrenmesi modelini eğitmektir. Eğitilen modelin yalnızca geliştirme ortamında kalmaması, son kullanıcıların tarayıcı üzerinden tüm özellikleri girerek anlık tahmin ve olasılık dağılımı alabileceği, hatalı girdilere karşı korumalı bir web uygulamasına dönüştürülmesi hedeflenmiştir.

---

## 2. Veri Seti Seçimi ve Özellikler

Çalışmada UCI Machine Learning Repository kökenli ve `scikit-learn` kütüphanesinde hazır olarak sunulan **Wine Recognition** veri seti tercih edilmiştir.

- **Örnek Sayısı:** 178 adet şarap örneği (%80 eğitim: 142 örnek, %20 test: 36 örnek; katmanlı örnekleme / `stratify=y` ile).
- **Sınıf Sayısı:** 3 sınıf (`class_0`: Kültivar 1 / Barolo, `class_1`: Kültivar 2 / Grignolino, `class_2`: Kültivar 3 / Barbera).
- **Özellik Sayısı:** 13 adet sürekli sayısal kimyasal özellik:
  1. Alkol Oranı (`alcohol`, % vol)
  2. Malik Asit (`malic_acid`, g/L)
  3. Kül Miktarı (`ash`, g/L)
  4. Kül Alkalinitesi (`alcalinity_of_ash`, mEq/L)
  5. Magnezyum (`magnesium`, mg/L)
  6. Toplam Fenoller (`total_phenols`, g/L)
  7. Flavanoidler (`flavanoids`, g/L)
  8. Flavanoid Olmayan Fenoller (`nonflavanoid_phenols`, g/L)
  9. Proantosiyaninler (`proanthocyanins`, g/L)
  10. Renk Yoğunluğu (`color_intensity`, abs)
  11. Renk Tonu (`hue`, oran)
  12. Seyreltilmiş Şarapta OD280/OD315 Oranı (`od280/od315_of_diluted_wines`, oran)
  13. Prolin (`proline`, mg/L)

**Seçim Gerekçesi:** Veri seti hem çok sınıflı (multi-class) sınıflandırma için uygun bir yapı sunmakta hem de 13 adet anlamlı kimyasal özellik içermektedir. Bu sayede kullanıcı arayüzünde tüm özelliklerin eksiksiz alınması, birim ve aralık doğrulamasının yapılması gerçekçi bir senaryo olarak uygulanabilmiştir. Ayrıca dış ağ bağımlılığı olmadan doğrudan `scikit-learn` üzerinden tekrar üretilebilir olması projenin kararlılığını artırmaktadır.

---

## 3. Model Seçimi, Eğitim ve Değerlendirme

Eğitim aşamasında (`train_model.py`), aynı eğitim/test bölünmesi üzerinde üç farklı sınıflandırma algoritması 5-katlı katmanlı çapraz doğrulama (5-Fold Stratified Cross-Validation) ile karşılaştırılmıştır:

| Model | Ön İşleme | 5-Katlı CV Doğruluğu (Ort. ± Std) |
| :--- | :--- | :--- |
| **LogisticRegression** | `StandardScaler` | %97,91 ± %2,77 |
| **RandomForestClassifier** | — | %97,91 ± %2,77 |
| **SVC (RBF Çekirdek)** | `StandardScaler` | **%98,62 ± %1,69** |

**Seçim Gerekçesi:**
- Kimyasal özelliklerin ölçekleri birbirinden çok farklıdır (örneğin `hue` ~0.5–1.7 aralığında iken `proline` ~278–1680 mg/L aralığındadır). Bu nedenle `StandardScaler` ile özellik ölçeklendirme bir `Pipeline` içine alınarak veri sızıntısı (data leakage) önlenmiştir.
- Çapraz doğrulamada en yüksek ortalama doğruluğu (%98,62) ve en düşük standart sapmayı (%1,69) veren **SVC (`probability=True`)** modeli seçilmiştir.
- Seçilen model, daha önce hiç görmediği %20'lik test kümesi (36 örnek) üzerinde **%97,22** doğruluk (Accuracy) elde etmiştir.
- `probability=True` (Platt scaling) sayesinde yalnızca sınıf etiketi değil, her sınıf için güven/olasılık yüzdesi de üretilebilmektedir.

---

## 4. Teknoloji Seçimi ve Mimari Gerekçesi

- **Python & scikit-learn + joblib:** Model eğitimi, `Pipeline` yapısı sayesinde ölçekleyici ve sınıflandırıcıyı tek bir nesne (`model.joblib`) olarak serileştirmeye olanak tanımıştır. Böylece web uygulamasında ayrı bir ölçekleme kodu yazma ve eğitim/çalışma zamanı uyumsuzluğu riski ortadan kaldırılmıştır.
- **Flask:** Hafif, esnek ve üretim ortamına (REST API + HTML arayüzü) doğrudan uyarlanabilir olduğu için Flask tercih edilmiştir. Flask sayesinde:
  - Hem tarayıcı üzerinden form tabanlı interaktif kullanım (`GET/POST /`),
  - Hem de harici istemcilerin kullanabileceği JSON tabanlı tahmin servisi (`POST /api/predict`) aynı uygulama içinde sunulabilmiştir.
- **Girdi Doğrulama ve Hata Yönetimi:** Sunucu tarafında (`validate_and_parse_features`) her bir özellik için boş değer kontrolü, sayısal tür kontrolü (Türkçe virgül `,` normalizasyonu dahil), sonluluk kontrolü (`NaN`/`Inf` engelleme) ve kimyasal aralık kontrolü uygulanmıştır. Hatalı veya eksik girişlerde kullanıcıya hangi alanın neden geçersiz olduğunu açıklayan Türkçe hata mesajları gösterilmektedir.
- **Otomatik Testler:** `unittest` tabanlı `test_app.py` ile tüm 3 sınıfın doğru tahmin edildiği, hatalı/eksik girdilerin yakalandığı ve API'nin HTTP 200/400 yanıtlarını doğru döndürdüğü doğrulanmıştır.

---

## 5. Canlı Demo ve Kaynak Kod

- **GitHub Kaynak Kodu:** https://github.com/EmirMuhammetARAN/wine-ml-web
- **Canlı Web Uygulaması (Demo):** `https://wine-ml-web.onrender.com` *(Render üzerinden yayınlandığında oluşan adresi buraya yazınız. Not: Ücretsiz planda 15 dakika işlem yapılmazsa uyku moduna geçtiği için ilk açılış 20–30 saniye sürebilir.)*

