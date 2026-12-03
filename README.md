# Şarap Kültivarı Sınıflandırma Web Uygulaması

**Canlı Demo:** https://wine-ml-web.onrender.com/

Bu proje, UCI Wine Recognition (`scikit-learn` `load_wine`) veri seti üzerinde eğitilmiş bir makine öğrenmesi modelini **Flask** kullanarak interaktif bir web uygulamasına dönüştürür.

## Özellikler

- **Tüm Özelliklerin Girişi:** Modelin ihtiyaç duyduğu 13 kimyasal özelliğin tamamı web arayüzünden girilebilir.
- **Anlaşılır Tahmin Çıktısı:** Tahmin edilen şarap sınıfı (Kültivar 1/2/3), açıklaması, güven skoru ve tüm sınıflar için olasılık yüzdesi çubukları gösterilir.
- **Hata Yönetimi ve Doğrulama:** Boş bırakılan alanlar, sayısal olmayan değerler, `NaN`/`Inf` ve fiziksel aralık dışı girdiler için kullanıcıya alan bazlı Türkçe hata mesajları gösterilir. Türkçe ondalık virgül (`,`) kullanımı da desteklenir.
- **REST API Desteği:** `POST /api/predict` uç noktası üzerinden JSON formatında tahmin alınabilir.
- **Hızlı Test:** Arayüzdeki *"Örnek: Sınıf 0 / 1 / 2"* butonları ile tek tıkla örnek değerler doldurulabilir.

## Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

2. Modeli eğitin (isteğe bağlı, eğitilmiş `model.joblib` ve `model_metadata.json` repoda hazırdır):
   ```bash
   python train_model.py
   ```

3. Web uygulamasını başlatın:
   ```bash
   python app.py
   ```

4. Tarayıcıda `http://127.0.0.1:5000` adresini açın.

## Testleri Çalıştırma

```bash
python -m unittest test_app.py -v
```

## Proje Dosyaları

- `train_model.py`: Veri setini yükler, 3 farklı modeli 5-katlı çapraz doğrulama ile karşılaştırır ve en iyi modeli (`model.joblib`) kaydeder.
- `app.py`: Flask web sunucusu, girdi doğrulama katmanı ve `/api/predict` uç noktası.
- `templates/index.html` & `static/style.css`: Kullanıcı arayüzü.
- `test_app.py`: Arayüz, doğrulama ve API testleri.
- `RAPOR.md`: Ödev kapsamında istenen 1-2 sayfalık teknik rapor.
