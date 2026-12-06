# BBC Haber Sınıflandırma

Proje, İngilizce BBC haberlerini beş kategoriye ayırır. `main.py` veri kontrollerini, Chi-Square özellik seçimini ve 12 model konfigürasyonunun karşılaştırmasını yürütür.

## Deney sonuçları

Eğitim çapraz doğrulamasında en yüksek makro F1 skorunu TF-IDF ve Chi-Square kullanan Linear SVM elde etti (%97,34). 425 haberlik test kümesinde doğruluk %97,65, makro F1 %97,64 oldu. Chi-Square özellik sayısını 26.935’ten 6.734’e düşürdü. TF-IDF kullanan iki Linear SVM konfigürasyonu testte aynı makro F1 skoruna ulaştı.

![12 model konfigürasyonunun test makro F1 karşılaştırması](results/model_comparison.png)

## Veri seti

`bbc-text.csv`, `text` ve `category` sütunlarıyla 2.225 haber kaydı içerir. Kategoriler `business`, `entertainment`, `politics`, `sport` ve `tech`. [Kaggle veri seti](https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category)

## VS Code terminalinde çalıştırma

Proje klasörünü aç ve ilk kurulum için Python 3.11 veya üzeriyle aşağıdaki komutları çalıştır.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Sanal ortam etkinse sonraki çalıştırmalarda `python main.py` yeterli. Program beş örnek haberin beklenen ve tahmin edilen kategorilerini terminalde gösterir. Kendi haber metnini aynı çalıştırmaya eklemek için `--text` kullanabilirsin. Bayrağı birden fazla haber için tekrarlayabilirsin.

```bash
python main.py --text "The central bank cut interest rates after inflation eased."
```

## Deney tasarımı

- Boş etiketli veya vektörleştirilebilir kelime içermeyen satırlar çıkarılır. Küçük harfe çevirme ve token birleştirme sonucunda aynı olan metinler gruplanır. Birden çok etiket taşıyan gruplar çıkarılır ve tutarlı grupların ilk kaydı korunur. Bu adımlar veri bölünmeden önce uygulanır.
- Temiz veri sınıf oranları korunarak %80 eğitim ve %20 test olarak ayrılır (`random_state=42`). Tüm modeller aynı ayrımı kullanır.
- Lojistik Regresyon, Multinomial Naive Bayes, Random Forest (150 ağaç) ve Linear SVM üç metin temsiliyle denenir. Temsiller Bag of Words, TF-IDF ve Chi-Square ile en yüksek puanlı %25 özelliği seçilmiş TF-IDF’dir. İki TF-IDF koşulunda aynı vektörleştirici ayarları kullanılır.
- Vektörleştirici ve özellik seçici, scikit-learn `Pipeline` içinde yalnızca ilgili eğitim verisinde öğrenilir. Üç katlı stratified çapraz doğrulamada ortalama makro F1 skoru en yüksek konfigürasyon seçilir. Eşitlikte deney sırasındaki ilk konfigürasyon seçilir.
- Her konfigürasyon tüm eğitim kümesinde yeniden eğitilir ve ayrılmış test kümesinde değerlendirilir. Eğitim süresi son `fit` çağrısını, vektörleştirme ve varsa özellik seçimi dahil, saniye cinsinden ölçer. Çapraz doğrulama, tahmin ve grafik üretimi bu ölçümün dışındadır.

## Çıktılar

Her başarılı çalıştırma aşağıdaki dosyaları `results/` klasörüne yazar.

| Dosya | İçerik |
| --- | --- |
| `model_comparison.csv` | 12 konfigürasyon için çapraz doğrulama makro F1, test doğruluğu, makro precision, makro recall, makro ve ağırlıklı F1, eğitim süresi ve özellik sayıları |
| `predictions.csv` | Her konfigürasyon ve test haberi için gerçek ve tahmin edilen sınıf. `record_id` başlık hariç kaynak CSV’deki 1 tabanlı kayıt sırasıdır. |
| `classification_reports.csv` | Sınıf bazında ve ortalama precision, recall, F1 ve örnek sayısı |
| `dataset_distribution.png` | Temiz veri setindeki kategori dağılımı |
| `model_comparison.png` | 12 konfigürasyonun test makro F1 skorları |
| `confusion_matrix.png` | Eğitim çapraz doğrulamasıyla seçilen modelin test karışıklık matrisi |
| `feature_selection.png` | Chi-Square uygulanmadan önce ve sonra özellik sayıları |
| `training_time.png` | Konfigürasyonların son eğitim süreleri |
| `top_keywords.png` | Eğitim verisinde her kategoriyle pozitif ilişkili ve Chi-Square puanı en yüksek sekiz kelime |
