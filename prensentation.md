# BBC News Category Classification — Sunum Rehberi

**Sunum planı:** 12 ana slayt, yaklaşık 9 dakika, ardından soru-cevap. Slayt başlıkları ve konuşma notları Türkçe, proje adı ve sınıf etiketleri İngilizce. Aşağıdaki **Slayta yaz** bölümleri ekranda gösterilecek içeriği, **Konuşma notu** bölümleri sunarken söyleyebileceğin metni içerir. Görseller projenin kendi `results/` klasöründen gelir.

**Anlatımın ana sonucu:** Eğitim çapraz doğrulamasında seçilen TF-IDF + Chi-Square + Linear SVM, 425 test haberinde %97,65 doğruluk ve %97,64 makro F1 verdi. Aynı sınıflandırıcının TF-IDF koşuluna göre yaklaşık %75 daha az özellik kullandı ve test makro F1 skoru aynı kaldı.

## 1. Kapak — 15 saniye

**Slayta yaz**

> **BBC News Category Classification**
>
> TF-IDF, Chi-Square Feature Selection ve Model Karşılaştırması
>
> [Ad Soyad / Grup] · [Ders] · [Tarih]

**Yerleşim:** Başlık ve alt başlığı sol hizala. Kapakta grafik kullanma. İlk görsel veri seti slaydında gelsin.

**Konuşma notu:** “BBC haber metinlerini beş kategoriye ayırdık. Dört algoritmayı üç metin temsiliyle karşılaştırdık ve özellik seçiminin performansa etkisini ölçtük.”

## 2. Problem tanımı ve pratik önemi — 35 saniye

**Slayta yaz**

- **Girdi:** İngilizce haber metni.
- **Çıktı:** `business`, `entertainment`, `politics`, `sport` veya `tech`.
- **Kullanım:** Otomatik haber etiketleme, arşivde gezinme ve haber akışını kategorilere ayırma.
- **Araştırma sorusu:** Chi-Square ile özellik sayısını azaltırken sınıflandırma performansını koruyabilir miyiz?

**Yerleşim:** Araştırma sorusunu alta al. Üstte üç kutuyla “Haber metni → Sınıflandırıcı → Kategori” akışını göster. Burada sonuç grafiği kullanma.

**Konuşma notu:** “Bu, her habere tek etiket atanan çok sınıflı bir problem. Otomatik etiketleme büyük bir arşivi düzenlemeyi kolaylaştırabilir. Eğitim ve sayısal değerlendirme BBC’nin tam haber metinleriyle yapıldı. Sunumun sonunda kısa metin demosu da göstereceğim.”

## 3. Veri seti ve sınıf dağılımı — 45 saniye

**Slayta yaz**

- BBC News veri seti, Kaggle üzerinden erişilen `bbc-text.csv`.
- 2.225 kaynak kayıt, 2.122 temiz haber, 5 kategori.
- Sütunlar: `text` ve `category`.
- Temiz dağılım: Business 502, Entertainment 369, Politics 403, Sport 502, Tech 346.

**Görsel ve yerleşim:** Solda veri bilgileri, sağda slaydın yaklaşık %55’ini kaplayacak şekilde [dataset_distribution.png](results/dataset_distribution.png). Grafiğin altında “Temizlik sonrası haber sayıları” yaz. Kaynak atfını sol alt köşeye koy.

![Temizlik sonrası sınıf dağılımı](results/dataset_distribution.png)

**Konuşma notu:** “Temizlikten sonra iş dünyası ve spor 502’şer haberle en büyük, teknoloji 346 haberle en küçük sınıf. Eğitim ve test ayrımında sınıf oranlarını koruduk. Model seçiminde de her sınıfa eşit ağırlık veren makro F1 kullandık.”

**Kaynak:** [BBC Fulltext and Category — Kaggle](https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category)

## 4. Ön işleme ve veri sızıntısını önleme — 45 saniye

**Slayta yaz**

> 2.225 kayıt → Temizlik ve tekrar kontrolü → 2.122 haber → 1.697 eğitim + 425 test

- Boş etiketi veya kullanılabilir kelimesi olmayan kayıt: **0**
- Çelişkili etiketli kayıt: **0**
- Token düzeyinde tekrar: **103**
- Yaklaşık %80 eğitim / %20 test, sınıf oranları korunarak bölme.

**Yerleşim:** Akışı üst yarıya yatay yerleştir. Alta iki kutu koy. **Eğitim** kutusunda “Vektörleştiriciyi ve varsa Chi-Square seçiciyi öğren”, **Test** kutusunda “Aynı dönüşümleri uygula ve skorla” yaz.

**Konuşma notu:** “Metinleri küçük harfe dönüştürüp token dizileri aynı olan kayıtları, veri bölünmeden önce tekilleştirdik. Vektörleştirici ve özellik seçici scikit-learn Pipeline içinde. Çapraz doğrulamanın her katında yalnızca o katın eğitim verisinden öğrenildiler. Test kümesi model seçiminde kullanılmadı.”

## 5. Metin temsilleri ve model geliştirme — 55 saniye

**Slayta yaz**

| Metin temsili | Ne yapıyor? |
| --- | --- |
| Bag of Words | Kelimelerin belgede kaç kez geçtiğini sayar. |
| TF-IDF | Belgede öne çıkan, koleksiyon genelinde daha seyrek görülen kelimelere daha yüksek ağırlık verir. Varsayılan L2 normalizasyonu uygulanır. |
| TF-IDF + Chi-Square | Eğitim etiketleriyle en güçlü istatistiksel ilişkiyi gösteren yaklaşık %25 özelliği tutar. |

**Dört algoritma:** Lojistik Regresyon, Multinomial Naive Bayes, Random Forest (150 ağaç) ve Linear SVM (`LinearSVC`).

**Yerleşim:** Tablo üstte. Dört modeli altta tek satır veya iki sütunda göster. Sağ alt köşeye “4 algoritma × 3 temsil = 12 deney” yaz.

**Konuşma notu:** “Bag of Words başlangıç karşılaştırmasıydı. TF-IDF kelimeleri ağırlıklandırdı, Chi-Square ise etiketlerle ilişkisine göre özellik alt kümesi seçti. TF-IDF kullanılan iki koşul aynı vektörleştirici ayarlarına sahip, böylece seçimin etkisini aynı sınıflandırıcı üzerinde inceleyebiliyoruz.”

## 6. Değerlendirme protokolü — 40 saniye

**Slayta yaz**

1. Her konfigürasyonu eğitim verisinde aynı **3 katlı stratified çapraz doğrulama** ile değerlendir.
2. Ortalama **makro F1** en yüksek konfigürasyonu seç.
3. Her konfigürasyonu 1.697 haberin tamamında yeniden eğit ve aynı 425 test haberi üzerinde ölç.

**Yerleşim:** Üç adımı solda, metrikleri sağda göster. Skor slaytlarını bunun ardından getir.

| Metrik | Açıklama |
| --- | --- |
| Accuracy | Tüm test haberlerinin doğru sınıflandırılan oranı. |
| Precision | Bir sınıfa atanan haberlerin ne kadarı gerçekten o sınıfta? |
| Recall | Bir sınıftaki haberlerin ne kadarı yakalandı? |
| F1 | Precision ve recall’un harmonik ortalaması. Makro F1, sınıf F1 skorlarını eşit ağırlıkla ortalar. |

**Konuşma notu:** “Modeli eğitim çapraz doğrulamasındaki makro F1 ile seçtik. Birazdan göreceğimiz karşılaştırma grafiği test skorlarını gösteriyor. Test sonuçları, seçim yapıldıktan sonra ayrılmış haberlerde performansı incelemek için kullanıldı.”

## 7. On iki modelin test sonuçları — 65 saniye

**Slayta yaz**

- Seçilen model: **TF-IDF + Chi-Square + Linear SVM**.
- Eğitim çapraz doğrulama makro F1: **%97,34**.
- Test: **%97,65 accuracy · %97,78 makro precision · %97,53 makro recall · %97,64 makro F1**.

**Görsel ve yerleşim:** [model_comparison.png](results/model_comparison.png) slaydın ana görseli. Grafiği tam genişliğe yakın yerleştir, legend’i kırpma. Dört test metriğini kısa bir bantta grafiğin altına koy. Tam sayısal tabloyu ekte tut.

![On iki konfigürasyonun test makro F1 karşılaştırması](results/model_comparison.png)

**Konuşma notu:** “Linear SVM, iki TF-IDF koşulunda da %97,64 test makro F1 verdi. Chi-Square’lı sürüm eğitim çapraz doğrulamasında %97,34, özellik seçimsiz TF-IDF sürümü %97,19 aldı. Bu 0,14 yüzde puanlık fark tek başına istatistiksel bir üstünlük kanıtı değil. Bag of Words ile Multinomial Naive Bayes’in %96,83 çapraz doğrulama skoru da güçlü bir başlangıç sonucu.”

**Sayısal kaynak:** [model_comparison.csv](results/model_comparison.csv)

## 8. Chi-Square etkisi ve eğitim süresi — 55 saniye

**Slayta yaz**

- **26.935 → 6.734 özellik** (yaklaşık %75 azalma).
- Linear SVM test makro F1: **%97,64 → %97,64**.
- Son eğitim süresi, aynı iki koşulda: **0,255 sn → 0,242 sn**.

**Görsel ve yerleşim:** Solda [feature_selection.png](results/feature_selection.png), sağda [training_time.png](results/training_time.png). Sağdaki geniş grafiğe biraz daha fazla alan ayır. Yazılar projeksiyonda küçük kalıyorsa özellik grafiğini ana slaytta, süre grafiğini ekte tam genişlikte göster.

![Chi-Square öncesi ve sonrası özellik sayısı](results/feature_selection.png)

![On iki konfigürasyonun son eğitim süreleri](results/training_time.png)

**Konuşma notu:** “Bu deneyde asıl kazanım daha küçük bir özellik kümesiyle aynı test skorunu almak. Süre farkı küçük ve tek bir Mac çalıştırmasından geliyor. Ölçüm, vektörleştirme ve varsa özellik seçimi dahil son eğitim çağrısını kapsıyor. Çapraz doğrulama, tahmin ve grafik üretimi bu sürenin dışında.”

## 9. Hata analizi — 55 saniye

**Slayta yaz**

- **415 doğru · 10 yanlış** tahmin.
- Sport: **100/100** haber doğru sınıflandırıldı.
- En sık tek hata yönü: **tech → business**, 3 haber.
- Business ile politics arasında iki yönde **ikişer** hata.

**Görsel ve yerleşim:** [confusion_matrix.png](results/confusion_matrix.png) solda, bulgular sağda. Kareye yakın görselin oranını koru. Köşegen hücrelerden sonra önce tech satırındaki business sütununu işaret et.

![Seçilen modelin test karışıklık matrisi](results/confusion_matrix.png)

**Konuşma notu:** “Satırlar gerçek sınıfları, sütunlar tahminleri gösteriyor. Köşegen doğru tahminlerden oluşuyor. Teknoloji haberlerinin üçünün business olarak etiketlenmesi, şirketler veya ürün pazarları gibi ortak kelimelerle ilişkili olabilir. Matris hata yönünü gösteriyor. Kesin nedeni belirlemek için ilgili metinleri incelemek gerekir. Sport’un kusursuz sonucu bu 100 test örneği için geçerli.”

**Sayısal kaynaklar:** [predictions.csv](results/predictions.csv), [classification_reports.csv](results/classification_reports.csv)

## 10. Hangi kelimeler kategorileri ayırıyor? — 45 saniye

**Slayta yaz**

- Business: `bank`, `oil`, `growth`
- Entertainment: `film`, `band`, `album`
- Politics: `labour`, `election`, `blair`
- Sport: `cup`, `england`, `match`
- Tech: `mobile`, `users`, `technology`

**Görsel ve yerleşim:** Dikey [top_keywords.png](results/top_keywords.png) görselini slaydın sağında yükseklik sınırına göre yerleştir. Kelimeler uzaktan okunmuyorsa ana slaytta soldaki üç kelimelik örnekleri büyüt ve grafiğin tamamını ekte göster. Politics ve sport panelleri üzerinden iki örnek vermek yeterli.

![Eğitim verisinde kategorilerle ilişkili anahtar kelimeler](results/top_keywords.png)

**Konuşma notu:** “Bu görsel, ayrı bir yorumlama adımında sadece eğitim metinlerinden hazırlandı. Her sınıf için o sınıfta daha fazla ağırlık alan yüksek Chi-Square puanlı kelimeleri gösteriyor. Bunlar Linear SVM katsayıları olarak yorumlanmamalı. Blair gibi kişi adları, veri setinin dönemine özgü sinyallere örnek.”

## 11. Kısa haber demosu — 35 saniye

**Slayta yaz**

| Kısa metin | Tahmin |
| --- | --- |
| The central bank cut interest rates after inflation eased. | **business** |
| The striker scored twice as his football team won the league match. | **sport** |
| The software company released a security update for its smartphone operating system. | **tech** |

**Yerleşim:** Büyük metinli tablo kullan. Hızlı sunumda tek bir örneği sesli oku, diğerlerinin sonucu ekranda kalsın. Yeni grafik ekleme.

**Konuşma notu:** “Üç örnek burada gösteriliyor. Programdaki beş örnek haberin tamamı beklenen kategoriyi verdi. Bu küçük demo, modelin kısa bir metinden çıktı üretebildiğini gösteriyor. %97,64 makro F1, tam haberlerden oluşan ayrılmış test kümesine ait. Kısa haberler için ayrı bir test skoru hesaplanmadı.”

Demo komutu, proje klasöründeki etkin sanal ortamda çalıştırılır. Komut deneyleri yeniden eğitir ve ardından örneği sınıflandırır. Sunum süresi sınırlıysa doğrulanmış çıktıları slayttan göster.

```bash
python main.py --text "The central bank cut interest rates after inflation eased."
```

## 12. Sonuç, sınırlılıklar ve sonraki deney — 60 saniye

**Slayta yaz**

- **Sonuç:** Linear SVM + TF-IDF + Chi-Square, testte **%97,64 makro F1** verdi.
- **Özellik seçimi:** Yaklaşık **%75 daha az özellik**, aynı TF-IDF Linear SVM test makro F1 skoru.
- **Kapsam:** Tek İngilizce BBC veri seti, beş kategori ve bir ayrılmış test kümesi.
- **Sonraki deney:** Aynı test haberlerinin ilk bir veya iki cümlesiyle kısa metin performansını ayrıca ölçmek.

**Yerleşim:** Sol sütunda sonuç ve özellik seçimi. Sağ sütunda kapsam ile sonraki deney. Bu slaytta yeni görsel kullanma.

**Konuşma notu:** “Olası bir açıklama, TF-IDF ile ağırlıklandırılan seyrek kelime özelliklerinde kategorilerin doğrusal sınırlarla iyi ayrılması. Chi-Square, bu ayrım için yeterli sinyali daha küçük bir özellik kümesinde tutmuş olabilir. Modelin güncel haber kaynaklarına, başka dillere veya yalnızca başlıklara genellenebilirliği bu deneyde ölçülmedi. Özellikle dönem ve kaynak değişimi, kelime dağılımını değiştirerek performansı etkileyebilir.”

## Ek A — On iki konfigürasyonun tam skor tablosu

Bunu soru-cevap için sonuç slaydının arkasında hazır tut. Tablo eğitim çapraz doğrulama makro F1 sırasındadır. Bütün değerler yüzde ve iki ondalık basamakla verilmiştir.

| Temsil | Model | CV makro F1 | Test accuracy | Test makro F1 |
| --- | --- | ---: | ---: | ---: |
| TF-IDF + Chi-Square | Linear SVM | 97,34 | 97,65 | 97,64 |
| TF-IDF | Linear SVM | 97,19 | 97,65 | 97,64 |
| Bag of Words | Multinomial Naive Bayes | 96,83 | 96,24 | 96,12 |
| TF-IDF | Lojistik Regresyon | 96,36 | 96,24 | 96,17 |
| TF-IDF + Chi-Square | Lojistik Regresyon | 96,19 | 96,47 | 96,40 |
| Bag of Words | Linear SVM | 96,18 | 96,71 | 96,59 |
| Bag of Words | Lojistik Regresyon | 95,23 | 96,94 | 96,92 |
| TF-IDF + Chi-Square | Multinomial Naive Bayes | 94,30 | 95,53 | 95,44 |
| TF-IDF + Chi-Square | Random Forest | 94,19 | 96,24 | 96,24 |
| Bag of Words | Random Forest | 93,92 | 95,06 | 95,06 |
| TF-IDF | Random Forest | 93,54 | 95,06 | 95,01 |
| TF-IDF | Multinomial Naive Bayes | 91,40 | 93,88 | 93,66 |

## Ek B — Seçilen modelin sınıf bazlı skorları

| Sınıf | Precision (%) | Recall (%) | F1 (%) | Test haberi |
| --- | ---: | ---: | ---: | ---: |
| Business | 94,23 | 97,03 | 95,61 | 101 |
| Entertainment | 98,65 | 98,65 | 98,65 | 74 |
| Politics | 97,50 | 96,30 | 96,89 | 81 |
| Sport | 100,00 | 100,00 | 100,00 | 100 |
| Tech | 98,51 | 95,65 | 97,06 | 69 |
| Makro ortalama | 97,78 | 97,53 | 97,64 | 425 |

## Ek C — Soru-cevap hazırlığı

- **Neden makro F1?** Her kategoriye eşit ağırlık verir. En çok örneği olan sınıflar, tek başına değerlendirmeyi belirlemez.
- **Chi-Square performansı artırdı mı?** Linear SVM için çapraz doğrulama ortalaması biraz yükseldi, test makro F1 aynı kaldı. Ölçülen belirgin fark özellik sayısındaki azalmaydı. Etki modele göre değişti. Örneğin TF-IDF kullanan Random Forest’ta test makro F1 %95,01’den %96,24’e çıktı.
- **Naive Bayes neden Bag of Words ile daha iyi olabilir?** Multinomial Naive Bayes kelime olaylarının sayımlarıyla doğal biçimde çalışır. Bu veri setindeki sonuç, olası bir neden olarak buna işaret eder.
- **Veri sızıntısını nasıl engellediniz?** Tekrarları ayırmadan önce kaldırdık. Dönüşümler ve özellik seçimi her eğitim katında yeniden öğrenildi. Nihai seçimde test skorunu kullanmadık.
- **Model her haber kaynağında aynı sonucu verir mi?** Bu deney BBC veri setinde ölçüldü. Farklı kaynak, dönem, dil ve kısa metin performansı ayrı değerlendirme gerektirir.

## Son düzen ve dosya kontrolü

- Slaytları **16:9** hazırla. Gövde yazısında yaklaşık 24 punto, başlıklarda 32–38 punto kullan. Uzun tablo ve konuşma metinlerini ek slaytlara veya sunucu notlarına taşı.
- Grafik dosyalarını mevcut PNG’lerden ekle. Ekran görüntüsü alma, renk açıklamalarını ve eksen etiketlerini koru.
- Sonuç slaytlarında `CV` ile `test` değerlerini açıkça etiketle. **%97,65 doğruluk**, **%97,64 makro F1** ve **%97,34 CV makro F1** farklı değerler.
- Hocanın yedi kriterinin yerleri: **problem 2**, **veri kaynağı 3**, **ön işleme 4–5**, **model geliştirme 5–7**, **değerlendirme 6–9**, **sonuç ve tartışma 7–12**, **sunum 1–12**.
- Sunumun sonuna Kaggle veri seti bağlantısını, proje kodunu ve sonuç dosyalarının adlarını kısa kaynak listesi olarak ekle. [Deney kodu](main.py) · [README](README.md) · [Model karşılaştırması](results/model_comparison.csv) · [Sınıflandırma raporları](results/classification_reports.csv) · [Test tahminleri](results/predictions.csv)
