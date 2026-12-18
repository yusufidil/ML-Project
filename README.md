# BBC Haber Sınıflandırma

Proje, İngilizce BBC haberlerini beş kategoriye ayırır. `main.py` veri kontrollerini, Chi-Square özellik seçimini ve 12 model konfigürasyonunun karşılaştırmasını yürütür.

## Problem Tanımı ve Önemi

Haber kuruluşları her gün yüzlerce yeni içerik üretir. Bu içeriklerin doğru kategoriye
(iş dünyası, spor, siyaset, teknoloji, eğlence) yerleştirilmesi; arşiv yönetimi, arama,
kişiselleştirilmiş haber önerisi ve ana sayfa düzeni için gereklidir. Bu işlem elle
yapıldığında editörler için zaman alıcıdır, tutarsızlığa açıktır ve içerik hacmi arttıkça
ölçeklenmez.

Bu projede amaç, bir haber metnini içeriğine bakarak beş kategoriden birine otomatik olarak
atayan bir denetimli sınıflandırma sistemi kurmaktır. Pratik faydaları:

- Yeni haberlerin otomatik etiketlenmesi ve editör iş yükünün azaltılması
- Okuyucuya ilgi alanına göre içerik önerilmesi
- Büyük haber arşivlerinin tutarlı biçimde düzenlenmesi
- Aynı yaklaşımın spam filtreleme, müşteri şikâyeti yönlendirme gibi diğer metin
  sınıflandırma problemlerine uyarlanabilmesi

Projede TF-IDF ile metin temsili, Chi-Square ile özellik seçimi ve dört farklı sınıflandırma
algoritması karşılaştırılmıştır.


## Deney sonuçları

Eğitim çapraz doğrulamasında en yüksek makro F1 skorunu TF-IDF ve Chi-Square kullanan Linear SVM elde etti (%97,34). 425 haberlik test kümesinde doğruluk %97,65, makro F1 %97,64 oldu. Chi-Square özellik sayısını 26.935’ten 6.734’e düşürdü. TF-IDF kullanan iki Linear SVM konfigürasyonu testte aynı makro F1 skoruna ulaştı.

![12 model konfigürasyonunun test makro F1 karşılaştırması](results/model_comparison.png)

## Veri seti

`bbc-text.csv`, `text` ve `category` sütunlarıyla 2.225 haber kaydı içerir. Kategoriler `business`, `entertainment`, `politics`, `sport` ve `tech`. [Kaggle veri seti](https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category)
## Veri Seti Referansı

Kullanılan veri seti, BBC'nin 2004-2005 yıllarına ait haber makalelerinden oluşan BBC News
veri setidir. Kaggle üzerinden alınmıştır:
[BBC Fulltext and Category](https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category).

Veri setinin özgün kaynağı:

> D. Greene and P. Cunningham. "Practical Solutions to the Problem of Diagonal Dominance
> in Kernel Document Clustering", Proc. 23rd International Conference on Machine Learning
> (ICML), 2006, pp. 377-384.

Not: Veri seti başlık değil, tam metinli haber içerir. Bu tercih, TF-IDF için daha zengin
kelime istatistiği sağladığından bilinçli yapılmıştır. [Gerekirse düzenleyin.]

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
## Ön İşleme Adımları

1. **Veri temizleme:** Boş etiketli veya vektörleştirilebilir kelime içermeyen satırlar
   çıkarıldı. Küçük harfe çevirme ve token birleştirme sonrası aynı olan metinler gruplandı;
   birden çok etiket taşıyan gruplar çıkarıldı, tutarlı gruplarda ilk kayıt korundu.
   Bu adımlar veri bölünmeden önce uygulandı, böylece aynı haberin hem eğitimde hem testte
   yer alması (veri sızıntısı) engellendi.
2. **Eksik değerler:** [Eksik değer sayısını yazın, örn. "text ve category sütunlarında
   boş kayıt bulunmadı / X kayıt çıkarıldı".]
3. **Metin temsili:** Bag of Words ve TF-IDF. [Stop-word çıkarımı: evet/hayır (İngilizce
   stop-word listesi). N-gram aralığı: örn. (1,1) veya (1,2). min_df / max_df / max_features
   değerleri. Küçük harfe çevirme: evet.] Stemming/lemmatization: [uygulandı / uygulanmadı,
   nedeni].
4. **Özellik ölçekleme:** TF-IDF vektörleri L2 normalizasyonlu olduğundan ayrıca ölçekleme
   gerekmemiştir. [Kodunuzda varsayılan norm kullanılıyorsa bu cümle doğrudur.]
5. **Özellik seçimi:** Chi-Square ile en yüksek puanlı %25 özellik seçildi
   (26.935 → 6.734). Vektörleştirici ve seçici, `Pipeline` içinde yalnızca eğitim verisinde
   öğrenildi.
6. **Veri bölme:** Sınıf oranları korunarak %80 eğitim / %20 test (`random_state=42`).

## Deney tasarımı

- Boş etiketli veya vektörleştirilebilir kelime içermeyen satırlar çıkarılır. Küçük harfe çevirme ve token birleştirme sonucunda aynı olan metinler gruplanır. Birden çok etiket taşıyan gruplar çıkarılır ve tutarlı grupların ilk kaydı korunur. Bu adımlar veri bölünmeden önce uygulanır.
- Temiz veri sınıf oranları korunarak %80 eğitim ve %20 test olarak ayrılır (`random_state=42`). Tüm modeller aynı ayrımı kullanır.
- Lojistik Regresyon, Multinomial Naive Bayes, Random Forest (150 ağaç) ve Linear SVM üç metin temsiliyle denenir. Temsiller Bag of Words, TF-IDF ve Chi-Square ile en yüksek puanlı %25 özelliği seçilmiş TF-IDF’dir. İki TF-IDF koşulunda aynı vektörleştirici ayarları kullanılır.
- Vektörleştirici ve özellik seçici, scikit-learn `Pipeline` içinde yalnızca ilgili eğitim verisinde öğrenilir. Üç katlı stratified çapraz doğrulamada ortalama makro F1 skoru en yüksek konfigürasyon seçilir. Eşitlikte deney sırasındaki ilk konfigürasyon seçilir.
- Her konfigürasyon tüm eğitim kümesinde yeniden eğitilir ve ayrılmış test kümesinde değerlendirilir. Eğitim süresi son `fit` çağrısını, vektörleştirme ve varsa özellik seçimi dahil, saniye cinsinden ölçer. Çapraz doğrulama, tahmin ve grafik üretimi bu ölçümün dışındadır.

## Çıktılar
## Sonuçların Yorumu

### Genel sonuç

En iyi model, TF-IDF + Chi-Square kullanan Linear SVM oldu (CV makro F1: %97,34; test
doğruluğu: %97,65; test makro F1: %97,64). 425 örnekli test kümesinde %97,65 doğruluk,
yaklaşık 10 yanlış sınıflandırılmış haber anlamına gelir.

### Neden Linear SVM en iyi sonucu verdi?

- Haber metinleri TF-IDF ile çok yüksek boyutlu ve seyrek vektörlere dönüşür. Bu tür
  verilerde sınıflar çoğu zaman doğrusal bir hiper düzlemle iyi ayrılabilir; Linear SVM
  marjin maksimizasyonu sayesinde bu yapıda güçlü ve genellemesi iyidir.
- Kategorileri ayıran kelimeler belirgindir (ör. spor için "match", "league"; iş dünyası
  için "bank", "shares"), bu da doğrusal ayrımı kolaylaştırır.
- Random Forest, seyrek ve çok boyutlu veride her ağaçta az sayıda özelliğe bakar ve çok
  sayıdaki zayıf kelime sinyalini verimli kullanamaz. [Sonuçlarınızda RF geride kaldıysa
  yazın: "RF'in test makro F1 değeri X oldu."]
- Multinomial Naive Bayes hızlıdır ve kelime sayımlarıyla doğal uyumludur, ancak özellik
  bağımsızlığı varsayımı nedeniyle SVM ve Lojistik Regresyon'un ayırıcı gücünün gerisinde
  kalabilir. [Sonuçla teyit edin.]
- Lojistik Regresyon, Linear SVM'e benzer doğrusal bir sınıflandırıcıdır; aradaki fark
  küçüktür. [Fark: X puan.]

### Chi-Square özellik seçiminin etkisi

Chi-Square özellik sayısını yaklaşık %75 azalttı. İki TF-IDF Linear SVM konfigürasyonu
testte aynı makro F1 değerine ulaştı. Yani bilgi içermeyen özelliklerin çıkarılması
doğruluğu düşürmedi; modeli daha küçük, daha hızlı ve yorumlanabilir hale getirdi
(bkz. `top_keywords.png`, `training_time.png`).

### Hata analizi

Karışıklık matrisine (`confusion_matrix.png`) ve `classification_reports.csv` dosyasına göre:

- En yüksek F1: [sınıf adı, F1 değeri] (genellikle `sport` ve `politics` ayırt edici
  kelimeler nedeniyle en kolay sınıflardır)
- En düşük F1: [sınıf adı, F1 değeri]
- En sık karışan çift: [ör. business ↔ politics veya tech ↔ business] ([N] haber).
  Olası neden: Bu kategoriler ortak kelime dağarcığını paylaşır (ekonomi politikası,
  şirket regülasyonları, teknoloji şirketlerinin finansal haberleri), dolayısıyla bir
  haber iki kategoriye de makul biçimde ait olabilir.
- Yanlış sınıflanan 2-3 haberin `predictions.csv` içinden incelenmesi: [kısa örnek]

## Sınırlılıklar

- **Tek veri seti:** Sonuçlar yalnızca BBC haberleri için geçerlidir; başka kaynaklara
  (farklı yayın dili, üslup, dönem) genelleme test edilmemiştir.
- **Dönem ve dil:** Haberler 2004-2005 dönemine aittir ve İngilizcedir. Güncel konular ve
  kelime dağarcığı farklı olabilir. Türkçe gibi morfolojik olarak zengin dillerde ek
  ön işleme gerekir.
- **Küçük test kümesi:** 425 örneklik test kümesinde birkaç haberin farklı sınıflanması
  yüzdeyi belirgin değiştirir. Tek bir ayrıma dayanıldığı için güven aralığı geniştir.
- **Sınırlı CV:** Model seçimi 3 katlı çapraz doğrulama ile yapılmıştır; daha fazla kat
  veya tekrarlı CV daha kararlı bir tahmin verebilir.
- **Hiperparametre ayarı:** [Kapsamlı bir GridSearch/RandomSearch yapılmadıysa belirtin.]
- **Kategori sayısı:** Yalnızca beş geniş kategori vardır; alt konu veya çok etiketli
  (bir haberin birden çok kategoriye ait olduğu) durumlar kapsanmaz.
- **Bağlam kaybı:** TF-IDF kelime sırasını ve anlamsal bağlamı görmez. Gelecekte
  word embedding veya transformer tabanlı (ör. BERT) modeller denenebilir.

## Kaynaklar

1. D. Greene and P. Cunningham, "Practical Solutions to the Problem of Diagonal Dominance
   in Kernel Document Clustering", ICML 2006, pp. 377-384.
2. BBC Fulltext and Category (Kaggle): https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 12, 2011,
   pp. 2825-2830.
   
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
