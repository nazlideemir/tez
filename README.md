# Startup Interviews veri kümesi: anotasyon ve ilk model

Bu temel, [Glavin001/startup-interviews](https://huggingface.co/datasets/Glavin001/startup-interviews) veri kümesini yerel olarak indirir ve insan anotasyonu için CSV hazırlar. Tezin üç hedefi:

- `label_ip`: Erfindungsleidenschaft / Invention Passion
- `label_go`: Wachstumsorientierung / Growth Orientation
- `label_ceo`: Kreislaufwirtschaftsorientierung / Circular Economy Orientation

## Önemli veri sınırı

Veri kümesi İngilizcedir, 554 satırlık bir podcast/girişimcilik görüşmesi derlemesidir ve `instruction`, `input`, `output`, `title`, `start` alanlarını içerir. Konuşmacıların tamamı doğrulanmış kurucular değildir; dolayısıyla bu veri, kurucu iletişimini temsil ettiği varsayılarak nihai tez korpusu veya geçerleme verisi olarak kullanılmamalıdır. Öncelikle kodlama şemasını pilotlamak ve araç zincirini denemek için kullanın; kaynağın araştırma sorusuna uygunluğunu insan incelemesiyle doğrulayın.

Kaynak veri kümesi `CC-BY-NC-2.0` lisanslıdır (atıf gerekir, ticari kullanım yasaktır). Revizyon sabitlenmiştir. Kaynak JSONL ve üretilen çalışma verileri özel tez deposunda `data/` altında tutulur. Kişisel veya lisans koşulları belirsiz metinleri herkese açık servislere göndermeyin.

## 1. Ortamı hazırlama ve anotasyon şablonu üretme

Depo kökünden:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 prepare_startup_interviews.py
```

Komut sabitlenmiş kaynak JSONL'yi `data/startup_interviews/raw/train.jsonl` konumuna indirir ve `data/startup_interviews/annotation_template.csv` oluşturur. Var olan bir anotasyon CSV'si asla üzerine yazılmaz. Farklı bir çıktı yolu kullanmak için `--output başka_yol.csv` verin.

`label_ip`, `label_go`, `label_ceo` alanlarını her biri için `1` (var) veya `0` (yok) olarak doldurun. Karar verilemiyorsa hücreyi boş bırakın; boş hedef içeren satırlar model eğitiminden çıkarılır. `annotator` ve `review_notes` alanlarını da doldurun. Anotasyon yönergesi, örnekler ve kodlayıcılar arası uyum değerlendirmesi ayrıca hazırlanmalıdır; model bu etiketleri kendiliğinden üretmez.

## 2. SVM temel modelini çalıştırma

```bash
python3 -m pip install -r requirements.txt
python3 train_baseline.py --output-dir outputs/startup_interviews_run
```

Eğitim, üç etiketi de tamamlanmış satırları kullanır; TF-IDF (tekli/ikili sözcük dizileri) özellikleriyle doğrusal SVM eğitir. Aynı `title` altındaki metinleri aynı tarafta tutarak kaynak başlığına göre %80/%20 grup ayrımı yapar. Sonuçlar `outputs/startup_interviews_run/metrics.json`, model ise `outputs/startup_interviews_run/startup_interviews_svm.joblib` dosyasına yazılır. Model, etiketi tümüyle doldurulmuş her sınıf için eğitim kümesinde hem `0` hem `1` bulunmasını gerektirir.

Rapor, her hedef için precision/recall/F1/accuracy, çoklu-etiket subset accuracy ve yorumlama için en ayırt edici sözcükleri içerir. Tekrarlanabilirlik için `--seed` ve farklı test oranı için `--test-size` kullanılabilir. Küçük ve seçilmiş veri üzerindeki bu metrikler genellenebilir performans kanıtı değildir; makale/tez sonuçları için örnekleme, anotasyon yönergesi, kodlayıcı uyumu ve sızıntısız dış doğrulama tasarımı gerekir.

## 3. CE_O modellerini karşılaştırma

SVM, Random Forest ve BERT karşılaştırması için BERT bağımlılıklarını da kurun:

```bash
python3 -m pip install -r requirements_bert.txt
python3 compare_ceo.py
```

Karşılaştırma önceki eğitim ve test ayrımını kullanır. Varsayılan olarak `outputs/startup_interviews_svm_v4/` altındaki temel model ve ayrım dosyasını, `data/startup_interviews/` altındaki etiketli veri ile CE_O eğitim ve test CSV’lerini okur. Temel model farklı bir klasördeyse `--baseline-dir` verin. Yeni sonuçlar `outputs/ce_o_model_comparison/` altında oluşur. Bu klasör zaten varsa yeni bir `--output-dir` seçin.

SVM ve Random Forest ayarlarını grup bazlı çapraz doğrulamayla denemek için:

```bash
python3 compare_ceo.py --tune --output-dir outputs/ce_o_tuned
```

SVM için sözcük ve karakter özellikleri ile `C` değerleri, Random Forest için ağaç derinliği ve SVD denenir. TF-IDF ve SVD her katın eğitim bölümünde öğrenilir. Model ayarları ve karar eşiği, eğitim satırlarının kendi katı dışında üretilen tahminlerindeki CE_O F1 skoruna göre seçilir. Bu F1 skoru ayar seçimi için kullanılır. Daha önce incelenen test bölümü geliştirme amaçlıdır.

`metrics.json` tüm adayları, seçilen ayarları ve BERT çalıştırıldığında token uzunluklarını gösterir. `error_analysis.csv` yanlış pozitif ve yanlış negatif metinlerini içerir. Ayarlanmış model dosyalarında tahmin için ilgili puanı (`score_method`) `decision_threshold` ile karşılaştırın. Puan eşiğe eşit veya yüksekse tahmin pozitiftir. BERT bağımlılıkları yoksa komuta `--skip-bert` ekleyin.

Aynı CE_O verisinde BERT'in ilk 256 tokenı, ilk 512 tokenı ve metnin tamamını kullanan üç sürümünü karşılaştırmak için:

```bash
python3 compare_ceo.py --bert-length-study
```

Üç sürüm de aynı dondurulmuş BERT kodlayıcısını kullanır. Parçalı sürüm, her cevabı 256 tokenlık pencerelerle okur. Ardışık pencereler 64 içerik tokenı boyunca örtüşür. Pencere vektörlerinin ortalaması alınır ve her cevap için tek bir tahmin üretilir. Her sürümün lojistik regresyonu aynı eğitim örnekleri üzerinde eğitilir.

`outputs/ce_o_bert_lengths/metrics.json` gerçek ve yapay test sonuçlarını ve 256 tokenı aşan gerçek test alt kümesini gösterir. `test_predictions.csv` her cevabın uzunluğunu, tahminleri ve model puanlarını içerir. Model dosyaları lojistik regresyon başlığını ve girdi işleme ayarlarını içerir. Tahmin için aynı BERT kodlayıcısı gerekir. Farklı bir sonuç klasörü için `--output-dir` verin.

CE_O için soru bağlamı ve uçtan uca BERT eğitimi ayrı ayrı çalıştırılabilir:

```bash
python3 bert_ceo_experiments.py context
python3 bert_ceo_experiments.py finetune --save-model
```

Bağlam deneyinde dondurulmuş BERT ve lojistik regresyon kullanılır. `instruction` sorusu olan örneklerde soru ve cevap birer BERT segmenti olarak işlenir. Soru en fazla 48 içerik tokenı alır ve toplam bütçe 256 tokendır. Soru bulunmayan satırlarda cevap tek başına kullanılır. Rapor, soru bulunan test satırlarında kaç CE_O pozitif örnek olduğunu da gösterir.

Fine-tuning deneyinde sınıf ağırlıklı kayıp ve `2e-5` öğrenme oranı ile 1–3 epoch denenir. Epoch sayısı eğitimden ayrılan, kaynak grupları çakışmayan bir doğrulama bölümünde CE_O F1 ile seçilir. Ardından tüm eğitim verisiyle iki farklı rastgele başlangıçtan model eğitilir. İki koşunun da test sonuçları raporlanır. `--save-model` ilk koşunun BERT modelini ve tokenizer dosyalarını kaydeder.

Sonuçlar `outputs/ce_o_bert_context/` ve `outputs/ce_o_bert_finetune/` klasörlerindeki `metrics.json` ve `test_predictions.csv` dosyalarına yazılır. Farklı koşular için `--output-dir` kullanın.

Eğitilmiş BERT ağırlıkları Git LFS ile saklanır. Yeni bir klonda ağırlıkları indirmek için [Git LFS](https://git-lfs.com/) kurup `git lfs install` ve `git lfs pull` komutlarını çalıştırın.

## 4. Fuzzy kurallar ve fuzzy özelliklerle yeniden eğitim

```bash
python3 compare_fuzzy.py
```

`fuzzy_rules.py` her etiket için sıfırıncı derece Sugeno kuralları içerir. İpuçları 0-1 arası üyelik alır, VE çarpımla hesaplanır ve metnin derecesi en güçlü cümlesinden gelir. Dereceler pilotun 0 / 0,33 / 0,67 / 1 ölçeğini, karar eşiği ise 0,5'i kullanır.

- **IP:** olumlu duygu veya mucit kimliği VE icat ifadesi yüksekse yüksek. Yalnızca icat ifadesi en fazla 0,33.
- **GO:** büyüme ifadesi VE gelecek niyeti yüksekse yüksek. Yalnızca gerçekleşmiş büyüme 0.
- **CEO:** somut döngüsel uygulama yüksekse yüksek. "Araştırıyoruz" gibi belirsiz planlar ve genel sürdürülebilirlik sözleri 0,33.

Kelime listeleri kodlama ölçütlerinden yazıldı, v9 eğitim satırlarındaki hatalara bakılarak bir kez düzeltildi ve test puanlanmadan önce ayrı bir commit ile donduruldu. Kurallar tek başına ve SVM, Random Forest, BERT + LR modellerine ek özellik olarak denenir. Ayarlar ve model eşikleri v9'daki eğitim katlarında seçilir. Fuzzy'siz modellerin kayıtlı v9 tahminlerini aynen ürettiği her koşuda denetlenir.

`outputs/fuzzy_v9/model_comparison.csv` v9 testi (168 satır) ve iki harici setin birleşimi (54 satır) için sonuçları, `fuzzy_evidence.csv` her karar için seçilen cümleyi ve üyelikleri verir. `fuzzy_models.joblib` yaklaşık 70 MB olduğu için depoya eklenmez, komut onu yeniden üretir.

**Sınırlar:** Pozitif örnek azdır ve F1 farklarının çoğunun %95 aralığı sıfırı içerir. Harici etiketleri ve eğitim etiketlerinin bir bölümünü yapay zekâ verdi, kuralları da yapay zekâ desteğiyle yazdık. Bu nedenle uyumun bir kısmı ortak yorumdan kaynaklanabilir. Kurallar eğitim satırlarında düzeltildiği için fuzzy modellerin kat dışı skorları iyimserdir. Test hatalarına bakılarak kural değiştirilirse yeni, insan etiketli bir test seti gerekir.

**Etiket kontrolü:** Yapay zekânın (ChatGPT) verdiği etiketleri Nazlı Demir ve Eylül Önsal gözden geçirdi. Bu kontrol v9 tablosunda 173 satırı ve harici setteki 54 pasajı kapsar. Veri dosyalarındaki `ai_labeled` ve `single_ai_review` değerleri etiketin ilk kaynağını gösterir. İki bağımsız kodlayıcı arasındaki uyum ölçülmedi. İlk 114 metni 29 Kasım 2026’da Nazlı Demir, kalan 113 metni 30 Kasım 2026’da Eylül Önsal kontrol etti ve değiştirilmesi gereken etiket bulunmadı. Kayıt `data/startup_interviews/label_review_v1.csv` dosyasındadır ve 30 Aralık 2026’da yazarların beyanına göre oluşturuldu. v9 etiketleri, 28 Kasım 2026’da depoya eklenen v8 tablosunun etiketleriyle aynıdır.

## 5. Kısa kodlama hatırlatması

Etiketler metinde açıkça kanıtlanan iletişim davranışına dayanmalıdır; yalnızca şirketin veya sektörün niteliğinden çıkarım yapmayın. Örneğin bir geri dönüşüm şirketinden söz edilmesi tek başına `label_ceo=1` için yeterli değildir. Sınırda örnekleri not edin ve nihai yönergeyi literatür ile danışman değerlendirmesine göre netleştirin. Bu dosya operasyonel bir başlangıçtır; doğrulanmış psikometrik ölçek veya teorik kod kitabı değildir.
