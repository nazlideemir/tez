# Startup Interviews veri kümesi: anotasyon ve ilk model

Bu temel, [Glavin001/startup-interviews](https://huggingface.co/datasets/Glavin001/startup-interviews) veri kümesini yerel olarak indirir ve insan anotasyonu için CSV hazırlar. Tezin üç hedefi:

- `label_ip`: Erfindungsleidenschaft / Invention Passion
- `label_go`: Wachstumsorientierung / Growth Orientation
- `label_ceo`: Kreislaufwirtschaftsorientierung / Circular Economy Orientation

## Önemli veri sınırı

Veri kümesi İngilizcedir, 554 satırlık bir podcast/girişimcilik görüşmesi derlemesidir ve `instruction`, `input`, `output`, `title`, `start` alanlarını içerir. Konuşmacıların tamamı doğrulanmış kurucular değildir; dolayısıyla bu veri, kurucu iletişimini temsil ettiği varsayılarak nihai tez korpusu veya geçerleme verisi olarak kullanılmamalıdır. Öncelikle kodlama şemasını pilotlamak ve araç zincirini denemek için kullanın; kaynağın araştırma sorusuna uygunluğunu insan incelemesiyle doğrulayın.

Kaynak veri kümesi `CC-BY-NC-2.0` lisanslıdır (atıf gerekir, ticari kullanım yasaktır). Revizyon sabitlenmiştir. Kaynak JSONL ve üretilen çalışma verileri `data/` altında tutulur; bu klasör Git'e eklenmemelidir. Kişisel veya lisans koşulları belirsiz metinleri herkese açık servislere göndermeyin.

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

## 4. Kısa kodlama hatırlatması

Etiketler metinde açıkça kanıtlanan iletişim davranışına dayanmalıdır; yalnızca şirketin veya sektörün niteliğinden çıkarım yapmayın. Örneğin bir geri dönüşüm şirketinden söz edilmesi tek başına `label_ceo=1` için yeterli değildir. Sınırda örnekleri not edin ve nihai yönergeyi literatür ile danışman değerlendirmesine göre netleştirin. Bu dosya operasyonel bir başlangıçtır; doğrulanmış psikometrik ölçek veya teorik kod kitabı değildir.
