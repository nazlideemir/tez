# Test hatalarının nitel incelemesi

Aşağıdaki örnekler v8 model karşılaştırmasındaki hatalardan seçildi. Üç etiket de pasaj düzeyinde değerlendirilir. Kayıt kimlikleri ana veri tablosuna bağlanır. Mevcut etiketler deney boyunca sabit tutuldu.

| Etiket | Kayıt | Gözlem |
|---|---|---|
| IP | external_mid_ip_005 | Üç ilk model de pasajı pozitif saydı. Konuşmacı yaptığı işi icat olarak tanımlıyor. Kodlama notu, icat faaliyetine yönelik güçlü duygunun veya süregelen bağlılığın bu kısa kesitte açık olmadığını belirtiyor. Bu örnek kimlik ve duygu ölçütlerinin sınırında. |
| IP | external_mid_ip_009 | Taslak oluşturma faaliyetini sevdiğini söyleyen pasajı dondurulmuş BERT yakaladı. SVM ve Random Forest kaçırdı. İcat veya prototip sözcüğünün yokluğunda faaliyet ile duygu arasındaki bağın nasıl ifade edildiğine bakılması gerekiyor. |
| GO | external_go_007 | Üç ilk model de dağıtım ağını genişletme ve satış noktası açma hedefini kaçırdı. İşletmeye atfedilen açık büyüme planı, sözcük dağarcığı açısından genel girişimcilik söyleminden farklı. |
| GO | startup_interviews_000430 | Üç ilk model de girişim finansmanı hakkındaki genel tavsiyeyi pozitif saydı. Gelir, müşteri edinimi ve nakit süresinden söz edilmesi, belirli bir girişimin büyüme niyetini tek başına ortaya koymuyor. |
| GO | startup_interviews_000133 | Üç ilk modelin de kaçırdığı bu pozitif etiket iddialı girişim vizyonuna dair genel tavsiyeyi içeriyor. Belirli bir işletmenin hedefi koşulu açısından yeniden insan incelemesine uygun. |
| CE_O | external_ceo_017 | SVM ve Random Forest, AB düzeyinde açıklanan malzeme döngüselliği oranını pozitif saydı. Etiketleme ölçütü işletmeye atfedilen somut bir uygulama veya taahhüt arıyor. |
| CE_O | pilot_interviews_000023 | SVM ve dondurulmuş BERT, ürün ömrünü gözeterek koleksiyon hazırlama ifadesini kaçırdı. Kısa pasajda somut tasarım kararının ne olduğu açıkça belirtilmediğinden bu örnek taahhüt eşiğini tartışmak için de uygun. |

`error_analysis.csv` bütün yanlış pozitif ve yanlış negatifleri içerir. BERT için 256 token sınırını aşma bilgisi tanı amaçlıdır. Bir metnin kesilmesi, hatanın nedenini tek başına göstermez. `explanations.json` altı seçilmiş örnek için SVM'in karar skoruna katkıda bulunan öznitelikleri ve fine-tuned BERT'in tek kelime maskelendiğinde skor değişimini gösterir. Bunlar yerel model davranışı göstergeleridir.

## Kodlayıcı uyumu

Mevcut iki bağımsız insan kodlayıcı formunda aynı 56 IP ve CE_O pasajı var (etiket başına 28). Her iki formdaki ikili ve dereceli puan hücrelerinin tamamı boş. AI derecelendirme dosyası tek kaynaktan üretildiği için iki bağımsız insan kodu gerektiren Kappa hesabında kullanılmadı. Bu pilotun formunda GO değerlendirmesi bulunmuyor.

## Metin uzunluğu kontrolü

127 test pasajının 62'si BERT'in 256 token sınırını aşıyor. 16 pozitif GO pasajının 13'ü bu grupta. Dokuz pozitif CE_O pasajının tamamı sınırın altında. Yalnızca token sayısını kullanan ve eşiği eğitim katlarında seçilen bir lojistik regresyon, CE_O'da F1 = 0,621 ve 9/9 recall elde etti, 11 yanlış pozitif üretti. Bu kontrol, uzunluğun bu veri ayrımında etiketi tahmin etmeye yardımcı olduğunu gösteriyor. Tek başına SVM veya BERT'in hangi örneklerde bu ipucunu kullandığını ortaya koymaz. Ayrıntılar `token_length_diagnostic.json` dosyasında.

## Eğitim ve testte kaynak yakınlığı

Ayrım, veri setindeki tam `title` değerine dayanıyor. Orijinal satırlarda video kimliği yok. Başlıklardaki ilk ayırıcıdan önce gelen bölüm karşılaştırıldığında 44 başlık kökü iki tarafta da görünüyor ve bunlara 105 test satırı bağlı. Örneğin, *How to Set KPIs and Goals* başlığı altında eğitimde birincil metrik seçimi, testte ise KPI'ların önemi ve metrik hedefleri yer alıyor. Bu tarama aynı kaynağa ait olabilecek bölümleri işaretler. Liste video kimliği veya kurucu kimliği doğrulaması yerine geçmez. Bu deneyde eski modellerle birebir karşılaştırma için aynı ayrım kullanıldı. Tezin nihai değerlendirmesi için bölümler özgün kaynağa göre doğrulanıp bütün olarak ayrılmalı.

## Fine-tuned BERT'te görülen değişiklikler

- IP'de ince ayarlı BERT dondurulmuş BERT gibi 6 pozitifin 3'ünü yakaladı. Yanlış pozitif sayısı ikiden üçe çıktı. İcat faaliyetine ilişkin öz tanıma örneği `external_mid_ip_005` iki model için de yanlış pozitifti.
- GO'da ince ayar, dondurulmuş BERT'e göre yakalanan pozitif sayısını 6'dan 9'a çıkardı. Yanlış pozitif sayısı 6'dan 20'ye yükseldi. Dağıtım ağı genişletme ifadesi `external_go_007` ince ayarlı modelde doğru yakalandı. Genel finans tavsiyesi `startup_interviews_000430` yine pozitif tahmin edildi.
- CE_O'da ince ayarlı model, dondurulmuş BERT'in kaçırdığı ürün ömrü örneğini de yakaladı (9/9). Yedi yanlış pozitifin üçü IP pozitif, ikisi GO pozitif pasajlardı. Kalan iki örnek, AB düzeyindeki döngüsellik oranı ve henüz araştırma aşamasındaki bir geri dönüşüm önerisiydi.
