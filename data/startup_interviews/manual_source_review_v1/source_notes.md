# Elle kaynak taraması

Pasajlarda IP, GO ve CE_O etiketleri tek yapay zekâ incelemesini gösterir. Pasajlar aday havuzuna ayrıldı. Kaynak türü, pasajın konumu ve her kararın gerekçesi satır düzeyinde kayıtlı.

| Kaynak | Doğrulama ve kullanım |
|---|---|
| Public Attention Text Dataset on Circular Economy | Heriot-Watt arşivi CC BY-NC kaydı ve ZIP bağlantısı sunuyor. Doğrudan ZIP isteği 403 döndü. Hugging Face deposunda README ve Git yapılandırması var. Bu nedenle çalışma makalesinin Reddit konu sonuçlarından üç terim sözlüğe alındı. Bunlar ham Reddit gönderileri değildir. |
| Women Entrepreneurs’ Blog Corpus | Makale, 2019–2023 döneminden 318 yazıyı Leaders in Heels, Women on Business ve Women Entrepreneurs sitelerine bağlıyor. Yazıların tamamını ve makaledeki üyelik listesini içeren bir açık paket doğrulanamadı. İki kısa pasaj özgün Women on Business yazılarından elle seçildi. 2024 tarihli yazı, makalenin örneklem döneminin dışındadır. |
| All Shark Tank (US) pitches & deals | Kaggle arşivindeki tek CSV’de 706 satır, 1–8. sezonlar, kısa işletme açıklaması ve anlaşma bilgileri var. Dosyadan üç CE_O pasajı, bölüm kodlarıyla alındı. Pasajlar editoryal derlemedir. Kaggle kaydı CC0 belirtir. |
| TED Talks Transcripts for NLP | Kaggle kaydı 4.000’den fazla konuşma ve transkript sütunu bildiriyor. TED’in kendi kullanım koşulları, ML ve araştırma veri seti kullanımı için ayrı yazılı izin öngörüyor. Joon Silverstein’ın anlatısındaki Coachtopia örneği yaklaşık 09:26’da bulunuyor. Veri tablosundaki pasaj ise Coach’un kendi malzeme açıklamasından seçildi. |
| 500 circular economy definitions | DataverseNO dosyasında 500 dolu ve benzersiz tanım kimliği doğrulandı. CC BY 4.0 kaydındaki R3–R8 kodlarından altı anahtar ifade, orijinal tanım kimliğiyle sözlüğe alındı. Bunlar kurucu pasajı etiketleri değildir. |

- [Heriot-Watt veri kaydı](https://doi.org/10.17861/85bf3f9d-dc42-4b5c-8e29-47ddd0f0f687) ve [konu modelleme makalesi](https://arxiv.org/html/2405.10452v1)
- [Women Entrepreneurs’ Blog Corpus makalesi](https://tidsskrift.dk/her/article/view/146624)
- [Shark Tank Kaggle arşivi](https://www.kaggle.com/datasets/neiljs/all-shark-tank-us-pitches-deals)
- [TED Kaggle kaydı](https://www.kaggle.com/datasets/miguelcorraljr/ted-ultimate-dataset), [TED kullanım koşulları](https://www.ted.com/about/our-organization/our-policies-terms/ted-com-terms-of-use) ve [Coachtopia malzeme açıklaması](https://singapore.coach.com/coachtopia/circular-craft/materials)
- [DataverseNO tanım veri seti](https://doi.org/10.23642/USN.28615868)
