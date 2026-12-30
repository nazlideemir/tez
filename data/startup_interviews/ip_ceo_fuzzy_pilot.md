# IP ve CE_O için dereceli anotasyon pilotu

Amaç, mevcut 0/1 kodlaması ile dereceli kanıt kodlamasının aynı metinlerde ne fark yarattığını görmek. İnceleme birimi mevcut satırdaki İngilizce metindir. Kaynak başlığı veya kayıtlı bağlam, zamirle belirtilen aktörü tanımak için kullanılabilir. Bir işletmenin tüm faaliyetleri veya bir kişinin genel yönelimi hakkında puan verilmez.

| Derece | IP — İcat etme tutkusu | CE_O — Döngüsel ekonomi yönelimi |
|---|---|---|
| 0 | İcat etme faaliyetine bağlı kişisel duygu ya da kimlik kanıtı yok. | İşletmeye bağlı somut bir döngüsel uygulama veya taahhüt yok. |
| 0,33 | İcat etme ile bağlantı dolaylı. Yakın bir faaliyete ilgi var, fakat tutkunun nesnesi veya kimlik bağı açık değil. | İşletmeye bağlı bir döngüsellik işareti var, fakat yöntem veya taahhüt somutlaşmıyor. |
| 0,67 | Prototip veya yaratımın belirli bir aşamasına yönelik açık ama daha sınırlı olumlu tutum. | Somut bir uygulama ya da plan var. Kapsam, süreklilik veya işletmedeki merkezi rolü gösterilmiyor. |
| 1 | İcat etmeye ya da prototip geliştirmeye yönelik doğrudan, güçlü tutku veya icat faaliyetiyle açık biçimde özdeşleşme. | İş modelinin parçası olarak yürütülen veya yerleşik, somut bir döngüsel sistem. |
| U | Metin veya referans, karar için yetersiz. | Metin veya referans, karar için yetersiz. |

Puanlar bu pilot için seçilen sıralı derecelerdir. Güven yüzdesi, otomatik model skoru veya kalibre edilmiş şirket düzeyi üyelik değildir. 0/1 sütununda açık ve somut kanıt eşiğini karşılayan satırlar 1, yeterli kanıt sunmayan satırlar 0, cümle kendi başına yorumlanamadığında U alır. Her iki sütunda gerekçe metne dayanır. Puanlar tek incelemenin sonucudur.

[CSV](ip_ceo_fuzzy_pilot.csv), önceki öneriyi veya etiketi (`previous_label`), bu incelemenin ikili kararını (`reviewed_binary`), derecesini (`fuzzy_score`) ve gerekçesini (`evidence_note`) gösterir. Pilot 56 satır içerir. Bunlar 23 ilk taslak pozitif aday, 14 karşılaştırma satırı ve 19 yeni ara düzey adayıdır. IP ve CE_O için 0,33 ve 0,67 düzeylerinin her birinde sekiz örnek bulunur. Yeni ara örneklerdeki puanlar ilk incelemenin önerileridir. Aquestia karşılaştırmasında plastik ürün ifadesi 0,33, metal ürün ifadesi 0,67 olarak kodlandı. Aquestia’nın iki ifadesi aynı kaynak grubuna aittir ve ileride bir veri ayrımı yapılırken birlikte tutulmalıdır. Daha önce ayrılmış örneklerin bilinen eğitim veya test rolleri `prior_split` alanında belirtilir. Pilot, bağımsız test veya model performans karşılaştırması değildir.
