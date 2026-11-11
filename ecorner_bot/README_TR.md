# Stanford eCorner veri toplama botu

Bu araç Stanford eCorner bölüm sayfalarındaki **başlık, tarih, konuşmacı, rol,
şirket, özet, seri ve transkript bağlantısını** toplar. Çıktıyı tezdeki
`source_registry.csv` şemasına uygun ikinci bir CSV olarak da üretir.

Bot Stanford'un güncel kurallarını zorlamaz:

- `robots.txt` dosyasını her çalışmada kontrol eder.
- Stanford'un yayımladığı `Crawl-delay: 30` değerine uyar.
- `*/printable/print` transkript yolları otomatik erişime kapalıysa onları
  **atlayıp sebebini CSV'ye yazar**.
- robots.txt'yi yok sayan bir seçenek içermez.
- İzin verilen bir PDF/HTML transkript bulunursa onu yalnızca
  `private_raw_transcripts/` klasörüne kaydeder.
- Lisans ayrıca doğrulanmadıkça `redistribution_allowed=No` yazar.

## En kolay kullanım: yeşil oynat düğmesi

PyCharm'da `ecorner_bot/calistir.py` dosyasını açın ve sağ üstteki yeşil
oynat düğmesine basın. Alttaki çalışma penceresinde sizden yalnızca şunlar
istenecektir:

1. `https://stvp.stanford.edu/av/...` biçimindeki bölüm bağlantısı,
2. İsterseniz üniversite e-posta adresiniz.

Program çıktılarını otomatik olarak `outputs/ecorner_TARIH_SAAT/` klasörüne
kaydeder. Stanford'un 30 saniyelik bekleme kuralı nedeniyle hemen sonuç
göstermemesi normaldir.

Stanford'un genel kullanım koşulları materyalin kişisel ve ticari olmayan
kullanım için indirilebileceğini; yeniden yayımlamanın ise genel olarak izin
gerektirdiğini söylüyor: <https://www.stanford.edu/terms>

## 1. İlk çalıştırmadan önce kurulum

Terminalde tez klasörüne girin:

```bash
cd "/Users/nazlidemir/Documents/ChatGPT/tez"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ecorner_bot/requirements.txt
```

## 2. Tek bir sayfayı toplama

Bu komut bir eCorner bölümünün metadata bilgisini toplar. `--contact`
alanına üniversite e-postanızı yazmanız önerilir.

```bash
python3 ecorner_bot/collect_ecorner.py \
  --url "https://stvp.stanford.edu/av/carina-hong-axiom-frontier-ai-math" \
  --download-allowed-transcripts \
  --contact "Ad Soyad - universite@ornek.edu" \
  --output-dir "outputs/ecorner_run"
```

Güncel Stanford sitesinde bölüm sayfası alınır; fakat transkript bağlantısı
robots.txt tarafından kapatılmışsa metin indirilmez. CSV'de
`transcript_fetch_status=blocked_by_robots` görülür.

## 3. Sitemap üzerinden birkaç kayıt keşfetme

```bash
python3 ecorner_bot/collect_ecorner.py \
  --discover \
  --contains "innovation" \
  --max-items 5 \
  --founders-only \
  --contact "Ad Soyad - universite@ornek.edu" \
  --output-dir "outputs/ecorner_innovation"
```

`--contains` URL üzerinde arama yapar ve birden fazla kez kullanılabilir:

```bash
--contains "founder" --contains "growth" --contains "circular"
```

Stanford istekler arasında en az 30 saniye beklenmesini istediği için beş
sayfa birkaç dakika sürebilir. Bu bir hata değildir.

## 4. Üretilen dosyalar

- `ecorner_catalog.csv`: Ayrıntılı katalog ve transkript indirme durumu.
- `source_registry_append.csv`: Mevcut `source_registry.csv` ile aynı kolonlar.
- `run_report.json`: robots.txt özeti, ayarlar ve hatalar.
- `private_raw_transcripts/`: Yalnızca otomatik erişimine izin verilen ham
  transkriptler. Bu klasörü GitHub/Hugging Face'e yüklemeyin.

`source_registry_append.csv` satırlarını ana tabloya eklemeden önce insan
kontrolü yapılmalıdır. Özellikle şunlara bakın:

1. Konuşmacı gerçekten kurucu/co-founder mı?
2. Konuşma kurucuya mı, moderatöre mi ait?
3. İçerik için açık lisans veya yazılı izin var mı?
4. Tam metni paylaşmak yerine URL, zaman damgası ve etiket paylaşmak yeterli mi?

## 5. Transkript otomatik alınamadığında

Bot bunu aşmaya çalışmaz. İki güvenli seçenek vardır:

1. Transkripti tarayıcıda manuel açıp tez ekibinin özel klasörüne kaydetmek.
2. STVP'ye araştırma amacıyla toplu erişim/yeniden kullanım izni sormak:
   `stvp@stanford.edu`.

Kamuya açılacak veri setinde en güvenli yapı: `source_id`, kaynak URL'si,
konuşmacı rolü, zaman damgası, IP/GO/CE_O etiketi ve gerekli olduğu ölçüde kısa
kanıt parçasıdır. Tam transkriptleri yayımlamayın.
