# FruitPOS — Kamera ile Ürün Tanıyan Kasa Sistemi

C# / WinForms ile geliştirilmiş, laptop kamerasından ürünleri tanıyıp otomatik olarak kasa listesine ekleyen bir POS eklentisi denemesi.

## Özellikler
- Kamera görüntüsünden canlı önizleme (OpenCvSharp)
- Kullanıcı tarafından örnek fotoğraf toplayarak model eğitimi (ML.NET, transfer learning – ResNetV2-101)
- "Tanımla" butonuna basıldığında tek kare üzerinden tahmin — sürekli tarama yapmaz
- %90 güven eşiğinin altındaki tahminler otomatik sepete eklenmez
- Tanınan ürünler `ListBox` tabanlı kasa listesine eklenir, aynı ürün tekrar tanınırsa adedi artar

## Teknolojiler
- .NET 8 (Windows), WinForms
- OpenCvSharp4 — kamera erişimi
- Microsoft.ML / Microsoft.ML.Vision — görüntü sınıflandırma
- SciSharp.TensorFlow.Redist — transfer learning altyapısı

## Kurulum
```bash
dotnet restore
dotnet run
```

## Kullanım
1. Meyve adını yaz → **Örnek Ekle** ile 25-30 fotoğraf topla (farklı açı/ışık)
2. **Modeli Eğit** ile eğitimi başlat (`model.zip` oluşturulur)
3. **Tanımla** ile kameradan tek kare alıp tahmin yap

## Notlar
- Yeni ürün eklemek mevcut mimaride yeniden eğitim gerektirir (embedding tabanlı few-shot yaklaşımına geçiş değerlendiriliyor).
- Dağıtımda `model.zip` yeterli değildir; TensorFlow/OpenCV native bağımlılıkları için `dotnet publish` çıktısının tamamı taşınmalıdır.

## Durum
Prototip / geliştirme aşamasında.
