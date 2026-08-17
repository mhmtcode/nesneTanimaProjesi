using Microsoft.ML.Data;

namespace nesneTanimaProjesi;

// Eğitim ve tahmin sırasında bir görüntüyü temsil eder
public class ImageData
{
    public string ImagePath { get; set; } = string.Empty;
    public string Label { get; set; } = string.Empty;
}

// Model çıktısı: tahmin edilen etiket ve olasılık skorları
public class ImagePrediction
{
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = string.Empty;

    public float[] Score { get; set; } = Array.Empty<float>();
}

// Tahmin sırasında kullanılacak - dosya yolu değil, doğrudan görüntü byte'ları
public class InMemoryImageData
{
    public byte[] Image { get; set; } = Array.Empty<byte>();
    public string Label { get; set; } = string.Empty; // tahmin sırasında kullanılmıyor ama şema gereği lazım
}