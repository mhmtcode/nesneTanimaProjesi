using Microsoft.ML;

namespace nesneTanimaProjesi;

public static class Trainer
{
    /// <summary>
    /// dataFolder altındaki her alt klasör bir sınıf (meyve) kabul edilir.
    /// Örn: Data/Elma/*.jpg, Data/Muz/*.jpg, Data/Portakal/*.jpg
    /// </summary>
    public static void TrainAndSaveModel(string dataFolder, string modelOutputPath, Action<string>? progress = null)
    {
        if (!Directory.Exists(dataFolder))
            throw new DirectoryNotFoundException($"Veri klasörü bulunamadı: {dataFolder}");

        var classFolders = Directory.GetDirectories(dataFolder);
        if (classFolders.Length < 2)
            throw new InvalidOperationException("Eğitim için en az 2 farklı meyve klasörü (en az birkaç fotoğrafla) gerekli.");

        var mlContext = new MLContext(seed: 1);

        // Data/<Etiket>/<foto>.jpg yapısından ImageData listesi oluştur
        var images = new List<ImageData>();
        foreach (var folder in classFolders)
        {
            var label = Path.GetFileName(folder);
            var files = Directory.GetFiles(folder)
                .Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase)
                         || f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)
                         || f.EndsWith(".png", StringComparison.OrdinalIgnoreCase));

            foreach (var file in files)
                images.Add(new ImageData { ImagePath = file, Label = label });
        }

        if (images.Count < 10)
            progress?.Invoke("Uyarı: çok az fotoğraf var. %90 doğruluk için sınıf başına en az 25-30 fotoğraf öneriyorum.");

        progress?.Invoke($"Toplam {images.Count} fotoğraf, {classFolders.Length} sınıf ile eğitim başlıyor...");

        var fullData = mlContext.Data.LoadFromEnumerable(images);
        var shuffled = mlContext.Data.ShuffleRows(fullData);

        // Etiketi sayısal anahtara çevir
        var preprocessPipeline = mlContext.Transforms.Conversion
            .MapValueToKey("LabelKey", "Label")
            .Append(mlContext.Transforms.LoadRawImageBytes("Image", null, "ImagePath"));

        var preprocessedData = preprocessPipeline.Fit(shuffled).Transform(shuffled);

        var split = mlContext.Data.TrainTestSplit(preprocessedData, testFraction: 0.2);

        //var options = new ImageClassificationTrainer.Options
        //{
        //    FeatureColumnName = "Image",
        //    LabelColumnName = "LabelKey",
        //    Arch = ImageClassificationTrainer.Architecture.ResnetV2101,
        //    Epoch = 50,
        //    BatchSize = 10,
        //    LearningRate = 0.01f,
        //    MetricsCallback = m => progress?.Invoke(m.ToString() ?? ""),
        //    ValidationSet = split.TestSet
        //};

        //var trainingPipeline = mlContext.MulticlassClassification.Trainers
        //    .ImageClassification(options)
        //    .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel", "PredictedLabel"));


        var trainingPipeline = mlContext.MulticlassClassification.Trainers
            .ImageClassification(
                labelColumnName: "LabelKey",
                featureColumnName: "Image",      // LoadRawImageBytes'ta verdiğin isimle birebir aynı olmalı
                validationSet: split.TestSet)
            .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel", "PredictedLabel"));

        progress?.Invoke("Model eğitiliyor, bu birkaç dakika sürebilir...");
        var trainedModel = trainingPipeline.Fit(split.TrainSet);

        // Test seti üzerinde doğruluğu ölç
        var testMetrics = mlContext.MulticlassClassification.Evaluate(trainedModel.Transform(split.TestSet), labelColumnName: "LabelKey");
        progress?.Invoke($"Test doğruluğu (MicroAccuracy): %{testMetrics.MicroAccuracy * 100:F1}");

        mlContext.Model.Save(trainedModel, preprocessedData.Schema, modelOutputPath);
        progress?.Invoke($"Model kaydedildi: {modelOutputPath}");
    }
}