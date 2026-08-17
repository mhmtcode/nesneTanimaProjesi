using Microsoft.ML;
using OpenCvSharp;
using OpenCvSharp.Extensions;
using Point = System.Drawing.Point;   // <-- bunu ekle

namespace nesneTanimaProjesi
{
    public partial class Form1 : Form
    {
        private VideoCapture? _camera;
        private System.Windows.Forms.Timer? _previewTimer;
        private Mat _currentFrame = new();

        private readonly string _dataFolder = Path.Combine(AppContext.BaseDirectory, "Data");
        private readonly string _modelPath = Path.Combine(AppContext.BaseDirectory, "model.zip");

        private MLContext? _mlContext;
        //private PredictionEngine<ImageData, ImagePrediction>? _predictionEngine;
        private PredictionEngine<InMemoryImageData, ImagePrediction>? _predictionEngine;
        private const float CONFIDENCE_THRESHOLD = 0.90f; // istenen %90 eşiği

        // --- UI kontrolleri ---
        private PictureBox pictureBoxCamera = new();
        private ListBox listBoxCart = new();
        private TextBox textBoxFruitName = new();
        private Button buttonEnroll = new();
        private Button buttonTrain = new();
        private Button buttonRecognize = new();
        private Label labelStatus = new();


        public Form1()
        {
            InitializeComponent();
            InitializeUi();
            StartCamera();

        }

        private void Form1_Load(object sender, EventArgs e)
        {

        }

        private void InitializeUi()
        {
            Text = "Meyve Tanıma POS Demo";
            Width = 900;
            Height = 600;

            pictureBoxCamera.SetBounds(20, 20, 480, 360);
            pictureBoxCamera.BorderStyle = BorderStyle.FixedSingle;
            pictureBoxCamera.SizeMode = PictureBoxSizeMode.Zoom;

            textBoxFruitName.SetBounds(20, 400, 200, 25);
            textBoxFruitName.PlaceholderText = "Meyve adı (ör: Elma)";

            buttonEnroll.SetBounds(230, 400, 120, 25);
            buttonEnroll.Text = "Örnek Ekle";
            buttonEnroll.Click += ButtonEnroll_Click;

            buttonTrain.SetBounds(360, 400, 140, 25);
            buttonTrain.Text = "Modeli Eğit";
            buttonTrain.Click += ButtonTrain_Click;

            buttonRecognize.SetBounds(20, 440, 200, 35);
            buttonRecognize.Text = "Tanımla";
            buttonRecognize.Font = new Font(Font.FontFamily, 11, FontStyle.Bold);
            buttonRecognize.Click += ButtonRecognize_Click;

            labelStatus.SetBounds(20, 480, 480, 60);
            labelStatus.Text = "Hazır.";

            listBoxCart.SetBounds(520, 20, 340, 440);
            var listLabel = new Label { Text = "Kasa Listesi", Location = new Point(520, 0), AutoSize = true };

            Controls.Add(pictureBoxCamera);
            Controls.Add(textBoxFruitName);
            Controls.Add(buttonEnroll);
            Controls.Add(buttonTrain);
            Controls.Add(buttonRecognize);
            Controls.Add(labelStatus);
            Controls.Add(listLabel);
            Controls.Add(listBoxCart);

            FormClosing += (_, _) => { _previewTimer?.Stop(); _camera?.Release(); };
        }

        private void StartCamera()
        {
            _camera = new VideoCapture(0);
            if (!_camera.IsOpened())
            {
                labelStatus.Text = "Kamera açılamadı. Bağlantıyı kontrol edin.";
                return;
            }

            _previewTimer = new System.Windows.Forms.Timer { Interval = 33 }; // ~30 fps
            _previewTimer.Tick += (_, _) =>
            {
                //_camera.Read(_currentFrame); // sadece frame'i güncelle, ekrana basma
                if (_camera.Read(_currentFrame) && !_currentFrame.Empty())
                {
                    pictureBoxCamera.Image?.Dispose();
                    pictureBoxCamera.Image = BitmapConverter.ToBitmap(_currentFrame);
                }
            };
            _previewTimer.Start();
        }

        // Şu anki kamera karesini Data/<meyve adı>/ klasörüne kaydeder (eğitim seti oluşturmak için)
        private void ButtonEnroll_Click(object? sender, EventArgs e)
        {
            var fruitName = textBoxFruitName.Text.Trim();
            if (string.IsNullOrWhiteSpace(fruitName))
            {
                MessageBox.Show("Önce meyve adı girin.");
                return;
            }
            if (_currentFrame.Empty())
            {
                MessageBox.Show("Kameradan görüntü alınamadı.");
                return;
            }

            var folder = Path.Combine(_dataFolder, fruitName);
            Directory.CreateDirectory(folder);

            var fileName = Path.Combine(folder, $"{DateTime.Now:yyyyMMdd_HHmmssfff}.jpg");
            _currentFrame.SaveImage(fileName);

            var count = Directory.GetFiles(folder).Length;
            labelStatus.Text = $"'{fruitName}' için {count}. fotoğraf kaydedildi. " +
                                (count < 25 ? "İyi doğruluk için en az 25-30 fotoğraf öneriyorum (farklı açı/ışık)." : "Yeterli görünüyor, farklı açılardan birkaç tane daha ekleyebilirsiniz.");
        }

        private async void ButtonTrain_Click(object? sender, EventArgs e)
        {
            buttonTrain.Enabled = false;
            buttonRecognize.Enabled = false;
            labelStatus.Text = "Eğitim başlıyor...";

            try
            {
                await Task.Run(() =>
                {
                    Trainer.TrainAndSaveModel(_dataFolder, _modelPath, msg =>
                    {
                        // UI thread'ine güvenli şekilde geç
                        if (labelStatus.IsHandleCreated)
                            labelStatus.Invoke(() => labelStatus.Text = msg);
                    });
                });

                LoadModel();
                labelStatus.Text = "Eğitim tamamlandı. Artık 'Tanımla' kullanılabilir.";
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Eğitim sırasında hata: {ex.Message}");
            }
            finally
            {
                buttonTrain.Enabled = true;
                buttonRecognize.Enabled = true;
            }
        }

        private void LoadModel()
        {
            _mlContext = new MLContext();
            var trainedModel = _mlContext.Model.Load(_modelPath, out _);
            _predictionEngine = _mlContext.Model.CreatePredictionEngine<InMemoryImageData, ImagePrediction>(trainedModel);
        }

        // Kamera karesini yakalayıp modele sorar; sadece bu butona basıldığında çalışır
        private void ButtonRecognize_Click(object? sender, EventArgs e)
        {
            if (_predictionEngine == null)
            {
                if (!File.Exists(_modelPath))
                {
                    MessageBox.Show("Henüz eğitilmiş bir model yok. Önce fotoğraf ekleyip 'Modeli Eğit' deyin.");
                    return;
                }
                LoadModel();
            }

            if (_currentFrame.Empty())
            {
                MessageBox.Show("Kameradan görüntü alınamadı.");
                return;
            }

            var tempPath = Path.Combine(Path.GetTempPath(), "fruit_capture.jpg");
            _currentFrame.SaveImage(tempPath);

            var imageBytes = File.ReadAllBytes(tempPath);
            var prediction = _predictionEngine!.Predict(new InMemoryImageData { Image = imageBytes });
            var maxScore = prediction.Score.Length > 0 ? prediction.Score.Max() : 0f;

            if (maxScore >= CONFIDENCE_THRESHOLD)
            {
                AddToCart(prediction.PredictedLabel, maxScore);
                labelStatus.Text = $"Tanındı: {prediction.PredictedLabel} (%{maxScore * 100:F0})";
            }
            else
            {
                labelStatus.Text = $"Emin olamadım (en yüksek tahmin: {prediction.PredictedLabel} %{maxScore * 100:F0}). " +
                                    "Ürünü kameraya daha net gösterip tekrar deneyin.";
            }
        }

        private void AddToCart(string fruitName, float score)
        {
            // Aynı üründen zaten varsa adedini artır
            for (int i = 0; i < listBoxCart.Items.Count; i++)
            {
                var item = listBoxCart.Items[i]!.ToString()!;
                if (item.StartsWith(fruitName + " x"))
                {
                    var parts = item.Split('x', '(');
                    var qty = int.Parse(parts[1].Trim()) + 1;
                    listBoxCart.Items[i] = $"{fruitName} x{qty} (son güven: %{score * 100:F0})";
                    return;
                }
            }
            listBoxCart.Items.Add($"{fruitName} x1 (güven: %{score * 100:F0})");
        }


    }
}
