# FruitPOS – Kassensystem mit Produkterkennung per Kamera

Prototyp einer POS-Erweiterung in C# und WinForms. Die Anwendung erkennt Produkte über die Laptop-Kamera und fügt sie automatisch zur Kassenliste hinzu.

## Funktionen

- Live-Vorschau des Kamerabilds (OpenCvSharp)
- Modelltraining mit selbst aufgenommenen Beispielfotos (ML.NET, Transfer Learning mit ResNetV2-101)
- Erkennung anhand eines Einzelbilds nach Klick auf „Tanımla“ (Erkennen), kein dauerhaftes Scannen
- Erkennungen unter 90 % Konfidenz werden nicht automatisch hinzugefügt
- Wird ein Produkt erneut erkannt, erhöht sich die Menge in der Kassenliste

## Technologien

- .NET 8 (Windows), WinForms
- OpenCvSharp4: Kamerazugriff
- Microsoft.ML / Microsoft.ML.Vision: Bildklassifizierung
- SciSharp.TensorFlow.Redist: Grundlage für das Transfer Learning

## Installation

```bash
dotnet restore
dotnet run
```

## Verwendung

1. Namen der Frucht eingeben und mit „Örnek Ekle“ (Beispiel hinzufügen) 25 bis 30 Fotos aus verschiedenen Winkeln und bei unterschiedlichem Licht aufnehmen.
2. Mit „Modeli Eğit“ (Modell trainieren) das Training starten. Dabei wird `model.zip` erstellt.
3. Mit „Tanımla“ (Erkennen) ein Einzelbild aufnehmen und das Produkt erkennen lassen.

## Hinweise

- Für neue Produkte muss das Modell neu trainiert werden. Ein Wechsel zu einem Few-Shot-Ansatz mit Embeddings wird geprüft.
- Für die Verteilung reicht `model.zip` nicht aus. Wegen der nativen Abhängigkeiten von TensorFlow und OpenCV wird die gesamte Ausgabe von `dotnet publish` benötigt.

## Status

Prototyp in Entwicklung
