// YoloDetector — YOLO26 inference  ·  LETTERBOX preprocessing
//
// The source image is scaled to fit inside 640×640 while preserving its
// aspect ratio.  Grey (114,114,114) padding fills the unused borders.
// Box coordinates are mapped back by reversing the scale + pad offsets.
//
// Input    : [1, 3, 640, 640]      float32, NCHW, normalised 0-1, RGB
// Output 0 : 'logits'     [1,300,80]  raw class logits → sigmoid → confidence
// Output 1 : 'pred_boxes' [1,300,4]   normalised cx,cy,w,h (0-1 rel. to 640×640)
//
// Usage:  dotnet run

using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;
using System.Diagnostics;

namespace YoloDetector;

record Detection(float X, float Y, float Width, float Height, float Confidence, int ClassId);

class Program
{
   const int ModelInputSize = 640;
   const float PadColour = 114f;   // standard letterbox grey (0-255)
   const float DefaultConfidence = 0.1f;

   static async Task<int> Main()
   {
    //  string imagePath = @"..\BenchmarkImages\640x480.jpg";
      string imagePath = @"..\..\..\..\Images\street.jpg";
      //string modelPath = @"..\models\yolo26s.onnx";
      string modelPath = @"..\..\..\..\models\yolo26n.onnx";
      string namesPath = @"CocoNames.txt";
      float confThresh = DefaultConfidence;

      // foreach (string p in new[] { imagePath, modelPath, namesPath })
      //{
      //  if (!File.Exists(p)) { Console.Error.WriteLine($"[ERROR] File not found: {p}"); return 1; }
      //}

      string[] classNames = File.ReadAllLines(namesPath).Select(l => l.Trim()).Where(l => l.Length > 0).ToArray();
      Console.WriteLine($"[INFO]  Loaded {classNames.Length} class name(s)");

      // ════════════════════════════════════════════════════════════════════
      // 1. Load original image
      // ════════════════════════════════════════════════════════════════════
      using SKBitmap? original = SKBitmap.Decode(imagePath);
      //if (original is null) { Console.Error.WriteLine($"[ERROR] Cannot decode image"); return 1; }
      int origW = original.Width, origH = original.Height;
      Console.WriteLine($"[INFO]  Input image  : {origW} × {origH}");

      // ════════════════════════════════════════════════════════════════════
      // 2. LETTERBOX — scale to fit 640×640, pad remainder with grey
      //    Preserves aspect ratio; no pixels are distorted.
      //    Coordinate mapping (step 5): x_orig = (x_lb - padLeft) / scale
      // ════════════════════════════════════════════════════════════════════
      float scale = Math.Min((float)ModelInputSize / origW, (float)ModelInputSize / origH);
      int scaledW = (int)Math.Round(origW * scale);
      int scaledH = (int)Math.Round(origH * scale);
      int padLeft = (ModelInputSize - scaledW) / 2;
      int padTop = (ModelInputSize - scaledH) / 2;

      using SKBitmap modelInput = new(ModelInputSize, ModelInputSize, SKColorType.Rgb888x, SKAlphaType.Opaque);
      using (SKCanvas lbCanvas = new(modelInput))
      {
         byte pad = (byte)PadColour;
         lbCanvas.Clear(new SKColor(pad, pad, pad));
         //using SKBitmap scaled = original.Resize(
         //    new SKImageInfo(scaledW, scaledH, SKColorType.Rgb888x),
         //    new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
         lbCanvas.DrawBitmap(modelInput, padLeft, padTop);
         lbCanvas.Flush();
      }
      Console.WriteLine($"[INFO]  Model InputSize  : x={ModelInputSize:F0} y={ModelInputSize:F0}");
      Console.WriteLine($"[INFO]  Letterboxed  : scale={scale:F4}  pad=({padLeft},{padTop})");

      // ════════════════════════════════════════════════════════════════════
      // 3. Build input tensor  [1, 3, 640, 640]  NCHW, float32, 0-1
      // ════════════════════════════════════════════════════════════════════
      var sw = Stopwatch.StartNew();
      DenseTensor<float> inputTensor = new(new[] { 1, 3, ModelInputSize, ModelInputSize });

      // Baseline: get pixel colour via GetPixel(x,y) → slow (1.5s)
      /*
      SKColor[] pixels = modelInput.Pixels;
      for (int y = 0; y < ModelInputSize; y++)
         for (int x = 0; x < ModelInputSize; x++)
         {
            SKColor px = pixels[y * ModelInputSize + x];
            inputTensor[0, 0, y, x] = px.Red / 255f;
            inputTensor[0, 1, y, x] = px.Green / 255f;
            inputTensor[0, 2, y, x] = px.Blue / 255f;
         }
      */

      /*
      unsafe
      {
         byte* pixels = (byte*)modelInput.GetPixels().ToPointer();
         int stride = modelInput.RowBytes;
         for (int y = 0; y < ModelInputSize; y++)
         {
            byte* row = pixels + y * stride;
            for (int x = 0; x < ModelInputSize; x++)
            {
               byte* px = row + x * 4;
               inputTensor[0, 0, y, x] = px[0] / 255f; // R
               inputTensor[0, 1, y, x] = px[1] / 255f; // G
               inputTensor[0, 2, y, x] = px[2] / 255f; // B
            }
         }
      }
      */

      SKColor[] pixels = modelInput.Pixels;
      const float scaler = 1 / 255f;
      int planeSize = ModelInputSize * ModelInputSize;
      Span<float> buf = inputTensor.Buffer.Span;

      Span<float> rPlane = buf.Slice(0, planeSize);
      Span<float> gPlane = buf.Slice(planeSize, planeSize);
      Span<float> bPlane = buf.Slice(2 * planeSize, planeSize);

      for (int i = 0; i < planeSize; i++) rPlane[i] = pixels[i].Red * scaler;
      for (int i = 0; i < planeSize; i++) gPlane[i] = pixels[i].Green * scaler;
      for (int i = 0; i < planeSize; i++) bPlane[i] = pixels[i].Blue * scaler;

      Console.WriteLine($"[INFO]  Load tensor    : {sw.ElapsedMilliseconds} ms");

      // ════════════════════════════════════════════════════════════════════
      // 4. ONNX inference
      // ════════════════════════════════════════════════════════════════════
      sw.Restart();

      var opts = new SessionOptions();

      //opts.IntraOpNumThreads = Environment.ProcessorCount;
      //opts.InterOpNumThreads = 10;
      //opts.ExecutionMode = ExecutionMode.ORT_PARALLEL;
      opts.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
      opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL | GraphOptimizationLevel.ORT_ENABLE_EXTENDED | GraphOptimizationLevel.ORT_ENABLE_LAYOUT;
      // opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_BASIC;
      // opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_EXTENDED;
      // opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
      // opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_LAYOUT;

      NamedOnnxValue onnxInputvalue;

      using (InferenceSession session = new(modelPath, opts))
      {
         Console.WriteLine($"[INFO]  Model input  : '{session.InputNames[0]}'");

         onnxInputvalue = NamedOnnxValue.CreateFromTensor(session.InputNames[0], inputTensor);

         sw.Restart();

         using var results = session.Run([onnxInputvalue]);

         Console.WriteLine($"[INFO]  Inference    : {sw.ElapsedMilliseconds / 10} ms");

         // ════════════════════════════════════════════════════════════════════
         // 5. Parse output + MAP BACK via letterbox inverse
         //    x_orig = (cx_px - padLeft) / scale     (same for y, x2, y2)
         // ════════════════════════════════════════════════════════════════════
         sw.Restart();
         Tensor<float> logits = results[0].AsTensor<float>(); // [1,300,80]
         Tensor<float> predBoxes = results[1].AsTensor<float>(); // [1,300,4]
         int maxDet = logits.Dimensions[1], numClasses = logits.Dimensions[2];

         List<Detection> finalDetections = new(64);
         for (int i = 0; i < maxDet; i++)
         {
            float maxProb = 0f; int maxCls = 0;
            for (int c = 0; c < numClasses; c++)
            {
               float prob = 1f / (1f + MathF.Exp(-logits[0, i, c]));
               if (prob > maxProb) { maxProb = prob; maxCls = c; }
            }
            if (maxProb < confThresh) continue;

            // Normalised → 640×640 letterboxed pixel space
            float cx = predBoxes[0, i, 0] * ModelInputSize;
            float cy = predBoxes[0, i, 1] * ModelInputSize;
            float bw = predBoxes[0, i, 2] * ModelInputSize;
            float bh = predBoxes[0, i, 3] * ModelInputSize;

            // Reverse letterbox: subtract padding, divide by scale
            float x1 = Math.Clamp((cx - bw * 0.5f - padLeft) / scale, 0f, origW);
            float y1 = Math.Clamp((cy - bh * 0.5f - padTop) / scale, 0f, origH);
            float x2 = Math.Clamp((cx + bw * 0.5f - padLeft) / scale, 0f, origW);
            float y2 = Math.Clamp((cy + bh * 0.5f - padTop) / scale, 0f, origH);
            if (x2 <= x1 || y2 <= y1) continue;

            finalDetections.Add(new Detection(x1, y1, x2 - x1, y2 - y1, maxProb, maxCls));
         }
         Console.WriteLine($"[INFO]  Detections   : {finalDetections.Count} above conf={confThresh:F2}  ({sw.ElapsedMilliseconds} ms)");

         // ════════════════════════════════════════════════════════════════════
         // 6. Draw and save
         // ════════════════════════════════════════════════════════════════════
         string ext = Path.GetExtension(imagePath);
         string outputPath = Path.Combine(
             Path.GetDirectoryName(Path.GetFullPath(imagePath)) ?? ".",
             Path.GetFileNameWithoutExtension(imagePath) + "_detected1" + ext);

         DrawDetections(original, finalDetections, classNames, outputPath);

         Console.WriteLine();
         Console.WriteLine("┌─────────────────────────────────────────────────────────────┐");
         Console.WriteLine("│  Detections                                                 │");
         Console.WriteLine("├──────────────────────┬──────────┬──────────────────────────┤");
         Console.WriteLine("│  Class               │  Conf    │  Bounding Box (x,y,w×h)  │");
         Console.WriteLine("├──────────────────────┼──────────┼──────────────────────────┤");
         foreach (Detection d in finalDetections.OrderByDescending(d => d.Confidence))
         {
            string name = d.ClassId < classNames.Length ? classNames[d.ClassId] : $"class_{d.ClassId}";
            Console.WriteLine($"│  {name,-20}│  {d.Confidence:P1,-6}  │  {d.X:F0},{d.Y:F0}  {d.Width:F0}×{d.Height:F0}");
         }
         Console.WriteLine("└──────────────────────────────────────────────────────────────┘");
         Console.WriteLine($"\n[INFO]  Output saved : {outputPath}");
      }
      Console.WriteLine("Press Enter to exit...");
      Console.ReadLine();
      return 0;
   }

   static void DrawDetections(SKBitmap source, List<Detection> detections,
                              string[] classNames, string outputPath)
   {
      using SKBitmap canvas = source.Copy();
      using SKCanvas skCanvas = new(canvas);
      float strokeWidth = Math.Max(2f, source.Width / 500f);
      float fontSize = Math.Max(14f, source.Height / 55f);

      using SKFont labelFont = new(SKTypeface.Default, fontSize)
      {
         Embolden = true,
         Edging = SKFontEdging.Antialias,
      };

      foreach (Detection det in detections)
      {
         string name = det.ClassId < classNames.Length ? classNames[det.ClassId] : $"class_{det.ClassId}";
         string label = $"{name}  {det.Confidence:P0}";
         SKColor colour = ClassColour(det.ClassId);

         using SKPaint boxPaint = new()
         {
            Color = colour,
            Style = SKPaintStyle.Stroke,
            StrokeWidth = strokeWidth,
            IsAntialias = true,
         };
         skCanvas.DrawRect(new SKRect(det.X, det.Y, det.X + det.Width, det.Y + det.Height), boxPaint);

         float textW = labelFont.MeasureText(label);
         float textH = fontSize + 6f;
         float labelY = det.Y >= textH ? det.Y - textH : det.Y + det.Height;

         using SKPaint bgPaint = new() { Color = colour };
         using SKPaint textPaint = new() { Color = SKColors.White, IsAntialias = true };
         skCanvas.DrawRect(new SKRect(det.X, labelY, det.X + textW + 6f, labelY + textH), bgPaint);
         skCanvas.DrawText(label, det.X + 3f, labelY + textH - 5f, labelFont, textPaint);
      }
      skCanvas.Flush();

      bool isPng = outputPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase);
      using SKImage img = SKImage.FromBitmap(canvas);
      using SKData data = img.Encode(isPng ? SKEncodedImageFormat.Png : SKEncodedImageFormat.Jpeg, 95);
      File.WriteAllBytes(outputPath, data.ToArray());
   }

   static SKColor ClassColour(int classId)
   {
      float hue = classId * 137.508f % 360f;
      return SKColor.FromHsv(hue, 85f, 95f);
   }
}