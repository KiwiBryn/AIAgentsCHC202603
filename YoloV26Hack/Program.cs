// YoloDetector — YOLO object detection using SkiaSharp + ONNX Runtime
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;
using System.Diagnostics;
using static System.Net.Mime.MediaTypeNames;

/// <summary>A single detected object in the original image coordinate space.</summary>
record Detection(
    float X,          // left edge  (pixels in the original image)
    float Y,          // top  edge
    float Width,
    float Height,
    float Confidence, // class probability
    int ClassId);

class Program
{
   const string inputImagePath = @"..\..\..\..\images\street.jpg";
   //const string inputImagePath = @"..\images\street.jpg";
   const string letterboxedImagePath = @"..\..\..\..\images\streetLetterboxed.jpg";
   const string outputImagePath = @"..\..\..\..\images\streetProcessed.jpg";

   //const string outputImagePath = @"..\images\streetProcessed1.jpg";

   //const string modelPath = @"..\..\..\..\models\yolo26s.onnx";
   const string modelPath = @"..\..\..\..\models\yolo26s.onnx";
   //const string modelPath = @"..\models\yolo26n.onnx";
   const string namesPath = @"CocoNames.txt";
   const float confidenceThreshold = 0.15f;
   const int ModelInputSize = 640;    // YOLO's fixed input size
   const float PadColour = 114f;   // standard letterbox grey (0-255)
   private static readonly SKSamplingOptions Sampler = new SKSamplingOptions(SKCubicResampler.Mitchell);

   static int Main()
   {
      // ---- load class names -----------------------------------------------
      string[] classNames = File.ReadAllLines(namesPath);
      Console.WriteLine($"[INFO]  Loaded {classNames.Length} class name(s) from '{namesPath}'");

      // ---- load image -----------------------------------------------
      byte[] imageBytes = File.ReadAllBytes(inputImagePath);
      Console.WriteLine($"[INFO]  Loaded image from {inputImagePath} length {imageBytes.Length} bytes ");

      // ---- load model -----------------------------------------------
      byte[] modelBytes = File.ReadAllBytes(modelPath);
      Console.WriteLine($"[INFO]  Loaded model from {modelPath} length {modelBytes.Length} bytes ");

      // --- Convert image bytes to SKBitmap (SkiaSharp) for processing and drawing
      using SKBitmap? original = SKBitmap.Decode(imageBytes);
      if (original is null)
      {
         Console.Error.WriteLine($"[ERROR] Cannot decode image: {inputImagePath}");
         return 1;
      }
      Console.WriteLine($"[INFO]  Input image  : {original.Width} × {original.Height}");

      /*
      // ---- Letterbox-resize to ModelInputSize × ModelInputSize (preserves aspect ratio; pads with grey rather than distorting)
      float scale = Math.Min((float)ModelInputSize / original.Width, (float)ModelInputSize / original.Height);
      int scaledWidth = (int)Math.Round(original.Width * scale);
      int scaledHeight = (int)Math.Round(original.Height * scale);
      int padLeft = (ModelInputSize - scaledWidth) / 2;
      int padTop = (ModelInputSize - scaledHeight) / 2;

      // Create a 640×640 grey canvas and draw the resized image centered on it
      using SKBitmap letterboxed = new(ModelInputSize, ModelInputSize, SKColorType.Rgb888x, SKAlphaType.Opaque);
      using (SKCanvas lbCanvas = new(letterboxed))
      {
         byte pad = (byte)PadColour;
         lbCanvas.Clear(new SKColor(pad, pad, pad));
         using SKBitmap scaled = original.Resize(new SKImageInfo(scaledWidth, scaledHeight, SKColorType.Rgb888x), new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
         lbCanvas.DrawBitmap(scaled, padLeft, padTop);
         lbCanvas.Flush();
      }
      */

      float scale = Math.Min((float)ModelInputSize / original.Width, (float)ModelInputSize / original.Height);
      float scaledW = original.Width * scale;
      float scaledH = original.Height * scale;
      float padLeft = (ModelInputSize - scaledW) / 2f;
      float padTop = (ModelInputSize - scaledH) / 2f;

      // Rgb888x: bytes are R, G, B, pad — matches the unsafe benchmark's byte-index
      // assumptions.  SKColor.Red/Green/Blue in the other benchmarks abstracts the
      // layout, so they are unaffected by this choice.
      var letterboxed = new SKBitmap(ModelInputSize, ModelInputSize, SKColorType.Rgb888x, SKAlphaType.Opaque);

      using (var canvasX = new SKCanvas(letterboxed))
      using (var imagex = SKImage.FromBitmap(original))
      {
         canvasX.Clear(SKColors.Black);
         canvasX.DrawImage(imagex, new SKRect(padLeft, padTop, padLeft + scaledW, padTop + scaledH), Sampler);
         canvasX.Flush();
      }

      // Create the tensor for ONNX Runtime input: [1, 3, 640, 640]  (NCHW, RGB, float32, 0-1)
      int[] tensorShape = { 1, 3, ModelInputSize, ModelInputSize };
      DenseTensor<float> inputTensor = new(tensorShape);

      var sw = Stopwatch.StartNew();

      /*
      SKColor[] pixels = letterboxed.Pixels;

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
         IntPtr pixPtr = letterboxed.GetPixels();
         byte* pixels = (byte*)pixPtr.ToPointer();
         int stride = letterboxed.RowBytes; // bytes per row

         for (int y = 0; y < ModelInputSize; y++)
         {
            byte* row = pixels + y * stride;
            for (int x = 0; x < ModelInputSize; x++)
            {
               byte* px = row + x * 4;           // Rgb888x: R,G,B,pad
               inputTensor[0, 0, y, x] = px[0] / 255f; // R
               inputTensor[0, 1, y, x] = px[1] / 255f; // G
               inputTensor[0, 2, y, x] = px[2] / 255f; // B
            }
         }
      }
      */

      /*
      SKColor[] pixels = letterboxed.Pixels;
      const float scaler = 1 / 255f;
      int planeSize = ModelInputSize * ModelInputSize ;
      Span<float> buf = inputTensor.Buffer.Span;

      Span<float> rPlane = buf.Slice(0, planeSize);
      Span<float> gPlane = buf.Slice(planeSize, planeSize);
      Span<float> bPlane = buf.Slice(2 * planeSize, planeSize);

      for (int i = 0; i < planeSize; i++) rPlane[i] = pixels[i].Red * scaler;
      for (int i = 0; i < planeSize; i++) gPlane[i] = pixels[i].Green * scaler;
      for (int i = 0; i < planeSize; i++) bPlane[i] = pixels[i].Blue * scaler;
      */


      using var image = SKImage.FromBitmap(letterboxed);
      using var data = image.Encode(SKEncodedImageFormat.Png, 100);
      using var stream = File.OpenWrite(letterboxedImagePath);
      { 
         data.SaveTo(stream);

         stream.Close();
      }
      Console.WriteLine($"[INFO]  Letterboxed saved : {letterboxedImagePath}");

      SKColor[] pixels = letterboxed.Pixels;
      const float scaler = 1 / 255f;
      int planeSize = ModelInputSize * ModelInputSize;
      Span<float> buf = inputTensor.Buffer.Span;


      for (int i = 0; i < planeSize; i++)
      {
         SKColor px = pixels[i];
         buf[i] = px.Red * scaler;
         buf[planeSize + i] = px.Green * scaler;
         buf[2 * planeSize + i] = px.Blue * scaler;
      }

      Console.WriteLine($"[INFO]  Tensor built : {sw.ElapsedMilliseconds} ms");

      // ---- ONNX Runtime inference - load model 
      sw.Restart();
      //SessionOptions sessionOptions = new SessionOptions()
      //{
      // Tinker with options to see if can get faster inference (e.g. enable CUDA or OpenVINO execution providers if available):
      //};
      // using InferenceSession session = new(modelBytes);

      using InferenceSession session = new(modelBytes);

      string inputName = session.InputNames[0];
      string outputName = session.OutputNames[0];
      Console.WriteLine($"[INFO]  Model input  : '{inputName}' Model output : '{outputName}'");

      List<NamedOnnxValue> inputs =
      [
          NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
      ];

      // ---- ONNX Runtime inference 
      using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(inputs);
      Console.WriteLine($"[INFO]  Inference    : {sw.ElapsedMilliseconds} ms");

      // -- Parse Yolo26 output tensors and apply confidence threshold to get final detections in original image space
      sw.Restart();
      Tensor<float> logits = results[0].AsTensor<float>(); // [1, 300, 80]
      Tensor<float> predBoxes = results[1].AsTensor<float>(); // [1, 300, 4]

      int maxDet = logits.Dimensions[1]; // 300
      int numClasses = logits.Dimensions[2]; // 80

      List<Detection> finalDetections = new(64);
      
      for (int i = 0; i < maxDet; i++)
      {
         // Find the highest-confidence class after sigmoid
         float maxProb = 0f;
         int maxCls = 0;
         for (int c = 0; c < numClasses; c++)
         {
            float prob = 1f / (1f + MathF.Exp(-logits[0, i, c]));
            if (prob > maxProb) { maxProb = prob; maxCls = c; }
         }

         if (maxProb < confidenceThreshold) continue;

         // Normalised cx, cy, w, h → letterboxed 640×640 pixel space
         float cx = predBoxes[0, i, 0] * ModelInputSize;
         float cy = predBoxes[0, i, 1] * ModelInputSize;
         float bw = predBoxes[0, i, 2] * ModelInputSize;
         float bh = predBoxes[0, i, 3] * ModelInputSize;

         // Undo letterbox transform → original image pixel space
         float x1 = Math.Clamp((cx - bw * 0.5f - padLeft) / scale, 0f, original.Width);
         float y1 = Math.Clamp((cy - bh * 0.5f - padTop) / scale, 0f, original.Height);
         float x2 = Math.Clamp((cx + bw * 0.5f - padLeft) / scale, 0f, original.Width);
         float y2 = Math.Clamp((cy + bh * 0.5f - padTop) / scale, 0f, original.Height);

         if (x2 <= x1 || y2 <= y1) continue;

         finalDetections.Add(new Detection(x1, y1, x2 - x1, y2 - y1, maxProb, maxCls));
      }
      Console.WriteLine($"[INFO]  Detections   : {finalDetections.Count} above conf={confidenceThreshold:F2}  ({sw.ElapsedMilliseconds} ms)");

      // --- Display detections in console before drawing (optional, but good for debugging)
      foreach (Detection d in finalDetections.OrderByDescending(d => d.Confidence))
      {
         string name = d.ClassId < classNames.Length ? classNames[d.ClassId] : $"class_{d.ClassId}";
         Console.WriteLine($"│  {name,-20}│  {d.Confidence:P1,-6}  │  {d.X:F0},{d.Y:F0},{d.Width:F0}×{d.Height:F0}");
      }

      // ---- Draw bounding boxes + labels onto a copy of the original image 
      using SKBitmap markedUpImage = original.Copy();
      using SKCanvas skCanvas = new(markedUpImage);

      float strokeWidth = Math.Max(2f, original.Width / 500f);
      float fontSize = Math.Max(14f, original.Height / 55f);

      // SKFont owns size / typeface / embolden / edging (replaces deprecated SKPaint text properties)
      using SKFont labelFont = new(SKTypeface.Default, fontSize)
      {
         Embolden = true,
         Edging = SKFontEdging.Antialias,
      };

      foreach (Detection det in finalDetections)
      {
         string name = det.ClassId < classNames.Length ? classNames[det.ClassId] : $"class_{det.ClassId}";
         string label = $"{name}  {det.Confidence:P0}";

         SKColor colour = ClassColour(det.ClassId);

         // ── Bounding box ─────────────────────────────────────────────
         using SKPaint boxPaint = new()
         {
            Color = colour,
            Style = SKPaintStyle.Stroke,
            StrokeWidth = strokeWidth,
            IsAntialias = true,
         };
         skCanvas.DrawRect(new SKRect(det.X, det.Y, det.X + det.Width, det.Y + det.Height), boxPaint);

         // ── Label background + text ───────────────────────────────────
         float textW = labelFont.MeasureText(label);
         float textH = fontSize + 6f;
         float labelY = det.Y >= textH ? det.Y - textH : det.Y + det.Height;

         using SKPaint bgPaint = new() { Color = colour };
         using SKPaint textPaint = new() { Color = SKColors.White, IsAntialias = true };

         skCanvas.DrawRect(new SKRect(det.X, labelY, det.X + textW + 6f, labelY + textH), bgPaint);
         skCanvas.DrawText(label, det.X + 3f, labelY + textH - 5f, labelFont, textPaint);
      }

      skCanvas.Flush();

      using SKImage outputImage = SKImage.FromBitmap(markedUpImage);
      using SKData outputData = outputImage.Encode(SKEncodedImageFormat.Jpeg, 95);
      File.WriteAllBytes(outputImagePath, outputData.ToArray());

      Console.WriteLine($"[INFO]  Output saved : {outputImagePath}");
      
      Console.WriteLine($"Press <Enter to exit>");
      Console.ReadLine();
      return 0;
   }

   static SKColor ClassColour(int classId)
   {
      // Golden-angle step ensures maximum perceptual spacing
      float hue = classId * 137.508f % 360f;
      return SKColor.FromHsv(hue, 85f, 95f); // saturation & value in 0-100
   }
}

   /*
   // ── Drawing ───────────────────────────────────────────────────────────────

   /// <summary>
   /// Draws coloured bounding boxes and class-name labels onto a copy of
   /// <paramref name="source"/> and saves it to <paramref name="outputPath"/>.
   /// </summary>
   static void DrawDetections(
       SKBitmap source,
       List<Detection> detections,
       string[] classNames,
       string outputPath)
   {
      // Work on a mutable copy so the original bitmap is unchanged
      using SKBitmap canvas = source.Copy();
      using SKCanvas skCanvas = new(canvas);

      float strokeWidth = Math.Max(2f, source.Width / 500f);
      float fontSize = Math.Max(14f, source.Height / 55f);

      // SKFont owns size / typeface / embolden / edging (replaces deprecated SKPaint text properties)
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

         // ── Bounding box ─────────────────────────────────────────────
         using SKPaint boxPaint = new()
         {
            Color = colour,
            Style = SKPaintStyle.Stroke,
            StrokeWidth = strokeWidth,
            IsAntialias = true,
         };
         skCanvas.DrawRect(new SKRect(det.X, det.Y, det.X + det.Width, det.Y + det.Height), boxPaint);

         // ── Label background + text ───────────────────────────────────
         float textW = labelFont.MeasureText(label);
         float textH = fontSize + 6f;
         float labelY = det.Y >= textH ? det.Y - textH : det.Y + det.Height;

         using SKPaint bgPaint = new() { Color = colour };
         using SKPaint textPaint = new() { Color = SKColors.White, IsAntialias = true };

         skCanvas.DrawRect(new SKRect(det.X, labelY, det.X + textW + 6f, labelY + textH), bgPaint);
         skCanvas.DrawText(label, det.X + 3f, labelY + textH - 5f, labelFont, textPaint);
      }

      skCanvas.Flush();

      // Determine output format from extension
      bool isPng = outputPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase);
      SKEncodedImageFormat fmt = isPng ? SKEncodedImageFormat.Png : SKEncodedImageFormat.Jpeg;
      using SKImage img = SKImage.FromBitmap(canvas);
      using SKData data = img.Encode(fmt, 95);
      File.WriteAllBytes(outputPath, data.ToArray());


   }

   /// <summary>
   /// Maps a class index to a visually distinct HSV colour using the
   /// "golden-angle" hue spacing so adjacent class IDs don't look similar.
   /// </summary>
   static SKColor ClassColour(int classId)
   {
      // Golden-angle step ensures maximum perceptual spacing
      float hue = classId * 137.508f % 360f;
      return SKColor.FromHsv(hue, 85f, 95f); // saturation & value in 0-100
   }
}


/*
       //using SKBitmap? original = SKBitmap.Decode(imagePath);
      if (original is null)
      {
         Console.Error.WriteLine($"[ERROR] Cannot decode image: {imagePath}");
         return 1;
      }
      int origW = original.Width;
      int origH = original.Height;
      Console.WriteLine($"[INFO]  Input image  : {origW} × {origH}");

      // ════════════════════════════════════════════════════════════════════
      // 2. Letterbox-resize to ModelInputSize × ModelInputSize
      //    (preserves aspect ratio; pads with grey rather than distorting)
      // ════════════════════════════════════════════════════════════════════
      float scale = Math.Min((float)ModelInputSize / origW,
                              (float)ModelInputSize / origH);
      int scaledW = (int)Math.Round(origW * scale);
      int scaledH = (int)Math.Round(origH * scale);
      int padLeft = (ModelInputSize - scaledW) / 2;
      int padTop = (ModelInputSize - scaledH) / 2;

      // Create a 640×640 grey canvas and draw the resized image centred on it
      using SKBitmap letterboxed = new(ModelInputSize, ModelInputSize,
                                      SKColorType.Rgb888x, SKAlphaType.Opaque);
      using (SKCanvas lbCanvas = new(letterboxed))
      {
         byte pad = (byte)PadColour;
         lbCanvas.Clear(new SKColor(pad, pad, pad));
         using SKBitmap scaled = original.Resize(
             new SKImageInfo(scaledW, scaledH, SKColorType.Rgb888x),
             new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
         lbCanvas.DrawBitmap(scaled, padLeft, padTop);
         lbCanvas.Flush();
      }
      Console.WriteLine($"[INFO]  Letterboxed : scale={scale:F4}  pad=({padLeft},{padTop})");

      // ════════════════════════════════════════════════════════════════════
      // 3. Build input tensor  [1, 3, 640, 640]  (NCHW, RGB, float32, 0-1)
      // ════════════════════════════════════════════════════════════════════
      var sw = Stopwatch.StartNew();
      int[] tensorShape = { 1, 3, ModelInputSize, ModelInputSize };
      DenseTensor<float> inputTensor = new(tensorShape);

      // Use unsafe pixel-buffer access for speed (Rgb888x → 4 bytes: R G B _)
      unsafe
      {
         IntPtr pixPtr = letterboxed.GetPixels();
         byte* pixels = (byte*)pixPtr.ToPointer();
         int stride = letterboxed.RowBytes; // bytes per row

         for (int y = 0; y < ModelInputSize; y++)
         {
            byte* row = pixels + y * stride;
            for (int x = 0; x < ModelInputSize; x++)
            {
               byte* px = row + x * 4;           // Rgb888x: R,G,B,pad
               inputTensor[0, 0, y, x] = px[0] / 255f; // R
               inputTensor[0, 1, y, x] = px[1] / 255f; // G
               inputTensor[0, 2, y, x] = px[2] / 255f; // B
            }
         }
      }
      Console.WriteLine($"[INFO]  Tensor built : {sw.ElapsedMilliseconds} ms");

      // ════════════════════════════════════════════════════════════════════
      // 4. ONNX Runtime inference
      // ════════════════════════════════════════════════════════════════════
      sw.Restart();
      using InferenceSession session = new(modelPath);

      string inputName = session.InputNames[0];
      string outputName = session.OutputNames[0];
      Console.WriteLine($"[INFO]  Model input  : '{inputName}'");
      Console.WriteLine($"[INFO]  Model output : '{outputName}'");

      List<NamedOnnxValue> inputs =
      [
          NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
      ];

      using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(inputs);
      Console.WriteLine($"[INFO]  Inference    : {sw.ElapsedMilliseconds} ms");

      // ════════════════════════════════════════════════════════════════════
      // 5. Parse YOLO26 output — two tensors:
      //
      //   logits     [1, 300, 80]  raw class logits → sigmoid → confidence
      //   pred_boxes [1, 300, 4]   normalised cx, cy, w, h  (0-1 rel. to 640×640)
      //
      //   NMS done inside model; unused slots have all-negative logits
      //   (sigmoid → ~0) and are dropped by the confidence threshold.
      // ════════════════════════════════════════════════════════════════════
      sw.Restart();
      Tensor<float> logits = results[0].AsTensor<float>(); // [1, 300, 80]
      Tensor<float> predBoxes = results[1].AsTensor<float>(); // [1, 300, 4]

      int maxDet = logits.Dimensions[1]; // 300
      int numClasses = logits.Dimensions[2]; // 80

      List<Detection> finalDetections = new(64);

      for (int i = 0; i < maxDet; i++)
      {
         // Find the highest-confidence class after sigmoid
         float maxProb = 0f;
         int maxCls = 0;
         for (int c = 0; c < numClasses; c++)
         {
            float prob = 1f / (1f + MathF.Exp(-logits[0, i, c]));
            if (prob > maxProb) { maxProb = prob; maxCls = c; }
         }

         if (maxProb < confidenceThreshold) continue;

         // Normalised cx, cy, w, h → letterboxed 640×640 pixel space
         float cx = predBoxes[0, i, 0] * ModelInputSize;
         float cy = predBoxes[0, i, 1] * ModelInputSize;
         float bw = predBoxes[0, i, 2] * ModelInputSize;
         float bh = predBoxes[0, i, 3] * ModelInputSize;

         // Undo letterbox transform → original image pixel space
         float x1 = Math.Clamp((cx - bw * 0.5f - padLeft) / scale, 0f, origW);
         float y1 = Math.Clamp((cy - bh * 0.5f - padTop) / scale, 0f, origH);
         float x2 = Math.Clamp((cx + bw * 0.5f - padLeft) / scale, 0f, origW);
         float y2 = Math.Clamp((cy + bh * 0.5f - padTop) / scale, 0f, origH);

         if (x2 <= x1 || y2 <= y1) continue;

         finalDetections.Add(new Detection(x1, y1, x2 - x1, y2 - y1, maxProb, maxCls));
      }

      Console.WriteLine($"[INFO]  Detections   : {finalDetections.Count} above conf={confidenceThreshold:F2}  ({sw.ElapsedMilliseconds} ms)");

      // ════════════════════════════════════════════════════════════════════
      // 6. Draw bounding boxes + labels onto a copy of the original image
      // ════════════════════════════════════════════════════════════════════
      string ext = Path.GetExtension(imagePath);
      string outputPath = Path.Combine(
          Path.GetDirectoryName(Path.GetFullPath(imagePath)) ?? ".",
          Path.GetFileNameWithoutExtension(imagePath) + "_detected" + ext);

      DrawDetections(original, finalDetections, classNames, outputPath);

      // ---- print results --------------------------------------------------
      Console.WriteLine();
      Console.WriteLine("┌─────────────────────────────────────────────────────────────┐");
      Console.WriteLine("│  Detections                                                 │");
      Console.WriteLine("├──────────────────────┬──────────┬──────────────────────────┤");
      Console.WriteLine("│  Class               │  Conf    │  Bounding Box (x,y,w,h)  │");
      Console.WriteLine("├──────────────────────┼──────────┼──────────────────────────┤");
      foreach (Detection d in finalDetections.OrderByDescending(d => d.Confidence))
      {
         string name = d.ClassId < classNames.Length ? classNames[d.ClassId] : $"class_{d.ClassId}";
         Console.WriteLine($"│  {name,-20}│  {d.Confidence:P1,-6}  │  {d.X:F0},{d.Y:F0},{d.Width:F0}×{d.Height:F0}");
      }
      Console.WriteLine("└──────────────────────────────────────────────────────────────┘");
      Console.WriteLine();
      Console.WriteLine($"[INFO]  Output saved : {outputPath}");
      return 0;
   }

   // ── Drawing ───────────────────────────────────────────────────────────────

   /// <summary>
   /// Draws coloured bounding boxes and class-name labels onto a copy of
   /// <paramref name="source"/> and saves it to <paramref name="outputPath"/>.
   /// </summary>
   static void DrawDetections(
       SKBitmap source,
       List<Detection> detections,
       string[] classNames,
       string outputPath)
   {
      // Work on a mutable copy so the original bitmap is unchanged
      using SKBitmap canvas = source.Copy();
      using SKCanvas skCanvas = new(canvas);

      float strokeWidth = Math.Max(2f, source.Width / 500f);
      float fontSize = Math.Max(14f, source.Height / 55f);

      // SKFont owns size / typeface / embolden / edging (replaces deprecated SKPaint text properties)
      using SKFont labelFont = new(SKTypeface.Default, fontSize)
      {
         Embolden = true,
         Edging = SKFontEdging.Antialias,
      };

      foreach (Detection det in detections)
      {
         string name = det.ClassId < classNames.Length
                            ? classNames[det.ClassId]
                            : $"class_{det.ClassId}";
         string label = $"{name}  {det.Confidence:P0}";

         SKColor colour = ClassColour(det.ClassId);

         // ── Bounding box ─────────────────────────────────────────────
         using SKPaint boxPaint = new()
         {
            Color = colour,
            Style = SKPaintStyle.Stroke,
            StrokeWidth = strokeWidth,
            IsAntialias = true,
         };
         skCanvas.DrawRect(new SKRect(det.X, det.Y, det.X + det.Width, det.Y + det.Height), boxPaint);

         // ── Label background + text ───────────────────────────────────
         float textW = labelFont.MeasureText(label);
         float textH = fontSize + 6f;
         float labelY = det.Y >= textH ? det.Y - textH : det.Y + det.Height;

         using SKPaint bgPaint = new() { Color = colour };
         using SKPaint textPaint = new() { Color = SKColors.White, IsAntialias = true };

         skCanvas.DrawRect(new SKRect(det.X, labelY, det.X + textW + 6f, labelY + textH), bgPaint);
         skCanvas.DrawText(label, det.X + 3f, labelY + textH - 5f, labelFont, textPaint);
      }

      skCanvas.Flush();

      // Determine output format from extension
      bool isPng = outputPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase);
      SKEncodedImageFormat fmt = isPng ? SKEncodedImageFormat.Png : SKEncodedImageFormat.Jpeg;
      using SKImage img = SKImage.FromBitmap(canvas);
      using SKData data = img.Encode(fmt, 95);
      File.WriteAllBytes(outputPath, data.ToArray());
   }

   /// <summary>
   /// Maps a class index to a visually distinct HSV colour using the
   /// "golden-angle" hue spacing so adjacent class IDs don't look similar.
   /// </summary>
   static SKColor ClassColour(int classId)
   {
      // Golden-angle step ensures maximum perceptual spacing
      float hue = classId * 137.508f % 360f;
      return SKColor.FromHsv(hue, 85f, 95f); // saturation & value in 0-100
   }
}
*/