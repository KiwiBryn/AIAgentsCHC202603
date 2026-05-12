using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

class Program
{
   static void Main()
   {
      //string imagePath = @"..\..\..\..\images\street.jpg";
      string imagePath = @"C:\Users\BrynLewis\source\repos\AIAgentsCHC202603\Images\Street.jpg";
      string modelPath = @"C:\Users\BrynLewis\source\repos\AIAgentsCHC202603\models\yolo26n.onnx";

      using var bmp = SKBitmap.Decode(imagePath);

      var input = PreprocessLetterbox(bmp, 640, 640);

      using var session = new InferenceSession(modelPath);

      var inputName = session.InputMetadata.Keys.First();
      var inputs = new[] { NamedOnnxValue.CreateFromTensor(inputName, input.Tensor) };

      float[] output;
      using (var results = session.Run(inputs))
         output = results.First().AsEnumerable<float>().ToArray();

      var dets = Postprocess(output, 80, input);

      foreach (var d in dets)
         Console.WriteLine($"{d.ClassId} {d.Score:F2} {d.Bbox}");
   }

   // ---------------- LETTERBOX PREPROCESS ----------------

   public record PreOut(DenseTensor<float> Tensor, float Scale, float PadX, float PadY, int OrigW, int OrigH);

   static PreOut PreprocessLetterbox(SKBitmap bmp, int modelW, int modelH)
   {
      float scale = Math.Min(modelW / (float)bmp.Width, modelH / (float)bmp.Height);
      int newW = (int)(bmp.Width * scale);
      int newH = (int)(bmp.Height * scale);

      int padX = (modelW - newW) / 2;
      int padY = (modelH - newH) / 2;

      using var resized = new SKBitmap(modelW, modelH);
      using (var canvas = new SKCanvas(resized))
      {
         canvas.Clear(SKColors.Black);
         var dest = new SKRect(padX, padY, padX + newW, padY + newH);
         canvas.DrawBitmap(bmp, dest);
      }

      var tensor = new DenseTensor<float>(new[] { 1, 3, modelH, modelW });

      for (int y = 0; y < modelH; y++)
      {
         for (int x = 0; x < modelW; x++)
         {
            var c = resized.GetPixel(x, y);
            tensor[0, 0, y, x] = c.Red / 255f;
            tensor[0, 1, y, x] = c.Green / 255f;
            tensor[0, 2, y, x] = c.Blue / 255f;
         }
      }

      return new PreOut(tensor, scale, padX, padY, bmp.Width, bmp.Height);
   }

   // ---------------- POSTPROCESS ----------------

   public record Detection(SKRect Bbox, int ClassId, float Score);

   static List<Detection> Postprocess(float[] output, int numClasses, PreOut p)
   {
      var dets = new List<Detection>();

      int stride = 4 + numClasses;
      int count = output.Length / stride;

      for (int i = 0; i < count; i++)
      {
         int off = i * stride;

         float cx = output[off + 0];
         float cy = output[off + 1];
         float w = output[off + 2];
         float h = output[off + 3];

         float best = 0;
         int bestId = -1;

         for (int c = 0; c < numClasses; c++)
         {
            float s = output[off + 4 + c];
            if (s > best)
            {
               best = s;
               bestId = c;
            }
         }

         if (best < 0.25f)
            continue;

         float x = (cx - w / 2 - p.PadX) / p.Scale;
         float y = (cy - h / 2 - p.PadY) / p.Scale;
         float ww = w / p.Scale;
         float hh = h / p.Scale;

         dets.Add(new Detection(new SKRect(x, y, x + ww, y + hh), bestId, best));
      }

      return dets;
   }
}
