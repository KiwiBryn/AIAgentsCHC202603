//---------------------------------------------------------------------------------
// Copyright (c) March 2026, devMobile Software
//
// http://www.apache.org/licenses/LICENSE-2.0
//
//---------------------------------------------------------------------------------
using Microsoft.Extensions.Configuration;
using SkiaSharp;


namespace devMobile.SkiaSharpScale;

internal class Program
{
   private static Models.ApplicationSettings? _applicationSettings;

   static void Main(string[] args)
   {
      Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss} SecurityCamera.Video");
#if RELEASE
         Console.WriteLine("RELEASE");
#else
      Console.WriteLine("DEBUG");
#endif

      // load the app settings into configuration
      var configuration = new ConfigurationBuilder()
           .AddJsonFile("appsettings.json", false, true)
      .AddUserSecrets<Program>()
      .Build();

      _applicationSettings = configuration.GetSection("ApplicationSettings").Get<Models.ApplicationSettings>();
      if (_applicationSettings == null)
      {
         Console.WriteLine("ApplicationSettings broken or empty");

         Console.WriteLine("Press any key to close the application");
         Console.ReadKey();

         return;
      }

      int modelW = _applicationSettings.ModelWidth;
      int modelH = _applicationSettings.ModelHeight;

      using (var data = File.OpenRead(_applicationSettings.FilePathInput))
      using (var bmp = SKBitmap.Decode(data))
      {
         int ow = bmp.Width;
         int oh = bmp.Height;

         using var resized = bmp.Resize(new SKImageInfo(modelW, modelH), new SKSamplingOptions());

         using SKImage image = SKImage.FromBitmap(resized);
         {
            // 3) Encode as JPEG and save
            using SKData jpgData = image.Encode(SKEncodedImageFormat.Jpeg, 92);
            using var fs = File.OpenWrite(_applicationSettings.FilePathOutput);
            jpgData.SaveTo(fs);
         }
      }
   }
}


/*
using SkiaSharp;
using Microsoft.ML.OnnxRuntime.Tensors;

public sealed class Yolo26Preprocessor
{
    public sealed record PreprocessResult(
        DenseTensor<float> Tensor,
using SkiaSharp;
using Microsoft.ML.OnnxRuntime.Tensors;

public sealed class Yolo26Preprocessor
{
    public sealed record PreprocessResult(
        DenseTensor<float> Tensor,
        int OrigW,
        int OrigH,
        int ModelW,
        int ModelH,
        float Scale,
        int PadX,
        int PadY
    );

    public PreprocessResult Preprocess(string path, int modelW, int modelH)
    {
        using var data = File.OpenRead(path);
        using var bmp = SKBitmap.Decode(data);
        return Preprocess(bmp, modelW, modelH);
    }

    public PreprocessResult Preprocess(SKBitmap bmp, int modelW, int modelH)
    {
        int ow = bmp.Width;
        int oh = bmp.Height;

        float scale = Math.Min((float)modelW / ow, (float)modelH / oh);
        int newW = (int)(ow * scale);
        int newH = (int)(oh * scale);

        int padX = (modelW - newW) / 2;
        int padY = (modelH - newH) / 2;

        using var canvasBmp = new SKBitmap(modelW, modelH);
        using (var canvas = new SKCanvas(canvasBmp))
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
                var c = canvasBmp.GetPixel(x, y);

                tensor[0, 0, y, x] = c.Red   / 255f;
                tensor[0, 1, y, x] = c.Green / 255f;
                tensor[0, 2, y, x] = c.Blue  / 255f;
            }
        }

        return new PreprocessResult(tensor, ow, oh, modelW, modelH, scale, padX, padY);
    }
}
    );

    public PreprocessResult Preprocess(string path, int modelW, int modelH)
    {
        using var data = File.OpenRead(path);
        using var bmp = SKBitmap.Decode(data);
        return Preprocess(bmp, modelW, modelH);
    }

    public PreprocessResult Preprocess(SKBitmap bmp, int modelW, int modelH)
    {
        int ow = bmp.Width;
        int oh = bmp.Height;

        float scale = Math.Min((float)modelW / ow, (float)modelH / oh);
        int newW = (int)(ow * scale);
        int newH = (int)(oh * scale);

        int padX = (modelW - newW) / 2;
        int padY = (modelH - newH) / 2;

        using var canvasBmp = new SKBitmap(modelW, modelH);
        using (var canvas = new SKCanvas(canvasBmp))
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
                var c = canvasBmp.GetPixel(x, y);

                tensor[0, 0, y, x] = c.Red   / 255f;
                tensor[0, 1, y, x] = c.Green / 255f;
                tensor[0, 2, y, x] = c.Blue  / 255f;
            }
        }

        return new PreprocessResult(tensor, ow, oh, modelW, modelH, scale, padX, padY);
    }
}
*/
