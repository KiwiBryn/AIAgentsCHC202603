//---------------------------------------------------------------------------------
// Copyright (c) March 2026, devMobile Software
//
// http://www.apache.org/licenses/LICENSE-2.0
//
//---------------------------------------------------------------------------------
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

using SkiaSharp;

Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss} Yolo26.Minimlist");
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

ApplicationSettings? _applicationSettings;

_applicationSettings = configuration.GetSection("ApplicationSettings").Get<ApplicationSettings>();
if (_applicationSettings == null)
{
   Console.WriteLine("ApplicationSettings broken or empty");

   Console.WriteLine("Press any key to close the application");
   Console.ReadKey();

   return;
}

InferenceSession _session = new(_applicationSettings.ModelPath);

int modelW = _applicationSettings.ModelWidth;
int modelH = _applicationSettings.ModelHeight;

using (var data = File.OpenRead(_applicationSettings.FilePathInput))
using (var bmp = SKBitmap.Decode(data))
{
   int ow = bmp.Width;
   int oh = bmp.Height;

   using var resized = bmp.Resize(new SKImageInfo(modelW, modelH), new SKSamplingOptions());

   // Do inferencing here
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

   var inputName = _session.InputMetadata.Keys.First();
   var inputs = new[]
   {
      NamedOnnxValue.CreateFromTensor(inputName, tensor)
   };

   using var results = _session.Run(inputs);

   var output = results.First().AsEnumerable<float>().ToArray();

   int numDetections = output.Length / (4 + 80); // adjust classes
   int numClasses = 80;

   List<Detection> detections = new();

   int stride = 4 + numClasses;

   for (int i = 0; i < numDetections; i++)
   {
      int offset = i * stride;

      float x = output[offset + 0];
      float y = output[offset + 1];
      float w = output[offset + 2];
      float h = output[offset + 3];

      int bestClass = -1;
      float bestScore = 0f;

      for (int c = 0; c < numClasses; c++)
      {
         float score = output[offset + 4 + c];
         if (score > bestScore)
         {
            bestScore = score;
            bestClass = c;
         }
      }

      if (bestScore < _applicationSettings.ConfidenceThreshold) // This should be at top of loop to save processing time
         continue;

      float xmin = x - w / 2f;
      float ymin = y - h / 2f;
      float xmax = x + w / 2f;
      float ymax = y + h / 2f;

      detections.Add(new Detection(bestClass, bestScore, Math.Clamp(xmin, 0, ow - 1), Math.Clamp(ymin, 0, oh - 1), Math.Clamp(xmax, 0, ow - 1), Math.Clamp(ymax, 0, oh - 1)
      ));
   }
}

Console.WriteLine("Press any key to close the application");
Console.ReadLine();


public sealed record Detection(
    int ClassId,
    float Score,
    float Xmin,
    float Ymin,
    float Xmax,
    float Ymax
);

public class ApplicationSettings
{
   public string RtspCameraUrl { get; set; } = string.Empty;

   public string UserName { get; set; } = string.Empty;

   public string Password { get; set; } = string.Empty;

   public string SavePath { get; set; } = string.Empty;

   public string ModelPath { get; set; } = string.Empty;

   public float ConfidenceThreshold { get; set; } = 0.5f;

   public string FilePathInput { get; set; } = string.Empty;
   public string FilePathOutput { get; set; } = string.Empty;

   /*
   public int OrigW { get; set; }
   public int OrigH { get; set; }
   */
   public int ModelWidth { get; set; }
   public int ModelHeight { get; set; }
   /*
   public float Scale { get; set; }
   public int PadX { get; set; }
   public int PadY { get; set; }
   */
}