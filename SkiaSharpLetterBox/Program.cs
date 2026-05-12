//---------------------------------------------------------------------------------
// Copyright (c) March 2026, devMobile Software
//
// http://www.apache.org/licenses/LICENSE-2.0
//
//---------------------------------------------------------------------------------
using SkiaSharp;


namespace devMobile.SkiaSharpLetterBox
{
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

            float scale = Math.Min((float)modelW / ow, (float)modelH / oh);
            int newW = (int)(ow * scale);
            int newH = (int)(oh * scale);

            int padX = (modelW - newW) / 2;
            int padY = (modelH - newH) / 2;

            using var canvasBmp = new SKBitmap(modelW, modelH);
            using (var canvas = new SKCanvas(canvasBmp))
            {
               canvas.Clear(SKColors.Black);

               var destination = new SKRect(padX, padY, padX + newW, padY + newH);
               canvas.DrawBitmap(bmp, destination);

               using SKImage image = SKImage.FromBitmap(canvasBmp);
               {
                  // 3) Encode as JPEG and save
                  using SKData jpgData = image.Encode(SKEncodedImageFormat.Jpeg, 92);
                  using var fs = File.OpenWrite(_applicationSettings.FilePathOutput);
                  jpgData.SaveTo(fs);
               }
            }
         }
      }
   }
}
