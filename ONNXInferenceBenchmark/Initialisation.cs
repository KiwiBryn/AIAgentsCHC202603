using Microsoft.Extensions.Configuration;

namespace ONNXInferenceBenchmark;

public sealed class BenchmarkSettings
{
   public const string SectionName = "BenchmarkSettings";

   public int TargetWidth { get; init; } = 640;
   public int TargetHeight { get; init; } = 640;
   public string TestImagesFolder { get; init; } = "TestImages";
   public string ImageResolution { get; init; } = "640x480cls";
   public string ModelPath { get; init; } = "";

   public static BenchmarkSettings Load()
   {
      var config = new ConfigurationBuilder()
          .SetBasePath(AppContext.BaseDirectory)
          .AddJsonFile("appsettings.json", optional: false, reloadOnChange: false)
          .Build();

      return config.GetSection(SectionName).Get<BenchmarkSettings>()
             ?? throw new InvalidOperationException(
                 $"'{SectionName}' section missing in appsettings.json.");
   }

   public string GetImagePath(string resolution)
   {
      foreach (var ext in new[] { ".jpg", ".jpeg", ".png", ".bmp", ".webp" })
      {
         var candidate = Path.Combine(TestImagesFolder, resolution + ext);
         if (File.Exists(candidate)) return candidate;
      }
      throw new FileNotFoundException(
          $"No image for '{resolution}' in '{TestImagesFolder}'.");
   }
}