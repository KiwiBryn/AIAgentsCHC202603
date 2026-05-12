using Microsoft.Extensions.Configuration;

namespace ImageSharpBenchmarks;

/// <summary>
/// Typed configuration loaded from appsettings.json → "BenchmarkSettings" section.
/// </summary>
public sealed class BenchmarkSettings
{
   public const string SectionName = "BenchmarkSettings";

   /// <summary>YOLO model input width in pixels. Default: 640.</summary>
   public int TargetWidth { get; init; } = 640;

   /// <summary>YOLO model input height in pixels. Default: 640.</summary>
   public int TargetHeight { get; init; } = 640;

   /// <summary>
   /// Absolute path to the folder containing test images.
   /// Images must be named {width}x{height} with a supported extension
   /// (.jpg, .jpeg, .png, .bmp, .webp).
   /// Example: "C:\\CameraFrames\\IPC240H"
   /// </summary>
   public string TestImagesFolder { get; init; } = "TestImages";

   // ── factory ───────────────────────────────────────────────────────────────

   /// <summary>
   /// Reads appsettings.json from the application base directory and binds
   /// the "BenchmarkSettings" section to a <see cref="BenchmarkSettings"/> instance.
   /// </summary>
   public static BenchmarkSettings Load()
   {
      var config = new ConfigurationBuilder()
          .SetBasePath(AppContext.BaseDirectory)
          .AddJsonFile("appsettings.json", optional: false, reloadOnChange: false)
          .Build();

      return config.GetSection(SectionName).Get<BenchmarkSettings>()
             ?? throw new InvalidOperationException(
                 $"'{SectionName}' section is missing or empty in appsettings.json.");
   }

   // ── helpers ───────────────────────────────────────────────────────────────

   /// <summary>
   /// Returns the path to the image for <paramref name="resolution"/> (e.g. "1920x1080"),
   /// trying extensions in order: .jpg, .jpeg, .png, .bmp, .webp.
   /// Throws <see cref="FileNotFoundException"/> with a clear message if not found.
   /// </summary>
   public string GetImagePath(string resolution)
   {
      var extensions = new[] { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

      foreach (var ext in extensions)
      {
         var candidate = Path.Combine(TestImagesFolder, resolution + ext);
         if (File.Exists(candidate))
            return candidate;
      }

      throw new FileNotFoundException(
          $"No image found for resolution '{resolution}' in '{TestImagesFolder}'. " +
          $"Add '{resolution}.jpg' to that folder, or update TestImagesFolder in appsettings.json.");
   }
}