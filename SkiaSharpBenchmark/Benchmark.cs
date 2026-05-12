using BenchmarkDotNet.Attributes;
using SkiaSharp;


namespace SkiaSharpBenchmarks;

/// <summary>
/// Benchmarks SkiaSharp JPEG decode + resize for YOLO pre-processing.
///
/// Pipeline modelled (matches the HIKVision IPC 240H event handler):
///   MPEG stream → JPEG byte[] event → Decode → Scale / Letterbox → 640×640 tensor
///
/// Configuration — edit appsettings.json (copied to output directory on build):
///   TargetWidth / TargetHeight : YOLO input size (default 640 × 640)
///   TestImagesFolder           : folder containing {width}x{height}.jpg camera frames
///
/// GlobalSetup loads the raw JPEG bytes from disk — File I/O is NOT timed.
/// Each benchmark method performs the full Decode + Resize measured per frame.
///
/// Run: dotnet run -c Release
/// </summary>
//[SimpleJob]
[SimpleJob(warmupCount: 5, iterationCount: 500)]
[MemoryDiagnoser]
[HideColumns("Job", "Error", "StdDev", "Median", "RatioSD")]
public class ImageProcessingBenchmarks
{
   // ── typed config (loaded once at class initialisation, before any benchmark runs) ──
   private static readonly BenchmarkSettings Settings = BenchmarkSettings.Load();

   // ── HIKVision IPC 240H supported resolutions ──────────────────────────────
   //[Params("2560x1440","1920x1080","1280x720","640x480","640x360")]
   [Params("2560x1440", "640x480")]
   public string Resolution { get; set; } = "1920x1080";

   // ── raw JPEG bytes — mirrors the MPEG-stream event-handler parameter ──────
   private byte[] _jpegBytes = null!;

   // Stores the output bitmap between the benchmark call and IterationCleanup
   // so GC cannot fire mid-measurement and skew timings.
   private SKBitmap? _result;

   // ── setup / teardown ──────────────────────────────────────────────────────
   /// <summary>
   /// Reads the JPEG for this resolution into a byte array — identical to
   /// what the MPEG-stream event handler passes to processing code.
   /// File I/O is NOT included in benchmark timing.
   /// </summary>
   [GlobalSetup]
   public void GlobalSetup()
   {
      _jpegBytes = File.ReadAllBytes(Settings.GetImagePath(Resolution));
   }

   [IterationCleanup]
   public void IterationCleanup()
   {
      _result?.Dispose();
      _result = null;
   }

   // ── benchmarks ────────────────────────────────────────────────────────────

   /// <summary>
   /// Decode JPEG bytes → stretch-resize to TargetWidth × TargetHeight.
   /// Fastest path; distorts aspect ratio.
   /// </summary>
   [Benchmark(Description = "SkiaSharp Decode + Scale (stretch)")]
   public void Scale()
   {
      using var source = SKBitmap.Decode(_jpegBytes);
      {
         _result = source.Resize(new SKImageInfo(Settings.TargetWidth, Settings.TargetHeight), new SKSamplingOptions());

         /*
         using SKData jpgData = _result.Encode(SKEncodedImageFormat.Jpeg, 92);
         using var fs = File.OpenWrite("Scale.jpg");
         jpgData.SaveTo(fs);
         */
      }
   }
   /// <summary>
   /// Decode JPEG bytes → letterbox to TargetWidth × TargetHeight.
   /// Uniform scale-to-fit + black padding, preserving aspect ratio.
   /// Matches OpenCV letterbox() used by YOLO Ultralytics.
   ///
   /// 
   /// Padding colour: black (0,0,0).
   /// Ultralytics default is grey — swap SKColors.Black → new SKColor(114, 114, 114).
   /// </summary>
   [Benchmark(Description = "SkiaSharp Decode + Letterbox (pad)")]
   public void Letterbox()
   {
      int tw = Settings.TargetWidth;
      int th = Settings.TargetHeight;

      using (var bmp = SKBitmap.Decode(_jpegBytes))
      {
         int ow = bmp.Width;
         int oh = bmp.Height;

         float scale = Math.Min((float)tw / ow, (float)th / oh);
         int newW = (int)(ow * scale);
         int newH = (int)(oh * scale);

         int padX = (tw - newW) / 2;
         int padY = (th - newH) / 2;

         using var canvasBmp = new SKBitmap(tw, tw);
         using (var canvas = new SKCanvas(canvasBmp))
         {
            canvas.Clear(SKColors.Black);

            var destination = new SKRect(padX, padY, padX + newW, padY + newH);

            canvas.DrawBitmap(bmp, destination);
         }

         //using SKData jpgData = canvasBmp.Encode(SKEncodedImageFormat.Jpeg, 92);
         //using var fs = File.OpenWrite("Letterbox.jpg");
         //jpgData.SaveTo(fs);

         _result = canvasBmp;
      }
   }
}