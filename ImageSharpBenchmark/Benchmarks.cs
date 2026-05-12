using BenchmarkDotNet.Attributes;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using SixLabors.ImageSharp.Processing.Processors.Transforms;


namespace ImageSharpBenchmarks;

/// <summary>
/// Benchmarks SixLabors.ImageSharp JPEG decode + resize for YOLO pre-processing.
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

   // Stores the output image between the benchmark call and IterationCleanup
   // so GC cannot fire mid-measurement and skew timings.
   private Image<Rgb24>? _result;

   // ── resampler ─────────────────────────────────────────────────────────────
   // Bicubic — good quality/speed balance (ImageSharp default).
   // Swap to compare:
   //   High quality  : KnownResamplers.Lanczos3
   //   Fast bilinear : KnownResamplers.Triangle
   //   Nearest       : KnownResamplers.NearestNeighbor
   private static readonly IResampler Sampler = KnownResamplers.Bicubic;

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
   /// Mutates the decoded image in-place — no extra allocation for the output buffer.
   /// </summary>
   [Benchmark(Description = "ImageSharp Decode + Scale (stretch)")]
   public void Scale()
   {
      // AsSpan() avoids allocating a MemoryStream wrapper.
      var source = Image.Load<Rgb24>(_jpegBytes.AsSpan());
      source.Mutate(ctx => ctx.Resize(new ResizeOptions
      {
         Size = new Size(Settings.TargetWidth, Settings.TargetHeight),
         Mode = ResizeMode.Stretch,
         //Sampler = Sampler,
      }));
      _result = source;
   }

   /// <summary>
   /// Decode JPEG bytes → letterbox to TargetWidth × TargetHeight.
   /// Uniform scale-to-fit + black padding, preserving aspect ratio.
   /// Matches OpenCV letterbox() used by YOLO Ultralytics.
   /// Mutates the decoded image in-place — no extra allocation for the output buffer.
   ///
   /// Padding colour: black (0,0,0).
   /// Ultralytics default is grey — swap Color.Black → Color.FromRgb(114, 114, 114).
   /// </summary>
   [Benchmark(Description = "ImageSharp Decode + Letterbox (pad)")]
   public void Letterbox()
   {
      var source = Image.Load<Rgb24>(_jpegBytes.AsSpan());
      source.Mutate(ctx => ctx.Resize(new ResizeOptions
      {
         Size = new Size(Settings.TargetWidth, Settings.TargetHeight),
         Mode = ResizeMode.Pad,
         PadColor = Color.Black,                          // ← padding colour
         Sampler = Sampler,
      }));
      _result = source;
   }
}