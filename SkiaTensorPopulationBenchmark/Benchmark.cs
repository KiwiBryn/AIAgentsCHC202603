using BenchmarkDotNet.Attributes;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace TensorPopulationBenchmarks;

/// <summary>
/// Compares implementations for populating a CHW DenseTensor&lt;float&gt; from a
/// letterboxed SKBitmap — the pre-processing step between image capture and YOLO inference.
///
/// All benchmarks receive the same pre-letterboxed 640×640 SKBitmap; the decode
/// and letterbox steps are performed once in GlobalSetup and are NOT timed.
///
/// Implementations (slowest → fastest expected):
///   Baseline        — original nested loop, [0,c,y,x] indexer, / 255f
///   ConstScaler     — multiply by const 1/255f instead of dividing
///   RowOffset       — hoist y*width out of the inner loop
///   SplitLoops      — 3 separate nested loops, one per channel (cache-friendlier writes)
///   BufferSpan      — flat Span over tensor buffer, single interleaved loop
///   BufferSpanSplit — flat Span split into 3 channel slices, 3 sequential loops
///   UnsafeGetPixels — raw byte* via GetPixels(), zero SKColor[] allocation
///
/// Run: dotnet run -c Release
/// </summary>
[SimpleJob]
[MemoryDiagnoser]
[HideColumns("Job", "Error", "StdDev", "Median", "RatioSD")]
public class TensorPopulationBenchmarks
{
   // ── config ────────────────────────────────────────────────────────────────
   private static readonly BenchmarkSettings Settings = BenchmarkSettings.Load();

   // ── source resolution to letterbox from ──────────────────────────────────
   //[Params("2560x1440","1920x1080","1280x720","640x480","640x360")]
   //[Params("2560x1440","640x480")]
   [Params("640x480")]
   public string Resolution { get; set; } = "1920x1080";

   // ── pre-processed inputs (set up once, not timed) ─────────────────────────
   private SKBitmap _letterboxed = null!;
   private DenseTensor<float> _tensor = null!;

   private int _w;   // Settings.TargetWidth  — cached to avoid repeated property access
   private int _h;   // Settings.TargetHeight

   // ── setup / teardown ──────────────────────────────────────────────────────

   [GlobalSetup]
   public void GlobalSetup()
   {
      _w = Settings.TargetWidth;
      _h = Settings.TargetHeight;

      // Decode source JPEG and letterbox to target size — NOT timed
      byte[] jpegBytes = File.ReadAllBytes(Settings.GetImagePath(Resolution));
      using var source = SKBitmap.Decode(jpegBytes);
      _letterboxed = Letterbox(source, _w, _h);

      // Pre-allocate tensor — all benchmarks overwrite every element, so
      // reusing the same allocation gives a fair comparison of write patterns
      _tensor = new DenseTensor<float>([1, 3, _h, _w]);
   }

   [GlobalCleanup]
   public void GlobalCleanup()
   {
      _letterboxed.Dispose();
   }


   /// <summary>
   /// Original nested loop: multi-dimensional [0,c,y,x] indexer, divide by 255f.
   /// Baseline to measure all other implementations against.
   /// </summary>
   [Benchmark(Baseline = true, Description = "Baseline: indexer + / 255f")]
   public void Baseline()
   {
      SKColor[] pixels = _letterboxed.Pixels;
      for (int y = 0; y < _h; y++)
         for (int x = 0; x < _w; x++)
         {
            SKColor px = pixels[y * _w + x];
            _tensor[0, 0, y, x] = px.Red / 255f;
            _tensor[0, 1, y, x] = px.Green / 255f;
            _tensor[0, 2, y, x] = px.Blue / 255f;
         }
   }

   /// <summary>
   /// Replace / 255f with * (1/255f). The JIT already does this for literal
   /// constants, but a named const makes the intent explicit and guarantees it.
   /// </summary>
   [Benchmark(Description = "Const scaler: * (1/255f)")]
   public void ConstScaler()
   {
      SKColor[] pixels = _letterboxed.Pixels;
      const float scaler = 1 / 255f;
      for (int y = 0; y < _h; y++)
         for (int x = 0; x < _w; x++)
         {
            SKColor px = pixels[y * _w + x];
            _tensor[0, 0, y, x] = px.Red * scaler;
            _tensor[0, 1, y, x] = px.Green * scaler;
            _tensor[0, 2, y, x] = px.Blue * scaler;
         }
   }

   /// <summary>
   /// Hoist the y*width multiply out of the inner loop so it runs once per row
   /// instead of once per pixel.
   /// </summary>
   [Benchmark(Description = "Row offset: hoist y*width")]
   public void RowOffset()
   {
      SKColor[] pixels = _letterboxed.Pixels;
      const float scaler = 1 / 255f;
      for (int y = 0; y < _h; y++)
      {
         int rowOffset = y * _w;
         for (int x = 0; x < _w; x++)
         {
            SKColor px = pixels[rowOffset + x];
            _tensor[0, 0, y, x] = px.Red * scaler;
            _tensor[0, 1, y, x] = px.Green * scaler;
            _tensor[0, 2, y, x] = px.Blue * scaler;
         }
      }
   }


   /// <summary>
   /// Direct byte* access via SKBitmap.GetPixels() — the key difference from
   /// every other benchmark here is that there is NO SKColor[] allocation.
   /// SKBitmap.Pixels copies the entire pixel buffer to a managed array (~1.6 MB);
   /// GetPixels() returns a pointer to the bitmap's existing native buffer.
   ///
   /// Pixel layout: Rgb888x → byte[0]=R  byte[1]=G  byte[2]=B  byte[3]=pad
   /// Stride (RowBytes) may exceed width*4 due to row-alignment padding.
   ///
   /// Requires /AllowUnsafeBlocks in the for projects.
   /// </summary>
   [Benchmark(Description = "Unsafe GetPixels: raw byte* no SKColor[] alloc")]
   public unsafe void UnsafeGetPixels()
   {
      const float scaler = 1 / 255f;

      IntPtr pixPtr = _letterboxed.GetPixels();
      byte* pixels = (byte*)pixPtr.ToPointer();
      int stride = _letterboxed.RowBytes;      // bytes per row (may include padding)

      for (int y = 0; y < _h; y++)
      {
         byte* row = pixels + y * stride;
         for (int x = 0; x < _w; x++)
         {
            byte* px = row + x * 4;             // Rgb888x: R, G, B, pad
            _tensor[0, 0, y, x] = px[0] * scaler;   // R
            _tensor[0, 1, y, x] = px[1] * scaler;   // G
            _tensor[0, 2, y, x] = px[2] * scaler;   // B
         }
      }
   }


   /// <summary>
   /// Three separate nested loops, one per channel.
   /// Each loop writes one contiguous 1.6 MB plane end-to-end, which is the
   /// ideal sequential pattern for CPU write-combining and hardware prefetch.
   /// The pixel array (~1.6 MB) stays warm in L3 cache between the three passes.
   /// </summary>
   [Benchmark(Description = "Split loops: 3× nested R/G/B")]
   public void SplitLoops()
   {
      SKColor[] pixels = _letterboxed.Pixels;
      const float scaler = 1 / 255f;

      for (int y = 0; y < _h; y++)
      {
         int rowOffset = y * _w;
         for (int x = 0; x < _w; x++)
            _tensor[0, 0, y, x] = pixels[rowOffset + x].Red * scaler;
      }
      for (int y = 0; y < _h; y++)
      {
         int rowOffset = y * _w;
         for (int x = 0; x < _w; x++)
            _tensor[0, 1, y, x] = pixels[rowOffset + x].Green * scaler;
      }
      for (int y = 0; y < _h; y++)
      {
         int rowOffset = y * _w;
         for (int x = 0; x < _w; x++)
            _tensor[0, 2, y, x] = pixels[rowOffset + x].Blue * scaler;
      }
   }


   /// <summary>
   /// Bypass the multi-dimensional [0,c,y,x] indexer entirely by taking a flat
   /// Span<> over the tensor's backing buffer.
   /// Channel planes are at offsets 0, planeSize, and 2*planeSize.
   /// Single loop reads each pixel once; writes to all three planes interleaved.
   /// </summary>
   [Benchmark(Description = "Buffer span: flat index, interleaved")]
   public void BufferSpan()
   {
      SKColor[] pixels = _letterboxed.Pixels;
      const float scaler = 1 / 255f;
      int planeSize = _w * _h;
      Span<float> buf = _tensor.Buffer.Span;

      for (int i = 0; i < planeSize; i++)
      {
         SKColor px = pixels[i];
         buf[i] = px.Red * scaler;
         buf[planeSize + i] = px.Green * scaler;
         buf[2 * planeSize + i] = px.Blue * scaler;
      }
   }


   /// <summary>
   /// Slice the flat buffer into three non-overlapping channel spans once, then
   /// run three separate sequential loops.
   /// Combines the benefits of span (no indexer overhead, JIT can auto-vectorise)
   /// with split loops (each pass writes one contiguous plane sequentially).
   /// The JIT can also eliminate per-element bounds checks after the slice.
   /// </summary>
   [Benchmark(Description = "Buffer span split: 3× sequential flat loops")]
   public void BufferSpanSplit()
   {
      SKColor[] pixels = _letterboxed.Pixels;
      const float scaler = 1 / 255f;
      int planeSize = _w * _h;
      Span<float> buf = _tensor.Buffer.Span;

      Span<float> rPlane = buf.Slice(0, planeSize);
      Span<float> gPlane = buf.Slice(planeSize, planeSize);
      Span<float> bPlane = buf.Slice(2 * planeSize, planeSize);

      for (int i = 0; i < planeSize; i++) rPlane[i] = pixels[i].Red * scaler;
      for (int i = 0; i < planeSize; i++) gPlane[i] = pixels[i].Green * scaler;
      for (int i = 0; i < planeSize; i++) bPlane[i] = pixels[i].Blue * scaler;
   }

   // ── letterbox helper ──────────────────────────────────────────────────────
   private static readonly SKSamplingOptions Sampler =
       new SKSamplingOptions(SKCubicResampler.Mitchell);

   private static SKBitmap Letterbox(SKBitmap source, int targetW, int targetH)
   {
      float scale = Math.Min((float)targetW / source.Width, (float)targetH / source.Height);
      float scaledW = source.Width * scale;
      float scaledH = source.Height * scale;
      float offsetX = (targetW - scaledW) / 2f;
      float offsetY = (targetH - scaledH) / 2f;

      // Rgb888x: bytes are R, G, B, pad — matches the unsafe benchmark's byte-index
      // assumptions.  SKColor.Red/Green/Blue in the other benchmarks abstracts the
      // layout, so they are unaffected by this choice.
      var dest = new SKBitmap(targetW, targetH, SKColorType.Rgb888x, SKAlphaType.Opaque);
      using var canvas = new SKCanvas(dest);
      using var image = SKImage.FromBitmap(source);
      canvas.Clear(SKColors.Black);
      canvas.DrawImage(image, new SKRect(offsetX, offsetY, offsetX + scaledW, offsetY + scaledH), Sampler);
      canvas.Flush();
      return dest;
   }
}