using BenchmarkDotNet.Attributes;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace ONNXInferenceBenchmark;

/// <summary>
/// End-to-end benchmark: raw JPEG bytes → decode → letterbox → tensor → inference.
/// Reflects the complete per-frame cost in production.
///
/// Fixed pipeline:
///   Decode        — SKBitmap.Decode(byte[])
///   Letterbox     — pad to 640×640 with Mitchell resampling (Rgb888x)
///   Tensor fill   — BufferSpan split: 3× sequential flat loops (R-plane, G-plane, B-plane)
///   Inference     — FixedBufferOnnxValue: tensor pinned once, no native memcpy per call
///
/// Run: dotnet run -c Release --filter *EndToEnd*
/// </summary>
[SimpleJob]
[MemoryDiagnoser]
[HideColumns("Job", "Error", "StdDev", "Median", "RatioSD")]
public class EndToEndBenchmark
{
   private static readonly BenchmarkSettings Settings = BenchmarkSettings.Load();

   // raw bytes loaded once — decode happens inside benchmark
   private byte[] _jpegBytes = null!;

   // inference
   private InferenceSession _session = null!;
   private DenseTensor<float> _tensor = null!;
   private FixedBufferOnnxValue _fixedInput = null!;
   private FixedBufferOnnxValue[] _fixedInputs = null!;
   private string[] _fixedInNames = null!;
   private string[] _fixedOutNames = null!;
   private FixedBufferOnnxValue[] _fixedOutputs = null!;

   private int _w, _h, _planeSize;

   private static readonly SKSamplingOptions Sampler =
       new SKSamplingOptions(SKCubicResampler.Mitchell);

   [GlobalSetup]
   public void GlobalSetup()
   {
      _w = Settings.TargetWidth;
      _h = Settings.TargetHeight;
      _planeSize = _w * _h;

      // raw JPEG bytes — decode is part of the benchmark
      _jpegBytes = File.ReadAllBytes(Settings.GetImagePath(Settings.ImageResolution));

      // tensor allocated once; buffer pinned once via FixedBufferOnnxValue
      _tensor = new DenseTensor<float>([1, 3, _h, _w]);
      _fixedInput = FixedBufferOnnxValue.CreateFromTensor(_tensor);

      //_session = new InferenceSession(Settings.ModelPath, new SessionOptions());
      _session = new InferenceSession(Settings.ModelPath);
      _fixedInNames = [_session.InputMetadata.Keys.First()];
      _fixedInputs = [_fixedInput];

      // probe run to determine output shapes for pre-allocated fixed outputs
      using var source = SKBitmap.Decode(_jpegBytes);
      using var letterbox = Letterbox(source, _w, _h);
      FillTensor(letterbox);

      using var probe = _session.Run(
          [NamedOnnxValue.CreateFromTensor(_fixedInNames[0], _tensor)]);

      _fixedOutNames = _session.OutputMetadata.Keys.ToArray();
      _fixedOutputs = _fixedOutNames
          .Select(name =>
          {
             var t = probe.First(o => o.Name == name).AsTensor<float>();
             return FixedBufferOnnxValue.CreateFromTensor(
                   new DenseTensor<float>(t.Dimensions.ToArray()));
          })
          .ToArray();
   }

   [GlobalCleanup]
   public void GlobalCleanup()
   {
      _session.Dispose();
      _fixedInput.Dispose();
      foreach (var f in _fixedOutputs) f.Dispose();
   }

   [Benchmark]
   public void EndToEnd()
   {
      // ── 1. decode ─────────────────────────────────────────────────────────
      using SKBitmap source = SKBitmap.Decode(_jpegBytes);

      // ── 2. letterbox (pad) ────────────────────────────────────────────────
      using SKBitmap letterboxed = Letterbox(source, _w, _h);

      // ── 3. tensor fill — BufferSpan split: 3× sequential flat loops ───────
      FillTensor(letterboxed);

      // ── 4. inference — FixedBufferOnnxValue (pinned, no memcpy) ───────────
      _session.Run(
                    _fixedInNames,
          _fixedInputs,
          _fixedOutNames,
          _fixedOutputs);
   }

   // ── helpers ───────────────────────────────────────────────────────────────

   private void FillTensor(SKBitmap bmp)
   {
      Span<float> buf = _tensor.Buffer.Span;
      Span<float> rPlane = buf.Slice(0, _planeSize);
      Span<float> gPlane = buf.Slice(_planeSize, _planeSize);
      Span<float> bPlane = buf.Slice(_planeSize * 2, _planeSize);

      SKColor[] pixels = bmp.Pixels;         // one SKColor[] copy per frame
      const float scaler = 1 / 255f;

      for (int i = 0; i < _planeSize; i++) rPlane[i] = pixels[i].Red * scaler;
      for (int i = 0; i < _planeSize; i++) gPlane[i] = pixels[i].Green * scaler;
      for (int i = 0; i < _planeSize; i++) bPlane[i] = pixels[i].Blue * scaler;
   }

   private static SKBitmap Letterbox(SKBitmap source, int targetW, int targetH)
   {
      float scale = Math.Min((float)targetW / source.Width, (float)targetH / source.Height);
      float scaledW = source.Width * scale;
      float scaledH = source.Height * scale;
      float offsetX = (targetW - scaledW) / 2f;
      float offsetY = (targetH - scaledH) / 2f;

      var dest = new SKBitmap(targetW, targetH, SKColorType.Rgb888x, SKAlphaType.Opaque);
      using var canvas = new SKCanvas(dest);
      using var image = SKImage.FromBitmap(source);
      canvas.Clear(SKColors.Black);
      canvas.DrawImage(image,
          new SKRect(offsetX, offsetY, offsetX + scaledW, offsetY + scaledH),
          Sampler);
      canvas.Flush();
      return dest;
   }
}

