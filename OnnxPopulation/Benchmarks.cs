using BenchmarkDotNet.Attributes;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace InferenceBenchmarks;

[SimpleJob]
[MemoryDiagnoser]
[HideColumns("Job", "Error", "StdDev", "Median", "RatioSD")]
public class InferenceBenchmarks
{
   private static readonly BenchmarkSettings Settings = BenchmarkSettings.Load();

   // shared state
   private SKBitmap _letterboxed = null!;
   private DenseTensor<float> _tensor = null!;
   private InferenceSession _session = null!;
   private int _w, _h, _planeSize;

   // CachedName
   private string _inputName = null!;

   // CachedNameValue
   private NamedOnnxValue _namedValue = null!;
   private NamedOnnxValue[] _inputArray = null!;

   // FixedBuffer
   private FixedBufferOnnxValue _fixedInput = null!;
   private FixedBufferOnnxValue[] _fixedInputs = null!;
   private string[] _fixedInNames = null!;
   private string[] _fixedOutNames = null!;
   private FixedBufferOnnxValue[] _fixedOutputs = null!;

   // IoBinding
   private OrtIoBinding _binding = null!;
   private RunOptions _runOptions = null!;

   [GlobalSetup]
   public void GlobalSetup()
   {
      _w = Settings.TargetWidth;
      _h = Settings.TargetHeight;
      _planeSize = _w * _h;

      // decode + letterbox once
      byte[] jpegBytes = File.ReadAllBytes(Settings.GetImagePath(Settings.ImageResolution));
      using var source = SKBitmap.Decode(jpegBytes);
      _letterboxed = Letterbox(source, _w, _h);

      _tensor = new DenseTensor<float>([1, 3, _h, _w]);
      _session = new InferenceSession(Settings.ModelPath, new SessionOptions());

      // CachedName
      _inputName = _session.InputMetadata.Keys.First();

      // CachedNameValue
      _namedValue = NamedOnnxValue.CreateFromTensor(_inputName, _tensor);
      _inputArray = [_namedValue];

      // FixedBuffer — pin tensor buffer once
      _fixedInput = FixedBufferOnnxValue.CreateFromTensor(_tensor);
      _fixedInputs = [_fixedInput];
      _fixedInNames = [_inputName];

      // probe run to get output shapes for pre-allocated fixed outputs
      PopulateTensor();
      using var probeOut = _session.Run(
          [NamedOnnxValue.CreateFromTensor(_inputName, _tensor)]);

      _fixedOutNames = _session.OutputMetadata.Keys.ToArray();
      _fixedOutputs = _fixedOutNames
          .Select(name =>
          {
             var probeTensor = probeOut.First(o => o.Name == name).AsTensor<float>();
             var outTensor = new DenseTensor<float>(probeTensor.Dimensions.ToArray());
             return FixedBufferOnnxValue.CreateFromTensor(outTensor);
          })
          .ToArray();

      // IoBinding — bind once
      _runOptions = new RunOptions();
      _binding = _session.CreateIoBinding();

      using var initVal = OrtValue.CreateTensorValueFromMemory(
          OrtMemoryInfo.DefaultInstance,
          //_tensor.Buffer.Span,
          _tensor.Buffer,
          [1L, 3L, _h, _w]);
      _binding.BindInput(_inputName, initVal);

      foreach (var outName in _fixedOutNames)
         _binding.BindOutputToDevice(outName, OrtMemoryInfo.DefaultInstance);
   }

   [GlobalCleanup]
   public void GlobalCleanup()
   {
      _letterboxed.Dispose();
      _session.Dispose();
      _fixedInput.Dispose();
      foreach (var fov in _fixedOutputs) fov.Dispose();
      _binding.Dispose();
      _runOptions.Dispose();
   }

   // ── baseline tensor population (not what we're benchmarking here) ─────────

   private void PopulateTensor()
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

   // ── benchmarks ────────────────────────────────────────────────────────────

   [Benchmark(Baseline = true, Description = "Baseline: LINQ name + new NamedOnnxValue[] per call")]
   public void Baseline()
   {
      PopulateTensor();
      string name = _session.InputMetadata.Keys.First();
      using var results = _session.Run(
          [NamedOnnxValue.CreateFromTensor(name, _tensor)]);
   }

   [Benchmark(Description = "Cached name: no LINQ, new NamedOnnxValue[] per call")]
   public void CachedName()
   {
      PopulateTensor();
      using var results = _session.Run(
          [NamedOnnxValue.CreateFromTensor(_inputName, _tensor)]);
   }

   [Benchmark(Description = "Cached NamedOnnxValue[]: zero wrapper alloc per call")]
   public void CachedNameValue()
   {
      PopulateTensor();
      using var results = _session.Run(_inputArray);
   }

   [Benchmark(Description = "FixedBuffer: pinned tensor — no native memcpy")]
   public void FixedBuffer()
   {
      PopulateTensor();
      _session.Run(
          _fixedInNames,
          _fixedInputs,
          _fixedOutNames,
          _fixedOutputs,
          new RunOptions()
          );
   }

   [Benchmark(Description = "IoBinding: bind once, RunWithBinding per frame")]
   public void IoBinding()
   {
      PopulateTensor();

      using var inputValue = OrtValue.CreateTensorValueFromMemory(
          OrtMemoryInfo.DefaultInstance,
          ///_tensor.Buffer.Span,
          _tensor.Buffer,
          [1L, 3L, _h, _w]);
      _binding.BindInput(_inputName, inputValue);

      _session.RunWithBinding(_runOptions, _binding);

      using var outputs = _binding.GetOutputValues();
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