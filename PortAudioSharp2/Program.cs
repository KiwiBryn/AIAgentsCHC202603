using System.Runtime.InteropServices;
using System.Threading.Channels;
using PortAudioSharp;

// Usage:
//   dotnet run --list-devices
//   dotnet run --device 2
//   dotnet run --device 2 --mode keyword

PortAudio.LoadNativeLibrary();
PortAudio.Initialize();

//var args = Args.Parse(Environment.GetCommandLineArgs()[1..]);
var comandlineargs = Args.Parse(Environment.GetCommandLineArgs()[1..]);

if (comandlineargs.ListDevices)
{
   Console.WriteLine("Available input devices:");
   for (int i = 0; i < PortAudio.DeviceCount; i++)
   {
      var info = PortAudio.GetDeviceInfo(i);
      if (info.maxInputChannels > 0)
      {
         string marker = i == PortAudio.DefaultInputDevice ? " (default)" : "";
         Console.WriteLine($"  [{i}] {info.name}{marker}");
         Console.WriteLine($"       channels: {info.maxInputChannels}  " +
                           $"sample rate: {info.defaultSampleRate}Hz  " +
                           $"latency: {info.defaultLowInputLatency * 1000:F1}ms");
      }
   }
   PortAudio.Terminate();
   return;
}

using var pipeline = new AudioPipeline(comandlineargs.Mode, sampleRate: 16000, channels: 1, framesPerBuffer: 512, deviceIndex: comandlineargs.DeviceIndex);
pipeline.Start();

Console.WriteLine($"Recording in {comandlineargs.Mode} mode on device [{comandlineargs.DeviceIndex}]... Press Enter to stop.");
Console.ReadLine();

pipeline.Stop();
PortAudio.Terminate();

// ---------------------------------------------------------------------------

public enum DetectionMode { Vibration, Keyword }

public sealed record Args(DetectionMode Mode, int DeviceIndex, bool ListDevices)
{
   public static Args Parse(string[] argv)
   {
      var mode = DetectionMode.Vibration;
      int deviceIndex = -1;
      bool list = false;

      for (int i = 0; i < argv.Length; i++)
      {
         switch (argv[i].ToLower())
         {
            case "--list-devices":
               list = true;
               break;
            case "--device" when i + 1 < argv.Length:
               deviceIndex = int.Parse(argv[++i]);
               break;
            case "--mode" when i + 1 < argv.Length:
               mode = Enum.Parse<DetectionMode>(argv[++i], ignoreCase: true);
               break;
         }
      }

      return new Args(mode, deviceIndex, list);
   }
}

public sealed class AudioPipeline : IDisposable
{
   private const int VibrationCapacity = 8;
   private const int KeywordCapacity = 32;

   private readonly PortAudioSharp.Stream _stream;
   private readonly PortAudioSharp.Stream.Callback _callback;
   private readonly Channel<float[]> _channel;
   private readonly CancellationTokenSource _cts = new();
   private readonly DetectionMode _mode;
   private Task? _inferenceTask;

   public AudioPipeline( DetectionMode mode, int sampleRate = 16000, int channels = 1,
                        uint framesPerBuffer = 512, int deviceIndex = -1)
   {
      _mode = mode;

      if (deviceIndex < 0)
         deviceIndex = PortAudio.DefaultInputDevice;

      if (deviceIndex == PortAudio.NoDevice)
         throw new InvalidOperationException("No input device found.");

      var deviceInfo = PortAudio.GetDeviceInfo(deviceIndex);
      Console.WriteLine($"Using device [{deviceIndex}]: {deviceInfo.name}");

      var inputParams = new StreamParameters
      {
         device = deviceIndex,
         channelCount = channels,
         sampleFormat = SampleFormat.Float32,
         suggestedLatency = deviceInfo.defaultLowInputLatency,
         hostApiSpecificStreamInfo = IntPtr.Zero
      };

      var options = mode == DetectionMode.Vibration
          ? new BoundedChannelOptions(VibrationCapacity) { FullMode = BoundedChannelFullMode.DropOldest }
          : new BoundedChannelOptions(KeywordCapacity) { FullMode = BoundedChannelFullMode.DropWrite };

      options.SingleReader = true;
      options.SingleWriter = true;

      _channel = Channel.CreateBounded<float[]>(options);

      _callback = OnStreamCallback;

      _stream = new PortAudioSharp.Stream(
          inParams: inputParams,
          outParams: null,
          sampleRate: sampleRate,
          framesPerBuffer: framesPerBuffer,
          streamFlags: StreamFlags.NoFlag,
          callback: _callback,
          userData: IntPtr.Zero
      );
   }

   public void Start()
   {
      _stream.Start();
      _inferenceTask = Task.Run(() => InferenceLoop(_cts.Token));
   }

   public void Stop()
   {
      _stream.Stop();
      _channel.Writer.Complete();
      _cts.Cancel();
      _inferenceTask?.Wait();
   }

   private StreamCallbackResult OnStreamCallback(
       IntPtr input,
       IntPtr output,
       uint frameCount,
       ref StreamCallbackTimeInfo timeInfo,
       StreamCallbackFlags statusFlags,
       IntPtr userData)
   {
      if (input == IntPtr.Zero)
         return StreamCallbackResult.Continue;

      var frame = new float[frameCount];
      Marshal.Copy(input, frame, 0, (int)frameCount);
      _channel.Writer.TryWrite(frame);

      return StreamCallbackResult.Continue;
   }

   private async Task InferenceLoop(CancellationToken ct)
   {
      await foreach (var frame in _channel.Reader.ReadAllAsync(ct))
      {
         try { RunInference(frame); }
         catch (Exception ex) { Console.Error.WriteLine($"Inference error: {ex.Message}"); }
      }
   }

   // -- ONNX stub -----------------------------------------------------------
   // frame = float[], interleaved, normalized -1.0f..1.0f
   private void RunInference(float[] frame)
   {
      // TODO: run ONNX model
      //Console.WriteLine($"[{_mode}] Inference on {frame.Length} samples");

      foreach (var sample in frame) // print first 10 samples as a demo
      {
         if (Math.Abs(sample) > 0.03f ) Console.WriteLine($"{sample} ");
      }
   }

   public void Dispose()
   {
      _stream.Close();
      _stream.Dispose();
      _cts.Dispose();
   }
}