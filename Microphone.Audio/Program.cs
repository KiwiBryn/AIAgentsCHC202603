using System.Threading.Channels;
using Pv;

// Usage:
//   dotnet run --list-devices
//   dotnet run -- --list-devices
//   dotnet run -- --device 2
//   dotnet run --device 2
//   dotnet run --device 2 --mode keyword
//   dotnet run -- --device 2 --mode keyword


// Change var args = Args.Parse(Environment.GetCommandLineArgs()[1..]);
var commandlineargs = Args.Parse(Environment.GetCommandLineArgs()[1..]);

// Change if (args.ListDevices)
if (commandlineargs.ListDevices)
{
   Console.WriteLine("Available input devices:");
   var devices = PvRecorder.GetAvailableDevices();
   for (int i = 0; i < devices.Length; i++)
      Console.WriteLine($"  [{i}] {devices[i]}");
   return;
}

using var pipeline = new AudioPipeline(commandlineargs.Mode, frameLength: 512, deviceIndex: commandlineargs.DeviceIndex);
pipeline.Start();

Console.WriteLine($"Recording in {commandlineargs.Mode} mode on device [{commandlineargs.DeviceIndex}]... Press Enter to stop.");
Console.ReadLine();

pipeline.Stop();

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

   private readonly PvRecorder _recorder;
   private readonly Channel<short[]> _channel;
   private readonly CancellationTokenSource _cts = new();
   private readonly DetectionMode _mode;
   private Thread? _captureThread;
   private Task? _inferenceTask;
   private volatile bool _running;

   public AudioPipeline(DetectionMode mode, int frameLength = 512, int deviceIndex = -1)
   {
      _mode = mode;
      _recorder = PvRecorder.Create(frameLength: frameLength, deviceIndex: deviceIndex);
      Console.WriteLine($"Using device: {_recorder.SelectedDevice}");

      var options = mode == DetectionMode.Vibration
          ? new BoundedChannelOptions(VibrationCapacity) { FullMode = BoundedChannelFullMode.DropOldest }
          : new BoundedChannelOptions(KeywordCapacity) { FullMode = BoundedChannelFullMode.DropWrite };

      options.SingleReader = true;
      options.SingleWriter = true;

      _channel = Channel.CreateBounded<short[]>(options);
   }

   public void Start()
   {
      _running = true;
      _recorder.Start();

      _captureThread = new Thread(CaptureLoop) { IsBackground = true, Name = "AudioCapture" };
      _captureThread.Start();

      _inferenceTask = Task.Run(() => InferenceLoop(_cts.Token));
   }

   public void Stop()
   {
      _running = false;
      _recorder.Stop();
      _captureThread?.Join();

      _channel.Writer.Complete();
      _cts.Cancel();
      _inferenceTask?.Wait();
   }

   private void CaptureLoop()
   {
      while (_running)
      {
         short[] frame = _recorder.Read();
         _channel.Writer.TryWrite(frame);
      }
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
   // frame = short[], 16-bit PCM, 16kHz mono
   // Convert to float via: float[] f = Array.ConvertAll(frame, s => s / 32768f);
   private void RunInference(short[] frame)
   {
      // TODO: run ONNX model
      //Console.Write($"[{_mode}] Inference on {frame.Length} samples");
      foreach (var sample in frame)
      {
         if ( Math.Abs( sample ) > 100.0)
         {             
            Console.Write($"{sample} ");
            break;
         }
      }
   }

   public void Dispose()
   {
      _cts.Dispose();
      _recorder.Dispose();
   }
}