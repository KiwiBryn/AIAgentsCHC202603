using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Running;

namespace SkiaSharpBenchmarks;

internal class Program
{
   static void Main(string[] args)
   {
      BenchmarkRunner.Run<ImageProcessingBenchmarks>(args: args);

      //BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args, new DebugInProcessConfig());
   }
}