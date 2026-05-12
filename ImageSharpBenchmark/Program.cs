using BenchmarkDotNet.Running;

namespace ImageSharpBenchmarks;

internal class Program
{
   static void Main(string[] args)
   {
      BenchmarkRunner.Run<ImageProcessingBenchmarks>(args: args);
   }
}