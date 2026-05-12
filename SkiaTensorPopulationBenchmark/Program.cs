using BenchmarkDotNet.Running;

namespace TensorPopulationBenchmarks;

internal class Program
{
   static void Main(string[] args) =>
       BenchmarkRunner.Run<TensorPopulationBenchmarks>(args: args);
}