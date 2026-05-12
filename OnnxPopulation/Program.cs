using BenchmarkDotNet.Running;

namespace InferenceBenchmarks;

internal class Program
{
   static void Main(string[] args) =>
       BenchmarkRunner.Run<InferenceBenchmarks>(args: args);
}