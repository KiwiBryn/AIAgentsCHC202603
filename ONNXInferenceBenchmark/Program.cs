using BenchmarkDotNet.Running;

namespace ONNXInferenceBenchmark
{
   public class Program
   {
      static void Main(string[] args)
      {
         BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
      }
   }  
}
