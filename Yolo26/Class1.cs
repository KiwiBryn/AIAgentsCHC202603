using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;
using System.Reflection;
using static devMobile.Yolo.IObjectDetection;
using static System.Runtime.InteropServices.JavaScript.JSType;

namespace devMobile.Yolo
{

   public interface IObjectDetection : IDisposable
   {
      bool Initialize(byte[] onnxModelBuffer, int modelWidth, int modelHeight, int imageWidth, int imageHeight); //ExecutionProvider executionProvider);

      public enum ResizeMode
      {
         LetterBox,
         Stretch
      
      }
       void inference(byte[] imageBuffer, ResizeMode resizeMode);
   }

   public class Yolo26ObjectDetection : IObjectDetection
   {
      private InferenceSession? _session;
      private int _modelWidth = 640;
      private int _modelHeight = 640;
      private int _padX = 0 ;
      private int _padY = 0;
      private int _newW ;
      private int _newH ;

      public Yolo26ObjectDetection()
      {
      }

      public bool Initialize(byte[] onnxModelBuffer,int modelWidth, int modelHeight, int imageWidth, int imageHeight)
      {
         _modelWidth = modelWidth;
         _modelHeight = modelHeight;

         float scale = Math.Min((float)_modelWidth / imageWidth, (float)modelHeight / imageHeight);

         _newW = (int)(imageWidth * scale);
         _newH = (int)(imageHeight * scale);

         _padX = (modelWidth - _newW) / 2;
         _padY = (modelHeight - _newH) / 2;

         _session = new InferenceSession(onnxModelBuffer);

         return false;
      }

         void IObjectDetection.inference(byte[] imageBuffer, ResizeMode resizeMode)
         { 

            using (var bitmap = SKBitmap.Decode(imageBuffer))
            {
               if (bitmap.Width != _modelWidth || bitmap.Height != _modelHeight)
               {
                  using var canvasBmp = new SKBitmap(_modelWidth, _modelHeight);
                  using (var canvas = new SKCanvas(canvasBmp))
                  {
                     canvas.Clear(SKColors.Black);

                     var destination = new SKRect(_padX, _padY, _padX + _newW, _padY + _newH);

                     canvas.DrawBitmap(bitmap, destination);
                  }
            }

            //_session.Run();
         }
      }


      public void TensorLoad()
      {

      }

      public void TensorUnpack()
      {

      }

      public void Dispose()
      {
         throw new NotImplementedException();
      }
   }
}
