//---------------------------------------------------------------------------------
// Copyright (c) February 2026, devMobile Software
//
// http://www.apache.org/licenses/LICENSE-2.0
//
//---------------------------------------------------------------------------------
namespace devMobile.SkiaSharpLetterBox.Models;

public class ApplicationSettings
{
   public string RtspCameraUrl { get; set; } = string.Empty;

   public string UserName { get; set; } = string.Empty;

   public string Password { get; set; } = string.Empty;

   public string SavePath { get; set; } = string.Empty;

   public string FrameFileNameFormat { get; set; } = string.Empty;

   public string FilePathInput { get; set; } = string.Empty;
   public string FilePathOutput{ get; set; } = string.Empty;

   /*
   public int OrigW { get; set; }
   public int OrigH { get; set; }
   */
   public int ModelWidth { get; set; }
   public int ModelHeight { get; set; }
   /*
   public float Scale { get; set; }
   public int PadX { get; set; }
   public int PadY { get; set; }
   */
}
