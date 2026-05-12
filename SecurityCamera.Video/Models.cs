//---------------------------------------------------------------------------------
// Copyright (c) February 2026, devMobile Software
//
// http://www.apache.org/licenses/LICENSE-2.0
//
//---------------------------------------------------------------------------------
namespace SecurityCameraRTSPClientRabbitOM.Models;

public class ApplicationSettings
{
   public string RtspCameraUrl { get; set; } = string.Empty;

   public string UserName { get; set; } = string.Empty;

   public string Password { get; set; } = string.Empty;

   public string SavePath { get; set; } = string.Empty;

   public string FrameFileNameFormat { get; set; } = string.Empty;
}
