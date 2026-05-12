//---------------------------------------------------------------------------------
// Copyright (c) March 2026, devMobile Software
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Yolo26 Shape[1, N, 4 + C]
//---------------------------------------------------------------------------------
using RabbitOM.Streaming.Net.Rtp;
using RabbitOM.Streaming.Net.Rtp.Jpeg;
using RabbitOM.Streaming.Net.Rtsp;
using RabbitOM.Streaming.Net.Rtsp.Clients;

namespace devMobile.SecurityCamera.Yolo26;

class Program
{
   private static Models.ApplicationSettings? _applicationSettings;

   private static readonly RtpPacketInspector _inspector = new DefaultRtpPacketInspector();
   private static readonly JpegFrameBuilder _frameBuilder = new JpegFrameBuilder();

   static void Main(string[] args)
   {
      Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss} SecurityCamera.Video");
#if RELEASE
      Console.WriteLine("RELEASE");
#else
      Console.WriteLine("DEBUG");
#endif

      // load the app settings into configuration
      var configuration = new ConfigurationBuilder()
           .AddJsonFile("appsettings.json", false, true)
      .AddUserSecrets<Program>()
      .Build();

      _applicationSettings = configuration.GetSection("ApplicationSettings").Get<Models.ApplicationSettings>();
      if (_applicationSettings == null)
      {
         Console.WriteLine("ApplicationSettings broken or empty");

         Console.WriteLine("Press any key to close the application");
         Console.ReadKey();

         return;
      }


      if (!Directory.Exists(_applicationSettings.SavePath))
      {
         Directory.CreateDirectory(_applicationSettings.SavePath);
      }

      _frameBuilder.MediaBuilded += _frameBuilder_MediaBuilded; ;

      using (var client = new RtspClient())
      {
         client.CommunicationStarted += (sender, e) =>
         {
            Console.ForegroundColor = ConsoleColor.White;
            Console.WriteLine("Communication started - " + DateTime.Now);
         };

         client.CommunicationStopped += (sender, e) =>
         {
            Console.ForegroundColor = ConsoleColor.White;
            Console.WriteLine("Communication stopped - " + DateTime.Now);
         };

         client.Connected += (sender, e) =>
         {
            Console.ForegroundColor = ConsoleColor.Yellow;
            Console.WriteLine("Client connected - " + client.Configuration.Uri);
         };

         client.Disconnected += (sender, e) =>
         {
            Console.ForegroundColor = ConsoleColor.Yellow;
            Console.WriteLine("Client disconnected - " + DateTime.Now);
         };

         client.Error += (sender, e) =>
         {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine("Client Error: " + (sender as RtspClient).Configuration.Uri + " " + e.Code);
         };

         client.PacketReceived += Client_PacketReceived;

         _frameBuilder.MediaBuilded += _frameBuilder_MediaBuilded; ;

         client.Configuration.Uri = _applicationSettings.RtspCameraUrl;
         client.Configuration.UserName = _applicationSettings.UserName;
         client.Configuration.Password = _applicationSettings.Password;
         client.Configuration.ReceiveTimeout = TimeSpan.FromSeconds(3);
         client.Configuration.SendTimeout = TimeSpan.FromSeconds(3);
         client.Configuration.KeepAliveType = RtspKeepAliveType.Options;
         client.Configuration.MediaFormat = RtspMediaFormat.Video;
         client.Configuration.DeliveryMode = RtspDeliveryMode.Tcp;

         // client.Configuration.DeliveryMode = RtspDeliveryMode.Multicast;
         // client.Configuration.MulticastAddress = "229.0.0.1";
         // client.Configuration.RtpPort = 55000;
         // client.Configuration.TimeToLive = 15;

         Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss.fff} Starting");
         client.StartCommunication();
         Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss.fff} Started");


         Console.CancelKeyPress += (sender, e) => Console.ForegroundColor = ConsoleColor.White;

         Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss.fff} Waiting");

         Console.WriteLine("Press any key to close the application");
         Console.ReadKey();

         client.StopCommunication(TimeSpan.FromSeconds(3));

         Console.WriteLine("Press ENTER to exit");
         Console.ReadLine();
      }
   }

   private static void Client_PacketReceived(object? sender, RtspPacketReceivedEventArgs e)
   {
      if (RtpPacket.TryParse(e.Packet.Data, out var packet))
      {
         _inspector.Inspect(packet);

         _frameBuilder.AddPacket(packet);
      }
   }


   private static void _frameBuilder_MediaBuilded(object? sender, RtpMediaBuildedEventArgs e)
   {
      Console.WriteLine($"{DateTime.UtcNow:yy-MM-dd HH:mm:ss.fff} New image received, bytes:{e.MediaElement.Buffer.Length}");

      File.WriteAllBytes(Path.Combine(_applicationSettings.SavePath, string.Format(_applicationSettings.FrameFileNameFormat, DateTime.UtcNow)), e.MediaElement.Buffer);
   }
}
