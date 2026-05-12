using devMobile.Azure.DapperTransient;
using devMobile.Dapper;
using Microsoft.Extensions.Caching.Hybrid;
using System.Data;
using ZiggyCreatures.Caching.Fusion;


namespace ProductAPI
{
   public class ProductRepository(IDapperContext dapperContext, HybridCache hybridCache, FusionCache fusionCache) : IProductRepository
   {
      public async Task<Model.V1.ProductDtoV1?> ByIDAsync0(Guid id)
      {
         return await hybridCache.GetOrCreateAsync(string.Format(CacheKeyFormatters.Product, id), async entry =>
         {
            using (var db = dapperContext.ConnectionReadCreate())
            {
               return await db.QuerySingleOrDefaultWithRetryAsync<Model.V1.ProductDtoV1>(sql: "[Product].[ByUIDV1]", new { id }, commandType: CommandType.StoredProcedure);
            }
         });
      }

      public async Task<Model.V1.ProductDtoV1?> ByIDAsync1(Guid id)
      {
         return await hybridCache.GetOrCreateAsync(string.Format(CacheKeyFormatters.Product, id), async entry =>
         {
            // Not certain if this is a good idea, but it is to demonstrate the new Using declaration syntax in C# 8.0
            using var db = dapperContext.ConnectionReadCreate();
            return await db.QuerySingleOrDefaultWithRetryAsync<Model.V1.ProductDtoV1>(sql: "[Product].[ByUIDV1]", new { id }, commandType: CommandType.StoredProcedure);
         });
      }

      public async Task<Model.V1.ProductDtoV1?> ByIDAsync2(Guid id)
      {
         List<string> tags = [string.Format(CacheTagFormatters.ProductID, id)];

         return await hybridCache.GetOrCreateAsync(string.Format(CacheKeyFormatters.Product, id), async entry =>
         {
            using (var db = dapperContext.ConnectionReadCreate())
            {
               var product = await db.QuerySingleOrDefaultWithRetryAsync<Model.V1.ProductDtoV1>(sql: "[Product].[ByUIDV1]", new { id }, commandType: CommandType.StoredProcedure);
               if (product is not null)
               {
                  tags.Add(string.Format(CacheTagFormatters.ProductSku, product.Sku));
               }

               return product;
            }
         }, tags: tags);
      }

      public async Task<Model.V1.ProductDtoV1?> ByIDAsync3(Guid id)
      {
         List<string> tags = [string.Format(CacheTagFormatters.ProductID, id)];

         return null;

         /*
         return await hybridCache.GetOrCreateAsync(string.Format(CacheKeyFormatters.Product, id), async entry =>
         {
            using (var db = dapperContext.ConnectionReadCreate())
            {
               var product = await db.QuerySingleOrDefaultWithRetryAsync<Model.V1.ProductDtoV1>(sql: "[Product].[ByUIDV1]", new { id }, commandType: CommandType.StoredProcedure);
               if (product is not null)
               {
                  tags.Add(string.Format(CacheTagFormatters.ProductSku, product.Sku));
               }

               return product;
            }
         }, tags: tags);
         */
      }


      public async Task<Model.V1.ProductDtoV1?> ByIDAsync4(Guid id)
      {
         return null;
      }

   }





   public interface IProductRepository
   {
      public Task<Model.V1.ProductDtoV1?> ByIDAsync0(Guid id);

      public Task<Model.V1.ProductDtoV1?> ByIDAsync1(Guid id);

      public Task<Model.V1.ProductDtoV1?> ByIDAsyncFail(long userID, Guid id);

      public Task<Model.V1.ProductDtoV1?> ByIDAsync3(long userID, Guid id);

      public Task<Model.V1.ProductDtoV1?> ByIDAsync4(Guid id);
   }
}




internal static class CacheKeyFormatters
{
   public const string Product = "Product:{0}";
}

internal static class CacheTagFormatters
{
   public const string ProductSku = "Product:{0}";
   public const string ProductID = "Product:{0}";
   public const string UserID = "userID:{0}";
}

namespace Model
{
   public class V1
   {
      public class ProductDtoV1
      {
         public Guid UID { get; set; }
         public string Name { get; set; }
         public string Sku { get; set; }
         public decimal Price { get; set; }
      }
   }
}


