// AzureCostAnalyzer.cs — intentionally "costy" Azure patterns to trigger your bot.
using System;
using System.Threading.Tasks;
using Microsoft.Azure.Cosmos;
using Azure.Storage.Blobs;

public static class AzureCostAnalyzer
{
    public static async Task Run()
    {
        // Per-call client creation (anti-pattern)
        var cosmos = new CosmosClient("AccountEndpoint=https://fake.documents.azure.com;AccountKey=fake;");
        var db = cosmos.GetDatabase("appdb");
        var cont = db.GetContainer("users");

        // Cross-partition full scan (anti-pattern)
        var q = new QueryDefinition("SELECT * FROM c");
        var it = cont.GetItemQueryIterator<dynamic>(q);
        while (it.HasMoreResults)
        {
            var page = await it.ReadNextAsync();
            Console.WriteLine($"Fetched {page.Count} items");
        }

        // Many tiny blob uploads (anti-pattern)
        var blobSvc = new BlobServiceClient("UseDevelopmentStorage=true");
        var container = blobSvc.GetBlobContainerClient("demo-" + Guid.NewGuid());
        await container.CreateIfNotExistsAsync();
        for (int i = 0; i < 5; i++)
        {
            await container.GetBlobClient($"file{i}.txt")
                .UploadAsync(BinaryData.FromString("hello"), overwrite: true);
        }
    }
}
// PR update test: Thu Oct 16 15:17:17 UTC 2025 — tweak log text
