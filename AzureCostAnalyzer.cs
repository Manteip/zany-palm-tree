// AzureCostAnalyzer.cs
// Purpose: trigger PR Cost Review bot by including Azure SDK cost patterns.

using System;
using System.Threading.Tasks;
using Microsoft.Azure.Cosmos;
using Azure.Storage.Blobs;

public class AzureCostAnalyzer
{
    public static async Task Run()
    {
        // Anti-pattern 1: new client per call
        var cosmos = new CosmosClient("AccountEndpoint=https://fake.documents.azure.com;AccountKey=fake;");
        var db = cosmos.GetDatabase("appdb");
        var cont = db.GetContainer("users");

        // Expensive full query across partitions
        var query = new QueryDefinition("SELECT * FROM c");
        var iterator = cont.GetItemQueryIterator<dynamic>(query);
        while (iterator.HasMoreResults)
        {
            var response = await iterator.ReadNextAsync();
            Console.WriteLine($"Fetched {response.Count} items");
        }

        // Anti-pattern 2: uploading many small blobs in a loop
        var blobService = new BlobServiceClient("UseDevelopmentStorage=true");
        var container = blobService.GetBlobContainerClient("demo-" + Guid.NewGuid());
        await container.CreateIfNotExistsAsync();

        for (int i = 0; i < 5; i++)
        {
            var blob = container.GetBlobClient($"file{i}.txt");
            await blob.UploadAsync(BinaryData.FromString("Hello"), overwrite: true);
            Console.WriteLine($"Uploaded blob {i}");
        }

        Console.WriteLine("Completed run.");
    }
}
