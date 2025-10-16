using System;

namespace CostBotDemo
{
    public class QueueProcessor
    {
        public static void Run()
        {
            // ❌ Costy settings on purpose
            string sku = "Premium_P3";   // high-tier
            int replicas = 5;            // many replicas
            int retentionDays = 365;     // long retention

            Console.WriteLine($"Using {sku} with {replicas} replicas for {retentionDays} days.");
        }
    }
}
