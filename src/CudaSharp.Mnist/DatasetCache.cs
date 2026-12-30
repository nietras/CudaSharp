using System;
using System.IO;
using System.Net.Http;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;

namespace CudaSharp.Mnist;

static class DatasetCache
{
    static readonly HttpClient s_client = new() { Timeout = TimeSpan.FromMinutes(15) };

    internal static async Task<string> Archive(string directory, string url, string hash)
    {
        Directory.CreateDirectory(directory);
        var path = Path.Combine(directory, Path.GetFileName(new Uri(url).AbsolutePath));
        if (File.Exists(path))
        {
            await Verify(path, hash);
        }
        else
        {
            await Download(url, path, hash);
        }
        return path;
    }

    internal static async Task Verify(string path, string expected)
    {
        using var stream = File.OpenRead(path);
        var hash = await SHA256.HashDataAsync(stream);
        if (!Convert.ToHexString(hash).Equals(expected, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"SHA-256 mismatch for '{path}'. Use a separate dataset cache or remove the invalid file.");
        }
    }

    internal static async Task Download(string url, string path, string? expectedHash)
    {
        Console.WriteLine($"[DOWNLOAD] {url}");
        var temporary = $"{path}.{Guid.NewGuid():N}.partial";
        try
        {
            using var timeout = new CancellationTokenSource(s_client.Timeout);
            using var response = await s_client.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, timeout.Token);
            response.EnsureSuccessStatusCode();
            await using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write,
                FileShare.None, 81920, FileOptions.Asynchronous))
            {
                await response.Content.CopyToAsync(stream, timeout.Token);
            }
            if (expectedHash != null)
            {
                await Verify(temporary, expectedHash);
            }
            try
            {
                File.Move(temporary, path);
            }
            catch (IOException) when (expectedHash != null && File.Exists(path))
            {
                // Another process may have published the same verified file first.
                await Verify(path, expectedHash);
            }
        }
        finally
        {
            File.Delete(temporary);
        }
    }
}
