using System.Buffers.Binary;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2RlBridge;

public sealed class TopCandidate
{
    [JsonPropertyName("index")] public int Index { get; set; }
    [JsonPropertyName("label")] public string Label { get; set; } = "";
    [JsonPropertyName("prob")] public float Prob { get; set; }
}

public sealed class AdviceResponse
{
    [JsonPropertyName("action")] public int Action { get; set; } = -1;
    [JsonPropertyName("top")] public List<TopCandidate> Top { get; set; } = new();
    [JsonPropertyName("model")] public string Model { get; set; } = "Unified-128x4";
    [JsonPropertyName("guard")] public string? Guard { get; set; }
    [JsonPropertyName("latency_ms")] public float LatencyMs { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
}

/// <summary>Non-blocking background TCP client for the local Python Unified-128x4 server.</summary>
public sealed class LiveClient : IDisposable
{
    readonly string _host;
    readonly int _port;
    readonly object _lock = new();
    readonly AutoResetEvent _wake = new(false);
    readonly Thread _worker;

    volatile bool _disposed;
    volatile bool _connected;
    string _lastError = "等待连接本地推理服务...";

    long _pendingSeq;
    byte[]? _pendingFrame;
    string _pendingKey = "";

    long _resultSeq;
    string _resultKey = "";
    AdviceResponse? _latestAdvice;

    public bool IsConnected => _connected;
    public string StatusNote { get { lock (_lock) return _lastError; } }

    public LiveClient(string host = "127.0.0.1", int port = 18528)
    {
        _host = host;
        _port = port;
        _worker = new Thread(WorkerLoop) { IsBackground = true, Name = "Sts2RlBridgeClient" };
        _worker.Start();
    }

    /// <summary>Queue the latest Format-28 frame (coalesces older unserved frames).</summary>
    public long Submit(string stateKey, byte[] frameBytes)
    {
        long seq;
        lock (_lock)
        {
            seq = ++_pendingSeq;
            _pendingFrame = frameBytes;
            _pendingKey = stateKey;
        }
        _wake.Set();
        return seq;
    }

    public bool TryGetLatest(string expectedKey, out AdviceResponse? advice, out long seq)
    {
        lock (_lock)
        {
            if (_latestAdvice != null && _resultKey == expectedKey)
            {
                advice = _latestAdvice;
                seq = _resultSeq;
                return true;
            }
            advice = null;
            seq = _resultSeq;
            return false;
        }
    }

    public void ClearLatest()
    {
        lock (_lock)
        {
            _latestAdvice = null;
            _resultKey = "";
        }
    }

    void WorkerLoop()
    {
        TcpClient? tcp = null;
        NetworkStream? stream = null;
        while (!_disposed)
        {
            byte[]? frame = null;
            long seq = 0;
            string key = "";
            lock (_lock)
            {
                if (_pendingFrame != null)
                {
                    frame = _pendingFrame;
                    seq = _pendingSeq;
                    key = _pendingKey;
                    _pendingFrame = null;
                }
            }

            if (frame == null)
            {
                // Periodically probe connection status even while idle
                if (tcp == null || !tcp.Connected)
                {
                    TryConnect(ref tcp, ref stream);
                }
                _wake.WaitOne(750);
                continue;
            }

            try
            {
                if (tcp == null || stream == null || !tcp.Connected)
                {
                    if (!TryConnect(ref tcp, ref stream))
                    {
                        Thread.Sleep(500);
                        continue;
                    }
                }

                WritePacket(stream!, frame);
                byte[] replyBytes = ReadPacket(stream!);
                var resp = JsonSerializer.Deserialize<AdviceResponse>(replyBytes);
                if (resp != null)
                {
                    lock (_lock)
                    {
                        _latestAdvice = resp;
                        _resultSeq = seq;
                        _resultKey = key;
                        _lastError = resp.Error ?? "";
                    }
                }
            }
            catch (Exception ex)
            {
                _connected = false;
                lock (_lock) _lastError = "服务断开: " + ex.Message;
                CloseTcp(ref tcp, ref stream);
                Thread.Sleep(400);
            }
        }
        CloseTcp(ref tcp, ref stream);
    }

    bool TryConnect(ref TcpClient? tcp, ref NetworkStream? stream)
    {
        CloseTcp(ref tcp, ref stream);
        try
        {
            var c = new TcpClient { NoDelay = true, SendTimeout = 5000, ReceiveTimeout = 10000 };
            var ar = c.BeginConnect(_host, _port, null, null);
            if (!ar.AsyncWaitHandle.WaitOne(800))
            {
                c.Close();
                _connected = false;
                lock (_lock) _lastError = $"等待 Python 服务 ({_host}:{_port})";
                return false;
            }
            c.EndConnect(ar);
            tcp = c;
            stream = c.GetStream();
            _connected = true;
            lock (_lock) _lastError = "";
            return true;
        }
        catch
        {
            _connected = false;
            lock (_lock) _lastError = $"未连接到 {_host}:{_port}";
            return false;
        }
    }

    static void CloseTcp(ref TcpClient? tcp, ref NetworkStream? stream)
    {
        try { stream?.Dispose(); } catch { }
        try { tcp?.Close(); } catch { }
        stream = null;
        tcp = null;
    }

    static void WritePacket(NetworkStream stream, byte[] payload)
    {
        Span<byte> lenBuf = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(lenBuf, payload.Length);
        stream.Write(lenBuf);
        stream.Write(payload, 0, payload.Length);
        stream.Flush();
    }

    static byte[] ReadPacket(NetworkStream stream)
    {
        byte[] head = ReadExact(stream, 4);
        int len = BinaryPrimitives.ReadInt32LittleEndian(head);
        if (len <= 0 || len > 16 * 1024 * 1024)
            throw new IOException($"Invalid reply length: {len}");
        return ReadExact(stream, len);
    }

    static byte[] ReadExact(NetworkStream stream, int n)
    {
        var buf = new byte[n];
        int got = 0;
        while (got < n)
        {
            int k = stream.Read(buf, got, n - got);
            if (k <= 0) throw new IOException("Server closed connection");
            got += k;
        }
        return buf;
    }

    public void Dispose()
    {
        _disposed = true;
        _wake.Set();
    }
}
