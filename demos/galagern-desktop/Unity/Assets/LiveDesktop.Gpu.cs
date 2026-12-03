using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Rendering;

public sealed partial class LiveDesktop
{
    private const string GpuPlugin = "GalagernGpuBridge";
    private const int GpuSlots = 3;

    [DllImport(GpuPlugin, CharSet = CharSet.Unicode)]
    private static extern IntPtr GalagernOpen(string prefix, uint slot);

    [DllImport(GpuPlugin)]
    private static extern void GalagernRelease(IntPtr texture);

    [DllImport(GpuPlugin)]
    private static extern IntPtr GalagernGpuError();

    [Serializable]
    private sealed class GpuNames
    {
        public string prefix = "";
        public int slots = 0;
    }

    [Serializable]
    private sealed class GpuFrame
    {
        public int version = 0;
        public long publishedAt = 0;
    }

    private sealed class GpuSlot
    {
        public IntPtr Native;
        public Texture2D Texture;
        public GraphicsFence? Retired;
    }

    private bool useGpu;
    private string pipeName;
    private Material gpuMaterial;
    private CancellationTokenSource gpuLifetime;
    private GpuSlot[] gpuTextures;
    private string gpuPrefix;
    private Task<string> gpuOpening;
    private Task<string> gpuCopying;
    private readonly object gpuGate = new object();
    private int gpuDesired;
    private int gpuCopied;
    private int gpuOffered = -1;
    private bool gpuEpochChanged;
    private int gpuPending = -1;
    private int gpuActive = -1;
    private int gpuRetiring = -1;
    private float gpuRetry;
    private bool gpuUnavailable;
    private readonly List<(GpuSlot[] slots, GraphicsFence fence)> gpuRetiredConnections = new();

    private void CreateGpuTerrain()
    {
        gpuMaterial = new Material(Resources.Load<Shader>("AtlasGpu"));
        terrain = CreateMesh("GPU atlas @根木", gpuMaterial);
        var geometry = new Geometry(Cells * 2);
        var coordinates = new List<Vector3>(Cells * 40);
        for (int z = 0; z < Side; z++)
        for (int x = 0; x < Side; x++)
        {
            var center = new Vector3(x - 11.5f, -0.3f, z - 11.5f);
            geometry.Box(center, new Vector3(0.89f, 1, 0.89f), Color.white);
            while (coordinates.Count < geometry.VertexCount)
                coordinates.Add(new Vector3(x, z, 0));
            center.y += 0.55f;
            geometry.Box(center, new Vector3(0.80f, 0.10f, 0.80f), Color.white);
            while (coordinates.Count < geometry.VertexCount)
                coordinates.Add(new Vector3(x, z, 1));
        }
        geometry.Apply(terrain);
        terrain.SetUVs(0, coordinates);
        terrain.bounds = new Bounds(new Vector3(0, 5, 0), new Vector3(24, 12, 24));
        gpuUnavailable = SystemInfo.graphicsDeviceType != GraphicsDeviceType.Direct3D12
            || !SystemInfo.supportsGraphicsFence;
        if (gpuUnavailable)
            status = "GPU bridge requires Direct3D 12 and graphics fences";
    }

    private void QueueGpuPublication(Publication publication)
    {
        var metadata = JsonUtility.FromJson<Atlas>(publication.Json);
        if (metadata == null || metadata.地址 != "@根木")
            return;
        lock (gpuGate)
        {
            if (publication.Initial && metadata.版本 < gpuCopied)
                gpuEpochChanged = true;
            gpuDesired = metadata.版本;
            StartGpuCopy();
        }
    }

    private void StartGpuCopy()
    {
        if (gpuEpochChanged || gpuOffered < 0 || gpuCopying != null || gpuDesired <= gpuCopied)
            return;
        gpuPending = gpuOffered;
        gpuOffered = -1;
        gpuCopying = RequestGpu($"GPUCOPY {gpuPrefix} {gpuPending}");
    }

    private void UpdateGpu()
    {
        if (gpuUnavailable)
            return;
        lock (gpuGate)
        {
            gpuLifetime ??= new CancellationTokenSource();
            UpdateGpuLocked();
        }
    }

    private void UpdateGpuLocked()
    {
        for (int index = gpuRetiredConnections.Count - 1; index >= 0; index--)
        {
            var retired = gpuRetiredConnections[index];
            if (retired.fence.passed)
            {
                ReleaseGpuTextures(retired.slots);
                gpuRetiredConnections.RemoveAt(index);
            }
        }
        if (gpuEpochChanged)
        {
            RetireGpuConnection();
            gpuOpening = gpuCopying = null;
            gpuEpochChanged = false;
        }
        if (gpuTextures == null)
        {
            if (gpuOpening == null && Time.unscaledTime >= gpuRetry)
                gpuOpening = RequestGpu("GPUOPEN");
            if (gpuOpening == null || !gpuOpening.IsCompleted)
                return;
            try
            {
                var names = JsonUtility.FromJson<GpuNames>(gpuOpening.GetAwaiter().GetResult());
                if (names == null || names.slots != GpuSlots || string.IsNullOrEmpty(names.prefix))
                    throw new IOException("Invalid shared texture descriptor");
                OpenGpuTextures(names.prefix);
                gpuPrefix = names.prefix;
                status = "Waiting for GPU atlas";
            }
            catch (DllNotFoundException error)
            {
                gpuUnavailable = true;
                ReportGpuError(error);
            }
            catch (Exception error)
            {
                ReportGpuError(error);
            }
            finally
            {
                gpuOpening = null;
            }
            if (gpuTextures == null)
                return;
        }
        if (gpuCopying != null)
        {
            if (!gpuCopying.IsCompleted)
                return;
            try
            {
                var frame = JsonUtility.FromJson<GpuFrame>(gpuCopying.GetAwaiter().GetResult());
                if (frame == null || frame.version < 1 || frame.publishedAt < 1)
                    throw new IOException("Invalid GPU atlas version");
                gpuCopied = frame.version;
                UseGpuFrame(frame);
            }
            catch (Exception error)
            {
                ReportGpuError(error);
                gpuPending = -1;
                RetireGpuConnection();
            }
            finally
            {
                gpuCopying = null;
            }
        }
        if (gpuTextures == null || Time.unscaledTime < gpuRetry || gpuOffered >= 0)
            return;
        for (int slot = 0; slot < gpuTextures.Length; slot++)
        {
            if (slot == gpuActive || slot == gpuRetiring)
                continue;
            var fence = gpuTextures[slot].Retired;
            if (fence.HasValue && !fence.Value.passed)
                continue;
            gpuTextures[slot].Retired = null;
            gpuOffered = slot;
            StartGpuCopy();
            break;
        }
    }

    private void OpenGpuTextures(string prefix)
    {
        var opened = new GpuSlot[GpuSlots];
        try
        {
            for (int slot = 0; slot < opened.Length; slot++)
            {
                var native = GalagernOpen(prefix, (uint)slot);
                if (native == IntPtr.Zero)
                    throw new IOException(Marshal.PtrToStringAnsi(GalagernGpuError()));
                var resource = new GpuSlot { Native = native };
                opened[slot] = resource;
                resource.Texture = Texture2D.CreateExternalTexture(Side, Side, TextureFormat.RGBA32,
                    false, true, native);
                if (resource.Texture == null)
                    throw new IOException("Unity rejected the external texture");
                resource.Texture.filterMode = FilterMode.Point;
            }
            gpuTextures = opened;
        }
        catch
        {
            ReleaseGpuTextures(opened);
            throw;
        }
    }

    private void UseGpuFrame(GpuFrame frame)
    {
        gpuRetiring = gpuActive;
        gpuActive = gpuPending;
        gpuPending = -1;
        gpuMaterial.SetTexture("_Atlas", gpuTextures[gpuActive].Texture);
        gpuMaterial.SetFloat("_Available", 1);
        if (atlas == null)
            Debug.Log($"GALAGERN_GPU_CONNECTED session={session} version={frame.version} slots={GpuSlots}");
        atlas = new Atlas { 地址 = "@根木", 版本 = frame.version };
        status = "Published on GPU";
        var ready = CounterTimestamp();
        Debug.Log(FormattableString.Invariant(
            $"GALAGERN_APPLIED session={session} version={frame.version} camera={view.transform.position:F3} receive_ms={ElapsedMilliseconds(frame.publishedAt, ready):F3} apply_ms={ElapsedMilliseconds(frame.publishedAt, ready):F3} gpu=true slot={gpuActive}"));
        framePublication = new Publication("", frame.publishedAt, ready, false);
        frameVersion = frame.version;
        if (frameCompletion == null)
            frameCompletion = StartCoroutine(FinishFrame());
    }

    private void RetireGpuTexture()
    {
        if (gpuRetiring < 0)
            return;
        // The previous material binding can still be in an earlier draw. Only
        // offer that slot to CUDA once the graphics queue has passed this fence.
        gpuTextures[gpuRetiring].Retired = Graphics.CreateGraphicsFence(
            GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.AllGPUOperations);
        gpuRetiring = -1;
    }

    private Task<string> RequestGpu(string command)
    {
        var lifetime = gpuLifetime.Token;
        var name = pipeName;
        return Task.Run(async () =>
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(lifetime);
            timeout.CancelAfter(3000);
            using var connection = new NamedPipeClientStream(".", name, PipeDirection.InOut,
                PipeOptions.Asynchronous, TokenImpersonationLevel.Identification);
            using var unblock = timeout.Token.Register(connection.Dispose);
            await connection.ConnectAsync(400, timeout.Token).ConfigureAwait(false);
            byte[] request = Encoding.UTF8.GetBytes(command + "\n");
            await connection.WriteAsync(request, 0, request.Length, timeout.Token).ConfigureAwait(false);
            using var reader = new StreamReader(connection, Encoding.UTF8, false, 256, true);
            string reply = await reader.ReadLineAsync().ConfigureAwait(false);
            if (string.IsNullOrEmpty(reply) || reply.StartsWith("{\"error\":", StringComparison.Ordinal))
                throw new IOException(reply ?? "Galagern GPU channel closed");
            return reply;
        });
    }

    private void ReportGpuError(Exception error)
    {
        status = "GPU bridge: " + error.Message;
        Debug.LogWarning(status);
        gpuRetry = Time.unscaledTime + 1;
    }

    private static void ReleaseGpuTextures(GpuSlot[] slots)
    {
        foreach (var slot in slots)
        {
            if (slot == null)
                continue;
            if (slot.Texture != null)
                Destroy(slot.Texture);
            GalagernRelease(slot.Native);
        }
    }

    private void StopGpu()
    {
        lock (gpuGate)
        {
            gpuLifetime?.Cancel();
            gpuLifetime?.Dispose();
            gpuLifetime = null;
            RetireGpuConnection();
            foreach (var retired in gpuRetiredConnections)
                ReleaseGpuTextures(retired.slots);
            gpuRetiredConnections.Clear();
            gpuOpening = gpuCopying = null;
            gpuDesired = 0;
        }
    }

    private void RetireGpuConnection()
    {
        if (gpuTextures != null)
        {
            gpuMaterial.SetFloat("_Available", 0);
            gpuMaterial.SetTexture("_Atlas", null);
            var safe = Graphics.CreateGraphicsFence(
                GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.AllGPUOperations);
            gpuRetiredConnections.Add((gpuTextures, safe));
        }
        gpuTextures = null;
        gpuOffered = -1;
        gpuCopied = 0;
        gpuActive = gpuPending = gpuRetiring = -1;
    }
}
