using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

public sealed partial class LiveDesktop : MonoBehaviour
{
    private const int Side = 24;
    private const int Cells = Side * Side;
    private const string DefaultPipe = "galagern-live-desktop";
    private static readonly Color Night = new Color(0.027f, 0.038f, 0.083f);
    private static readonly double TicksPerMillisecond = CounterFrequency() / 1000.0;

    [Serializable]
    private sealed class Atlas
    {
        public string 地址 = "";
        public string Deva = "";
        public int 版本 = 0;
        public string 数据 = "";
    }

    private readonly string session = Guid.NewGuid().ToString("N");
    private Camera view;
    private Mesh terrain;
    private Material material;
    private Atlas atlas;
    private readonly byte[] values = new byte[Cells * 4];
    private readonly Geometry terrainGeometry = new Geometry(Cells * 2);
    private AtlasSubscription subscription;
    private string status = "Waiting for Galagern pipe";
    private string capture;
    private int captureRemaining = int.MaxValue;
    private Publication framePublication;
    private int frameVersion;
    private Coroutine frameCompletion;
    private Vector3 lastPointer;
    private Texture2D pixel;
    private GUIStyle titleStyle;
    private GUIStyle textStyle;

    private void Awake()
    {
        var args = Environment.GetCommandLineArgs();
        useGpu = Array.IndexOf(args, "-galagern-gpu") >= 0;
        int index = Array.IndexOf(args, "-galagern-capture");
        if (index >= 0 && index + 1 < args.Length)
        {
            capture = args[index + 1];
            Directory.CreateDirectory(capture);
        }
        index = Array.IndexOf(args, "-galagern-capture-limit");
        if (index >= 0 && index + 1 < args.Length && int.TryParse(args[index + 1], out int limit))
            captureRemaining = Math.Max(0, limit);

        Application.targetFrameRate = 60;
        RenderSettings.fog = true;
        RenderSettings.fogColor = Night;
        RenderSettings.fogMode = FogMode.ExponentialSquared;
        RenderSettings.fogDensity = 0.018f;
        view = new GameObject("Observer").AddComponent<Camera>();
        view.clearFlags = CameraClearFlags.SolidColor;
        view.backgroundColor = Night;
        view.fieldOfView = 48;
        ResetView();

        material = new Material(Resources.Load<Shader>("AtlasSurface"));
        if (useGpu)
            CreateGpuTerrain();
        else
        {
            terrain = CreateMesh("Yae atlas @根木");
            terrain.MarkDynamic();
        }
        var floor = new Geometry();
        for (int n = -34; n <= 34; n += 2)
        {
            Color color = n % 8 == 0 ? new Color(0.10f, 0.19f, 0.27f) : new Color(0.06f, 0.1f, 0.16f);
            floor.Box(new Vector3(n, -1.0f, 0), new Vector3(0.025f, 0.02f, 68), color);
            floor.Box(new Vector3(0, -1.0f, n), new Vector3(68, 0.02f, 0.025f), color);
        }
        floor.Apply(CreateMesh("Reference grid"));
    }

    private void OnEnable()
    {
        var args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-galagern-pipe");
        string name = index >= 0 && index + 1 < args.Length ? args[index + 1]
            : Environment.GetEnvironmentVariable("GALAGERN_PIPE");
        pipeName = string.IsNullOrWhiteSpace(name) ? DefaultPipe : name;
        subscription = new AtlasSubscription(pipeName, useGpu ? QueueGpuPublication : null);
    }

    private void OnDisable()
    {
        subscription?.Stop();
        subscription = null;
        if (frameCompletion != null)
            StopCoroutine(frameCompletion);
        frameCompletion = null;
        framePublication = null;
        if (useGpu)
            StopGpu();
    }

    private Mesh CreateMesh(string label, Material surface = null)
    {
        var node = new GameObject(label);
        node.transform.SetParent(transform, false);
        var mesh = new Mesh { name = label };
        node.AddComponent<MeshFilter>().sharedMesh = mesh;
        node.AddComponent<MeshRenderer>().sharedMaterial = surface != null ? surface : material;
        return mesh;
    }

    private void ResetView()
    {
        view.transform.position = new Vector3(21, 17, -29);
        view.transform.LookAt(new Vector3(0, 1, 1));
    }

    private void Update()
    {
        Navigate();
        Publication publication = subscription.TakeLatest();
        if (useGpu)
        {
            UpdateGpu();
            return;
        }
        if (publication != null)
            Receive(publication);
        else if (!subscription.Connected)
            status = "Waiting for Galagern pipe";
    }

    private void Receive(Publication publication)
    {
        Atlas snapshot;
        try { snapshot = JsonUtility.FromJson<Atlas>(publication.Json); }
        catch (ArgumentException)
        {
            status = "Invalid Galagern atlas";
            return;
        }
        if (snapshot == null || snapshot.地址 != "@根木" || string.IsNullOrEmpty(snapshot.Deva)
            || snapshot.数据 == null || snapshot.数据.Length != Cells * 8)
        {
            status = "Invalid Galagern atlas";
            return;
        }

        if (!publication.Initial && atlas != null && snapshot.Deva == atlas.Deva && snapshot.版本 == atlas.版本)
        {
            status = "Published";
            return;
        }
        for (int i = 0; i < values.Length; i++)
        {
            int high = HexValue(snapshot.数据[i * 2]);
            int low = HexValue(snapshot.数据[i * 2 + 1]);
            if ((high | low) < 0)
            {
                status = "Invalid Galagern atlas";
                return;
            }
            values[i] = (byte)((high << 4) | low);
        }

        terrainGeometry.Clear();
        for (int z = 0; z < Side; z++)
        for (int x = 0; x < Side; x++)
        {
            int i = x + z * Side;
            if (values[i] == 0) continue;
            float height = 0.23f + values[i] * 0.039f;
            Color hue = new Color32(values[Cells + i], values[2 * Cells + i], values[3 * Cells + i], 255);
            var center = new Vector3(x - 11.5f, height * 0.5f - 0.8f, z - 11.5f);
            terrainGeometry.Box(center, new Vector3(0.89f, height, 0.89f), hue);
            center.y += height * 0.5f + 0.05f;
            terrainGeometry.Box(center, new Vector3(0.80f, 0.10f, 0.80f), Color.Lerp(hue, Color.white, 0.38f));
        }
        terrainGeometry.Apply(terrain);
        atlas = snapshot;
        status = "Published";
        string timing = publication.Initial ? " replay=true" : FormattableString.Invariant(
            $" receive_ms={ElapsedMilliseconds(publication.PublishedAt, publication.ReceivedAt):F3} apply_ms={ElapsedMilliseconds(publication.PublishedAt, CounterTimestamp()):F3}");
        Debug.Log($"GALAGERN_APPLIED session={session} version={atlas.版本} camera={view.transform.position:F3}{timing}");
        if (!publication.Initial || capture != null)
        {
            framePublication = publication;
            frameVersion = atlas.版本;
            if (frameCompletion == null)
                frameCompletion = StartCoroutine(FinishFrame());
        }
    }

    private static int HexValue(char digit)
    {
        if (digit >= '0' && digit <= '9') return digit - '0';
        digit = (char)(digit | 0x20);
        return digit >= 'a' && digit <= 'f' ? digit - 'a' + 10 : -1;
    }

    [DllImport("kernel32.dll")]
    private static extern bool QueryPerformanceFrequency(out long frequency);

    [DllImport("kernel32.dll")]
    private static extern bool QueryPerformanceCounter(out long timestamp);

    private static long CounterFrequency()
        => QueryPerformanceFrequency(out long frequency) ? frequency : throw new InvalidOperationException("QPC unavailable");

    private static long CounterTimestamp()
        => QueryPerformanceCounter(out long timestamp) ? timestamp : throw new InvalidOperationException("QPC unavailable");

    private static double ElapsedMilliseconds(long start, long end) => (end - start) / TicksPerMillisecond;

    private IEnumerator FinishFrame()
    {
        yield return new WaitForEndOfFrame();
        Publication publication = framePublication;
        int version = frameVersion;
        framePublication = null;
        frameCompletion = null;
        if (useGpu)
            RetireGpuTexture();
        if (!publication.Initial)
        {
            Debug.Log(FormattableString.Invariant(
                $"GALAGERN_FRAME_READY session={session} version={version} frame_ms={ElapsedMilliseconds(publication.PublishedAt, CounterTimestamp()):F3}"));
        }
        if (capture != null && captureRemaining > 0)
        {
            ScreenCapture.CaptureScreenshot(Path.Combine(capture, $"atlas-{version}.png"));
            captureRemaining--;
        }
    }

    private void Navigate()
    {
        var pose = view.transform;
        Vector3 move = Vector3.zero;
        if (Input.GetKey(KeyCode.W)) move += pose.forward;
        if (Input.GetKey(KeyCode.S)) move -= pose.forward;
        if (Input.GetKey(KeyCode.D)) move += pose.right;
        if (Input.GetKey(KeyCode.A)) move -= pose.right;
        if (Input.GetKey(KeyCode.E)) move += Vector3.up;
        if (Input.GetKey(KeyCode.Q)) move -= Vector3.up;
        pose.position += move.normalized * (Input.GetKey(KeyCode.LeftShift) ? 22 : 9) * Time.deltaTime;
        Vector3 pointer = Input.mousePosition;
        if (Input.GetMouseButton(1) && !Input.GetMouseButtonDown(1))
        {
            var delta = pointer - lastPointer;
            pose.Rotate(Vector3.up, delta.x * 0.22f, Space.World);
            pose.Rotate(Vector3.right, -delta.y * 0.22f, Space.Self);
        }
        lastPointer = pointer;
        if (Input.GetKeyDown(KeyCode.R)) ResetView();
    }

    private void OnGUI()
    {
        if (pixel == null)
        {
            pixel = new Texture2D(1, 1);
            pixel.SetPixel(0, 0, Color.white);
            pixel.Apply();
            titleStyle = new GUIStyle(GUI.skin.label) { fontSize = 26, fontStyle = FontStyle.Bold };
            textStyle = new GUIStyle(GUI.skin.label) { fontSize = 14 };
            titleStyle.normal.textColor = new Color(0.88f, 0.97f, 1.0f);
            textStyle.normal.textColor = new Color(0.64f, 0.78f, 0.86f);
        }
        GUI.color = new Color(0.025f, 0.045f, 0.087f, 0.94f);
        GUI.DrawTexture(new Rect(26, 25, 350, 103), pixel);
        GUI.DrawTexture(new Rect(26, Screen.height - 56, 452, 31), pixel);
        GUI.color = new Color(0.26f, 0.91f, 0.85f);
        GUI.DrawTexture(new Rect(26, 25, 3, 103), pixel);
        GUI.color = Color.white;
        GUI.Label(new Rect(43, 34, 320, 37), "Galagern", titleStyle);
        GUI.Label(new Rect(45, 76, 320, 22), atlas == null ? status : $"{status}  /  Yae atlas 24 × 24", textStyle);
        if (atlas != null)
            GUI.Label(new Rect(45, 98, 320, 21), $"Version {atlas.版本}  ·  576 cells", textStyle);
        GUI.Label(new Rect(39, Screen.height - 52, 425, 22), "WASD move   ·   RMB look   ·   Q/E altitude   ·   R reset", textStyle);
    }

    private sealed class Publication
    {
        public readonly string Json;
        public readonly long PublishedAt;
        public readonly long ReceivedAt;
        public readonly bool Initial;

        public Publication(string json, long publishedAt, long receivedAt, bool initial)
        {
            Json = json;
            PublishedAt = publishedAt;
            ReceivedAt = receivedAt;
            Initial = initial;
        }
    }

    private sealed class AtlasSubscription
    {
        private static readonly byte[] Subscribe = Encoding.UTF8.GetBytes("SUBSCRIBE\n");
        private static readonly Encoding WireEncoding = new UTF8Encoding(false, true);
        private readonly CancellationTokenSource stopping = new CancellationTokenSource();
        private readonly Task listener;
        private readonly Action<Publication> onPublished;
        private Publication latest;
        public volatile bool Connected;

        public AtlasSubscription(string name, Action<Publication> onPublished)
        {
            this.onPublished = onPublished;
            listener = Task.Run(() => Listen(name, stopping.Token));
        }

        public Publication TakeLatest() => Interlocked.Exchange(ref latest, null);

        public void Stop()
        {
            stopping.Cancel();
            _ = listener.ContinueWith(_ => stopping.Dispose(), TaskScheduler.Default);
        }

        private async Task Listen(string name, CancellationToken cancellation)
        {
            var buffer = new byte[8192];
            while (!cancellation.IsCancellationRequested)
            {
                try
                {
                    using var pipe = new NamedPipeClientStream(".", name, PipeDirection.InOut,
                        PipeOptions.Asynchronous, TokenImpersonationLevel.Identification);
                    await pipe.ConnectAsync(400, cancellation).ConfigureAwait(false);
                    await pipe.WriteAsync(Subscribe, 0, Subscribe.Length, cancellation).ConfigureAwait(false);
                    Connected = true;
                    await ReadPublications(pipe, buffer, cancellation).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
                {
                    return;
                }
                catch (Exception error) when (error is IOException || error is TimeoutException
                    || error is UnauthorizedAccessException || error is InvalidDataException
                    || error is DecoderFallbackException)
                {
                    // A stopped or starting bridge is expected while switching Play sessions.
                }
                finally
                {
                    Connected = false;
                }

                try { await Task.Delay(100, cancellation).ConfigureAwait(false); }
                catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { return; }
            }
        }

        private async Task ReadPublications(Stream pipe, byte[] buffer, CancellationToken cancellation)
        {
            int buffered = 0;
            bool initial = true;
            while (!cancellation.IsCancellationRequested)
            {
                int count = await pipe.ReadAsync(buffer, buffered, buffer.Length - buffered, cancellation)
                    .ConfigureAwait(false);
                if (count == 0) return;

                int end = buffered + count;
                int start = 0;
                for (int cursor = buffered; cursor < end; cursor++)
                {
                    if (buffer[cursor] != '\n') continue;
                    Publication publication = Parse(buffer, start, cursor, initial);
                    if (onPublished == null)
                        Interlocked.Exchange(ref latest, publication);
                    else
                        onPublished(publication);
                    initial = false;
                    start = cursor + 1;
                }

                buffered = end - start;
                if (buffered == buffer.Length)
                    throw new InvalidDataException("Galagern publication is too large");
                if (start > 0 && buffered > 0)
                    Buffer.BlockCopy(buffer, start, buffer, 0, buffered);
            }
        }

        private static Publication Parse(byte[] buffer, int start, int end, bool initial)
        {
            long receivedAt = CounterTimestamp();
            int tab = Array.IndexOf(buffer, (byte)'\t', start, end - start);
            if (tab <= start || tab - start > 18 || tab + 1 == end)
                throw new InvalidDataException("Galagern publication has an invalid header");
            long publishedAt = 0;
            for (int i = start; i < tab; i++)
            {
                int digit = buffer[i] - '0';
                if ((uint)digit > 9)
                    throw new InvalidDataException("Galagern publication has an invalid timestamp");
                publishedAt = publishedAt * 10 + digit;
            }
            return new Publication(WireEncoding.GetString(buffer, tab + 1, end - tab - 1),
                publishedAt, receivedAt, initial);
        }
    }

    private sealed class Geometry
    {
        private readonly List<Vector3> vertices;
        private readonly List<Color> colors;
        private readonly List<int> triangles;
        public int VertexCount => vertices.Count;

        public Geometry(int boxes = 0)
        {
            vertices = new List<Vector3>(boxes * 20);
            colors = new List<Color>(boxes * 20);
            triangles = new List<int>(boxes * 30);
        }

        public void Clear()
        {
            vertices.Clear();
            colors.Clear();
            triangles.Clear();
        }

        public void Box(Vector3 center, Vector3 size, Color color)
        {
            var a = center - size / 2;
            var b = center + size / 2;
            var lbf = new Vector3(a.x, a.y, a.z);
            var rbf = new Vector3(b.x, a.y, a.z);
            var ltf = new Vector3(a.x, b.y, a.z);
            var rtf = new Vector3(b.x, b.y, a.z);
            var lbb = new Vector3(a.x, a.y, b.z);
            var rbb = new Vector3(b.x, a.y, b.z);
            var ltb = new Vector3(a.x, b.y, b.z);
            var rtb = new Vector3(b.x, b.y, b.z);
            Quad(lbf, ltf, rtf, rbf, color * 0.59f);
            Quad(rbf, rtf, rtb, rbb, color * 0.42f);
            Quad(rbb, rtb, ltb, lbb, color * 0.55f);
            Quad(lbb, ltb, ltf, lbf, color * 0.78f);
            Quad(ltf, ltb, rtb, rtf, color);
        }

        private void Quad(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Color color)
        {
            int i = vertices.Count;
            vertices.Add(a); vertices.Add(b); vertices.Add(c); vertices.Add(d);
            colors.Add(color); colors.Add(color); colors.Add(color); colors.Add(color);
            triangles.Add(i); triangles.Add(i+1); triangles.Add(i+2);
            triangles.Add(i); triangles.Add(i+2); triangles.Add(i+3);
        }

        public void Apply(Mesh mesh)
        {
            mesh.Clear();
            mesh.SetVertices(vertices);
            mesh.SetColors(colors);
            mesh.SetTriangles(triangles, 0);
        }
    }
}
