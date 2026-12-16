// A headless host-process experiment. No editor, project files or audio device.
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Text.Json;
using System.Text.Json.Nodes;
using OpenUtau.Core.Render;

internal sealed class Pipe : IDisposable {
    readonly Process child;
    readonly Stream input, output;
    int serial;

    public Pipe(string[] args) {
        var info = new ProcessStartInfo {
            FileName = Path.GetFullPath(args[0]), UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true
        };
        foreach (var value in args.Skip(1)) info.ArgumentList.Add(value);
        child = Process.Start(info);
        input = child.StandardInput.BaseStream;
        output = new BufferedStream(child.StandardOutput.BaseStream, 65536);
    }

    public (JsonObject, float[]) Read(string op, int revision) {
        using var line = new MemoryStream();
        int value;
        while ((value = output.ReadByte()) != 10) {
            if (value < 0 || line.Length >= 2*1024*1024) throw new InvalidDataException("Broken worker header");
            line.WriteByte((byte)value);
        }
        var reply = JsonNode.Parse(line.ToArray()).AsObject();
        int n = reply["bytes"].GetValue<int>();
        if (reply["format"].GetValue<string>() != "utvocal.local.v1" || n < 0 || n > 61*48000*4
            || n%4 != 0 || (n > 0 && (reply["encoding"].GetValue<string>() != "f32le"
            || reply["channels"].GetValue<int>() != 1 || reply["samples"].GetValue<int>() != n/4)))
            throw new InvalidDataException("Bad worker frame");
        var audio = new float[n/4];
        output.ReadExactly(MemoryMarshal.AsBytes(audio.AsSpan()));
        if (!reply["ok"].GetValue<bool>() || reply["op"].GetValue<string>() != op
            || reply["id"].GetValue<int>() != serial || reply["revision"].GetValue<int>() != revision
            || (op == "render") != (audio.Length > 0))
            throw new InvalidDataException("Unexpected worker response " + reply["error"] + " " + reply["message"]);
        return (reply, audio);
    }

    public (JsonObject, float[]) Send(string op, int revision, JsonObject payload) {
        payload["op"] = op;
        payload["id"] = ++serial;
        payload["revision"] = revision;
        input.Write(JsonSerializer.SerializeToUtf8Bytes(payload));
        input.WriteByte(10);
        input.Flush();
        return Read(op, revision);
    }

    public void Dispose() {
        try {
            input.Close();
            if (!child.WaitForExit(15000)) {
                child.Kill(entireProcessTree:true);
                child.WaitForExit();
                throw new TimeoutException("Worker shutdown");
            }
            if (child.ExitCode != 0) throw new InvalidOperationException("Worker exit " + child.ExitCode);
        } finally {
            output.Dispose();
            child.Dispose();
        }
    }
}

internal static class EditorProbe {
    static void Main(string[] args) {
        if (!OperatingSystem.IsWindows() || !BitConverter.IsLittleEndian || args.Length < 1)
            throw new ArgumentException("Expected an x64 Windows host build directory");
        string root = Path.GetFullPath(args[0]);
        AssemblyLoadContext.Default.Resolving += (alc, name) => {
            string file = Path.Combine(root, name.Name + ".dll");
            return File.Exists(file) ? alc.LoadFromAssemblyPath(file) : null;
        };
        AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.Combine(root, "OpenUtau.Core.dll"));
        using var sink = new BinaryWriter(Console.OpenStandardOutput());
        Console.SetOut(TextWriter.Null);
        Exercise(args.Skip(1).ToArray(), sink);
    }

    static void Check(bool valid, string error) {
        if (!valid) throw new InvalidDataException(error);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Exercise(string[] args, BinaryWriter sink) {
        var original = Fixture.Build(0);
        var grid = new HostGrid(original);
        const int offset = 1331;
        var shifted = new HostGrid(Fixture.Build(offset));
        Check(grid.Origin == 0 && grid.Length == 240000 && shifted.Origin == 50L * offset
              && JsonNode.DeepEquals(grid.Score, shifted.Score), "Different native ticks");
        Check(original.leading == 120 && original.pitches.Length == 793 && Math.Abs(original.leadingMs-125) < 1e-7,
              $"Host preutterance grid {original.leading} {original.pitches.Length} {original.leadingMs:R}");
        long[] ends = [24000, 48000, 72000, 96000, 132000, 168000, 204000, 240000];
        Check(ends.SequenceEqual(grid.Score["notes"].AsArray().Select(n => n["end"].GetValue<long>())),
              "Wrong positions across tempo");
        if (args.Length == 0) {
            sink.Write(JsonSerializer.SerializeToUtf8Bytes(new { grid.Length, shifted.Origin, ends }));
            return;
        }
        using var pipe = new Pipe(args);
        var ready = pipe.Read("ready", 0).Item1;
        var preview = pipe.Send("preview", 1, new JsonObject { ["score"] = grid.Score.DeepClone() }).Item1;
        var plan = preview["plan"].AsObject();
        int lead = plan["lead"].GetValue<int>();
        var pitch = grid.Preview(preview);
        Check(lead > 0 && pitch.ticks[0] < 0 && pitch.voiced.Any(x => x)
              && !pitch.voiced[0] && pitch.ticks.Zip(pitch.ticks.Skip(1)).All(t => t.First < t.Second),
              "Incomplete recommended pitch");
        double worst = 0;
        for (int i = 0; i < pitch.ticks.Length; ++i) {
            double sample = 240*(i+.5)-lead;
            double reference = sample < 96000 ? sample/50 : 1920+(sample-96000)/75;
            worst = Math.Max(worst, Math.Abs(pitch.ticks[i]-reference));
        }
        Check(worst < .001, "Frame clock drift");
        int len = original.pitches.Length;
        int[] pitd = new int[len];
        bool[] locked = new bool[len];
        const int keep = 71;
        locked[keep] = true;
        pitd[keep] = -38;
        var adopted = grid.Adopt(pitch, pitd, locked);
        Check(adopted[keep] == -38 && !adopted.Take(24).Any(v => v != 0)
              && adopted.Count(x => x != 0) > 20, "Invalid or protected edits");
        int[] plus = adopted.Select((v,i) => i*5 - original.leading >= Fixture.Edit ? v+100 : v).ToArray();
        var accepted = Fixture.Build(0, adopted);
        var edited = Fixture.Build(0, plus);
        Check(adopted.Select((d,i) => accepted.pitches[i] == accepted.pitchesBeforeDeviation[i]+d).All(x=>x)
              && plus.Select((d,i) => edited.pitches[i] == edited.pitchesBeforeDeviation[i]+d).All(x=>x),
              "Host PITD was skipped or applied twice");
        var acceptedGrid = new HostGrid(accepted);
        var absolute = acceptedGrid.Final(plan);
        var modified = new HostGrid(edited).Final(plan);
        var baseline = absolute["cents_from_A4"].Deserialize<double[]>();
        var adjusted = modified["cents_from_A4"].Deserialize<double[]>();
        for (int i = 0; i < adjusted.Length; ++i) {
            double sample = (i+.5)*240-lead;
            if (Math.Abs(sample-204000) > 400)
                Check(Math.Abs(adjusted[i] - baseline[i] - (sample > 204000 ? 100 : 0)) < .0001, "Pitch units");
        }

        (RenderResult,JsonObject) Render(HostGrid g, JsonObject state, int rev, int rate) {
            var (header, data) = pipe.Send("render", rev, new JsonObject {
                ["origin"] = g.Origin, ["rate"] = rate, ["score"] = g.Score.DeepClone(),
                ["plan"] = state.DeepClone()
            });
            Check(header["score_sha256"].GetValue<string>() == state["score_sha256"].GetValue<string>(),
                  "Stale render");
            return (g.Audio(header, data, rate, lead), header);
        }
        var (before, h1) = Render(acceptedGrid, absolute, 2, 48000);
        var (after, h2) = Render(grid, modified, 3, 48000);
        var (host, h3) = Render(shifted, modified, 4, 44100);
        Check(before.leadingMs > 0 && before.positionMs == 0 && !before.samples.SequenceEqual(after.samples),
              "Missing lead or pitch response");
        pipe.Send("close", 4, new JsonObject());
        var record = new { ready, score = grid.Score, lead, pitch_frames=baseline.Length,
            editable=pitch.voiced.Count(x=>x), changed=adopted.Count(x=>x != 0), worst_ticks=worst,
            kept=adopted[keep], shifted=shifted.Origin, host.positionMs, host.leadingMs, host.estimatedLengthMs,
            before=h1, after=h2, host=h3, baseline, adjusted };
        sink.Write(JsonSerializer.SerializeToUtf8Bytes(record));
        sink.Write((byte)10);
        foreach (var result in new[] { before, after, host })
            sink.Write(MemoryMarshal.AsBytes(result.samples.AsSpan()));
    }
}
