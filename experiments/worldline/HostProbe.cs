// In-memory reference for numerical comparisons. No editor startup, wavtool, or file export.
using System;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using OpenUtau.Classic;
using OpenUtau.Core.Render;

internal static class HostProbe {
    public sealed record Request(string File, int Tone, double Offset, double Length,
                                 double Consonant, double Preutter, double Overlap, double Required);

    static int Main(string[] args) {
        if (args.Length != 1 || !OperatingSystem.IsWindows() || !Environment.Is64BitProcess)
            throw new ArgumentException("Expected one local UTvTU build directory on Windows x64");
        var root = Path.GetFullPath(args[0]);
        var core = Path.Combine(root, "OpenUtau.Core.dll");
        var native = Path.Combine(root, "runtimes", "win-x64", "native", "worldline.dll");
        if (!File.Exists(core) || !File.Exists(native)) throw new FileNotFoundException("Missing host files");
        AssemblyLoadContext.Default.Resolving += (alc, name) => {
            var path = Path.Combine(root, name.Name + ".dll");
            return File.Exists(path) ? alc.LoadFromAssemblyPath(path) : null;
        };
        var host = AssemblyLoadContext.Default.LoadFromAssemblyPath(core);
        var lib = NativeLibrary.Load(native);
        NativeLibrary.SetDllImportResolver(host, (name, asm, search) => name=="worldline" ? lib : IntPtr.Zero);
        Console.InputEncoding = new UTF8Encoding(false);
        using var writer = new BinaryWriter(Console.OpenStandardOutput());
        Console.SetOut(TextWriter.Null);
        while (Console.ReadLine() is string line) {
            var r = JsonSerializer.Deserialize<Request>(line);
            float[] audio = Render(r);
            if (audio.Length == 0 || Array.Exists(audio, v => !float.IsFinite(v)))
                throw new InvalidDataException("Invalid Worldline output");
            writer.Write(audio.Length);
            writer.Write(MemoryMarshal.AsBytes<float>(audio.AsSpan()));
            writer.Flush();
        }
        return 0;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static float[] Render(Request r) {
        if (r == null || r.Tone < 0 || r.Tone > 127 || r.Offset < 0 || r.Length <= 0 ||
            r.Required <= 0 || r.Required > 60000 || !Path.IsPathFullyQualified(r.File)
            || !r.File.EndsWith(".wav",StringComparison.OrdinalIgnoreCase) || !File.Exists(r.File))
            throw new ArgumentException("Bad reference request");
        // A unit-level fixture supplies just the public fields read by Worldline.Resample.
        // The normal constructors also start project/phonemizer and cache management.
        var item = (ResamplerItem)RuntimeHelpers.GetUninitializedObject(typeof(ResamplerItem));
        item.phone = (RenderPhone)RuntimeHelpers.GetUninitializedObject(typeof(RenderPhone));
        item.inputFile = r.File;
        item.tone = r.Tone;
        item.flags = Array.Empty<Tuple<string,int?,string>>();
        item.velocity = 100;
        item.volume = 100;
        item.modulation = 0;
        item.preutter = (float)r.Preutter;
        item.overlap = (float)r.Overlap;
        item.offset = r.Offset;
        item.consonant = r.Consonant;
        item.cutoff = -r.Length;
        item.durRequired = r.Required;
        item.tempo = 120;
        item.pitches = Array.Empty<int>();
        return Worldline.Resample(item);
    }
}
