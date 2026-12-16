// Headless UTvTU host inputs. Reflection is confined to this test fixture.
// Construct a real PhraseSource snapshot without initializing the application,
// user preferences, track services, phonemizers or voicebank directories.
using System;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using OpenUtau.Core;
using OpenUtau.Core.Pipeline;
using OpenUtau.Core.Render;
using OpenUtau.Core.Ustx;

internal static class Fixture {
    static T Bare<T>() => (T)RuntimeHelpers.GetUninitializedObject(typeof(T));

    static T Snapshot<T>(params object[] args) =>
        (T)Activator.CreateInstance(typeof(T), BindingFlags.Instance | BindingFlags.NonPublic,
            binder: null, args, culture: null);

    static void Put<T>(T instance, string name, object value) =>
        typeof(T).GetField(name).SetValue(instance, value);

    // The offset in the part is deliberately different from the part start.
    // The first example begins at tick zero, with negative preutterance.
    public const int Leading = 120;
    public const int Width = 480;
    public const int Edit = 7 * Width;

    public static RenderPhrase Build(int start, int[] deviation = null) {
        const string labels = "かみそらのうたえ";
        int[] midi = [60, 62, 64, 67, 69, 65, 62, 64];
        int offset = Math.Min(35, start);
        int part = start - offset;
        var project = Bare<UProject>();
        project.timeSignatures = [new UTimeSignature(0, 4, 4)];
        project.tempos = [new UTempo(0, 120), new UTempo(start + 4 * Width, 80)];
        var axis = new TimeAxis();
        axis.BuildSegments(project);

        var notes = new NoteSource[midi.Length];
        var phones = new PhonemeSource[midi.Length];
        for (int i = 0; i < midi.Length; ++i) {
            var note = Bare<UNote>();
            note.lyric = labels[i].ToString();
            note.tone = midi[i];
            note.position = offset + i * Width;
            note.duration = note.ExtendedDuration = Width;
            note.pitch = new UPitch();
            note.vibrato = Bare<UVibrato>();
            notes[i] = Snapshot<NoteSource>(i, note, axis, part, i-1,
                i+1 == midi.Length ? -1 : i+1, -1);
            phones[i] = Snapshot<PhonemeSource>(notes[i], axis, part, note.lyric);
        }
        Put(phones[0], "Leading", Leading);
        Put(phones[0], "Preutter", axis.MsBetweenTickPos(start-Leading, start));
        CurveSource[] curves = [];
        if (deviation != null) {
            if (deviation.Length != (midi.Length * Width + Leading)/5 + 1)
                throw new ArgumentException("Wrong PITD length");
            var xs = Enumerable.Range(0, deviation.Length).Select(i => offset-Leading+i*5).ToArray();
            curves = [Snapshot<CurveSource>("pitd", xs, deviation, 0, -1200f, false)];
        }
        var source = Bare<PhraseSource>();
        Put(source, "PartPosition", part);
        Put(source, "Axis", axis);
        Put(source, "Notes", notes);
        Put(source, "Phonemes", phones);
        Put(source, "Curves", curves);
        Put(source, "CurveDescriptors", Array.Empty<UExpressionDescriptor>());
        Put(source, "PhraseGroups", new[] { (0, notes.Length) });
        return source.BuildPhrases().Single();
    }
}
