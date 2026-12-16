"""Conservative mapping of Japanese CV and VCV lyrics for score-only models."""

from .score import hiragana


# One conservative CV spelling per Japanese mora. Ambiguous or unsupported
# names remain available as literal filenames until edited in the local index.
KANA = {}
for spellings,characters in (
    ("a i u e o","あいうえお"),("ka ki ku ke ko","かきくけこ"),("ga gi gu ge go","がぎぐげご"),
    ("sa shi su se so","さしすせそ"),("za ji zu ze zo","ざじずぜぞ"),("ta chi tsu te to","たちつてと"),
    ("da de do","だでど"),("na ni nu ne no","なにぬねの"),("ha hi fu he ho","はひふへほ"),
    ("ba bi bu be bo","ばびぶべぼ"),("pa pi pu pe po","ぱぴぷぺぽ"),("ma mi mu me mo","まみむめも"),
    ("ya yu yo","やゆよ"),("ra ri ru re ro","らりるれろ"),("wa wo n","わをん")):
    KANA.update(zip(spellings.split(),characters,strict=True))
for stem,kana in zip("ky gy sh j ch ny hy by py my ry".split(),"きぎしじちにひびぴみり",strict=True):
    for v,suffix in zip("auo","ゃゅょ",strict=True):
        KANA[stem+v] = kana+suffix
KANA.update(fa="ふぁ",fi="ふぃ",fe="ふぇ",fo="ふぉ",ti="てぃ",di="でぃ",tu="とぅ",du="どぅ",
            tyu="てゅ",she="しぇ",che="ちぇ",je="じぇ",
            wi="うぃ",we="うぇ",ye="いぇ",tsa="つぁ",tsi="つぃ",tse="つぇ",tso="つぉ")


ROMAJI = {v:k for k, v in KANA.items()}


def phones(lyric):
    """Return (initial, nucleus) or None when the spelling is unsupported."""
    text = hiragana(lyric.strip().removeprefix("?")).split()
    if len(text) == 2 and text[0].lower() in ("a", "i", "u", "e", "o", "n", "-"):
        text = text[1:]
    if len(text) != 1:
        return None
    token = ROMAJI.get(text[0], text[0].lower())
    if token not in KANA:
        return None
    if token == "n":
        return "", "N"
    return token[:-1], token[-1]
