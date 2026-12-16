from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from experiments import bundle_pretrain as kit


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = {k:(k+"\n").encode("utf8") for k in kit.BASE}
        self.zip = self.root/"kit.zip"
        self.args = ("smoke","f"*40,self.files)
        kit.pack(self.zip,*self.args)

    def test_exact_manifest_and_reproducibility(self):
        other = self.root/"again.zip"
        kit.pack(other,*self.args)
        self.assertEqual(other.read_bytes(),self.zip.read_bytes())
        directory = self.root/"copy"
        result = kit.verify(self.zip,directory)
        self.assertEqual(set(result["sha256"]),set(kit.BASE))
        for name,raw in self.files.items():
            self.assertEqual((directory/name).read_bytes(),raw)
        with self.assertRaises(FileExistsError):
            kit.verify(self.zip,directory)
        with self.assertRaises(FileExistsError):
            kit.pack(self.zip,*self.args)

    def test_reject_unlisted_or_corrupt(self):
        for case,extra in enumerate(("data/raw/recording.wav",".env","../outside","other.pt")):
            other = self.root/f"{case}.zip"
            with self.assertRaises(ValueError):
                kit.pack(other,"smoke","f"*40,{**self.files,extra:b"ignored"})
            other.write_bytes(self.zip.read_bytes())
            with ZipFile(other,"a") as z:
                z.writestr(extra,b"extra")
            with self.assertRaises(ValueError):
                kit.verify(other,self.root/"no-extract")
        other = self.root/"corrupt.zip"
        with ZipFile(self.zip) as original, ZipFile(other,"w") as z:
            for item in original.infolist():
                data = original.read(item)
                if item.filename=="recipes/smoke.json":
                    data += b" "
                z.writestr(item,data)
        with self.assertRaisesRegex(ValueError,"content"):
            kit.verify(other,self.root/"no-extract")
        self.assertFalse((self.root/"no-extract").exists())

    def test_svs_profile_has_no_training_or_voice_artifacts(self):
        self.assertEqual(len(kit.SVS),len(set(kit.SVS)))
        for file in kit.SVS:
            self.assertTrue(Path(file).parts[0] in {"requirements.txt","utvocal","experiments","tests",
                                                    "recipes","examples","docs"})
            self.assertIn(Path(file).suffix,{".py",".md",".json",".txt",".ust"})
        files = {name:b"test" for name in kit.SVS}
        with self.assertRaises(ValueError):
            kit.metadata("svs","f"*40,dict(files,**{"data/svs-A/manifest.json":b"private"}))
        with self.assertRaises(ValueError):
            kit.metadata("svs","f"*40,dict(files,**{"utvocal/extra.py":b"other"}))
        kit.pack(self.root/"svs.zip","svs","e"*40,files)
        self.assertEqual(kit.verify(self.root/"svs.zip")["profile"],"svs")


if __name__=="__main__":
    unittest.main()
