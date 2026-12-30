import contextlib
import io
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_notebooks as rn  # noqa: E402

MEMBERS = [("a.csv", "aaa"), ("sub/b.csv", "bbbb")]


class Prepare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.zip, self.dest = self.tmp / "x.zip", self.tmp / "dest"

    def archive(self, members=MEMBERS):
        with warnings.catch_warnings(), zipfile.ZipFile(self.zip, "w") as zf:
            warnings.simplefilter("ignore")  # duplicate names
            for name, text in members:
                zf.writestr(name, text)

    def put(self, name, text):
        path = self.dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def prepare(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = rn.prepare({"archives": [{"path": str(self.zip), "dest": str(self.dest)}]})
        return ok, out.getvalue()

    def files(self):
        return {p.relative_to(self.dest).as_posix(): p.read_text() for p in self.dest.rglob("*") if p.is_file()}

    def test_extracts_missing_members_and_keeps_extra_files(self):
        self.archive()
        self.put("a.csv", "XYZ")  # same size: kept as it is
        self.put("mine.txt", "user")
        ok, out = self.prepare()
        self.assertTrue(ok, out)
        self.assertIn("extracted 1 files", out)
        self.assertEqual(self.files(), {"a.csv": "XYZ", "sub/b.csv": "bbbb", "mine.txt": "user"})
        ok, out = self.prepare()
        self.assertTrue(ok)
        self.assertIn("already present", out)

    def test_empty_destination_gets_everything(self):
        self.archive()
        self.assertTrue(self.prepare()[0])
        self.assertEqual(self.files(), dict(MEMBERS))

    def assert_fails_without_writing(self, named, members=MEMBERS):
        self.archive(members)
        before = sorted(self.tmp.rglob("*"))
        ok, out = self.prepare()
        self.assertFalse(ok, out)
        self.assertIn("FAILED", out)
        self.assertIn(named, out)
        self.assertEqual(sorted(self.tmp.rglob("*")), before)

    # the bad member comes last: the good ones before it must not be written
    def test_size_differs(self):
        self.put("sub/b.csv", "truncat")
        self.assert_fails_without_writing("b.csv")

    def test_non_file_in_place_of_a_member(self):
        (self.dest / "sub" / "b.csv").mkdir(parents=True)
        self.assert_fails_without_writing("b.csv")

    def test_file_in_place_of_a_directory(self):
        self.put("sub", "user")
        self.assert_fails_without_writing("sub")

    def test_unsafe_path(self):
        self.assert_fails_without_writing("../evil", MEMBERS + [("../evil", "x")])

    def test_duplicate_target(self):
        self.assert_fails_without_writing("./a.csv", MEMBERS + [("./a.csv", "x")])

    def test_member_both_file_and_directory(self):
        self.assert_fails_without_writing("a.csv", MEMBERS + [("a.csv/c", "x")])

    def test_never_overwrites_and_removes_temporary(self):
        self.archive()
        real = rn.os.link

        def link(src, dst):
            Path(dst).write_text("appeared meanwhile")
            real(src, dst)

        with mock.patch.object(rn.os, "link", link):
            ok, out = self.prepare()
        self.assertFalse(ok)
        self.assertIn("a.csv", out)
        self.assertEqual(self.files(), {"a.csv": "appeared meanwhile"})

    def test_temporary_removed_on_write_error(self):
        self.archive()
        with mock.patch.object(rn.os, "link", side_effect=OSError("disk")):
            self.assertFalse(self.prepare()[0])
        self.assertEqual(self.files(), {})

    def test_archive_absent(self):
        for setup in (lambda: None, self.dest.mkdir):
            setup()
            ok, out = self.prepare()
            self.assertFalse(ok)
            self.assertIn("BLOCKED", out)
        self.put("a.csv", "x")
        ok, out = self.prepare()
        self.assertTrue(ok)
        self.assertIn("not verified", out)


if __name__ == "__main__":
    unittest.main()
