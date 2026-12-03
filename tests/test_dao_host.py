import io
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch


if sys.platform == "win32":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demos" / "galagern"))
    import dao_deva_addresses as dao
    import dao_media
    from dao_deva import deva80
    from dao_file_id import file_identity
    from dao_media_gpu import MediaGpu


@unittest.skipUnless(sys.platform == "win32", "requires Windows NTFS and pipes")
class DaoHostTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("YAE_TEST_EXE") and os.environ.get("YAE_TEST_MEDIA_CUDA") == "1",
                         "set YAE_TEST_MEDIA_CUDA=1 for CUDA media parity")
    def test_media_gpu_matches_catalog_order_filters_and_limit(self):
        with sqlite3.connect(":memory:") as db, MediaGpu(db) as gpu, patch.dict(
            os.environ, {"YAE_MEDIA_GPU_EXECUTABLE": os.environ["YAE_TEST_EXE"]}
        ):
            db.executescript(dao.SCHEMA)
            for i in range(32):
                key = bytes([i]) * 32
                name = f"card-{31-i:02}.{'png' if i % 2 else 'mp3'}"
                db.execute("insert into address values (0,?,65,?,?,?)", (i, os.fsencode(name), key, deva80(key)))
            db.commit()
            dao_media.seed(db)
            for query, kind, extension in [("card", None, None), ("CARD", "image", "png"), ("card", "audio", "png")]:
                self.assertEqual(gpu.search(query, kind, extension), dao_media.search(db, query, kind, extension))
            self.assertEqual(gpu.stats(), dao_media.stats(db))

    @unittest.skipUnless(os.environ.get("YAE_TEST_EXE"), "set YAE_TEST_EXE to the built executable")
    def test_portable_cli_looks_up_a_bound_file_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executable = root / "yae.exe"
            shutil.copyfile(os.environ["YAE_TEST_EXE"], executable)
            snapshot, database, media = (root / name for name in ("index.bin", "catalog.db", "test.txt"))
            snapshot.write_bytes(b"DAOFS001" + bytes(4))
            media.write_text("synthetic", encoding="utf-8")
            key = bytes(32)
            volume, file_id = file_identity(str(media))
            with closing(sqlite3.connect(database)) as db, db:
                db.executescript(dao.SCHEMA)
                db.execute("insert into snapshot values (?)", (dao.identity(snapshot.stat()),))
                db.execute("insert into address values (0,0,65,?,?,?)", (b"test", key, deva80(key)))
                db.execute("insert into native_file values (?,?,?,?,0)", (key, volume, file_id, b"test"))
            result = subprocess.run(
                [executable, "galagern", "通盘映", snapshot.name, database.name, "查物寻", deva80(key)],
                cwd=root, capture_output=True, encoding="utf-8", timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(result.stdout.strip().endswith("test.txt"))

    def test_move_reports_commit_when_cache_fails_and_repairs_on_retry(self):
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            source, target = Path(tmp) / "before.txt", Path(tmp) / "after.txt"
            source.write_bytes(b"synthetic data")
            volume, file_id = file_identity(str(source))
            key = bytes(32)
            db.executescript(dao.SCHEMA)
            db.execute("insert into address values (0,0,65,?,?,?)", (b"before", key, deva80(key)))
            db.execute("insert into native_file values (?,?,?,?,0)", (key, volume, file_id, b"before"))
            db.commit()
            request = io.StringIO(dao.json.dumps(["作物迁", deva80(key), str(target)]) + "\n")
            output = io.StringIO()
            with patch.object(dao, "update_path", side_effect=sqlite3.OperationalError("synthetic")), \
                    patch.object(dao.sys, "stdin", request), redirect_stdout(output):
                dao.serve(db)
            result = dao.json.loads(output.getvalue())
            self.assertTrue(result["ok"])
            self.assertEqual(result["warning"]["code"], "path_cache_stale")
            self.assertFalse(source.exists())
            self.assertEqual(file_identity(str(target)), (volume, file_id))

            retry = dao.move_deva(db, deva80(key), str(target))
            self.assertTrue(retry.cache_updated)
            self.assertEqual(result["result"], retry.path)
            self.assertEqual(Path(retry.path).read_bytes(), b"synthetic data")

    def test_media_deadline_discards_worker_and_invalidates_catalog(self):
        with sqlite3.connect(":memory:") as db, MediaGpu(db) as gpu:
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            gpu.worker = proc
            gpu.io = ThreadPoolExecutor(max_workers=1)
            gpu.version = 2
            with patch("dao_media_gpu.REQUEST_TIMEOUT", 0.1):
                with self.assertRaisesRegex(ValueError, "exceeded its deadline"):
                    gpu.exchange((b"\0",), 0)
            self.assertIsNotNone(proc.poll())
            self.assertIsNone(gpu.worker)
            self.assertIsNone(gpu.version)


if __name__ == "__main__":
    unittest.main()
