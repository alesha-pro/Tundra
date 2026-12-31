"""A Windows engine that cannot load a DLL ends with 0xC0000135 and no message. The start error must name the missing file
(tester report 2026-10-17: cublas64_13.dll was not in the engine component and the app blamed memory)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_deps  # noqa: E402
from serve import loader_diag  # noqa: E402
from serve.server import start_exit_note  # noqa: E402
from test_engine_deps import make_pe  # noqa: E402


class MissingFiles(unittest.TestCase):
    def folder(self, d, *, with_cublas):
        d = Path(d)
        (d / "strata.exe").write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll"]))
        (d / "strata_kq.dll").write_bytes(make_pe(["KERNEL32.dll"]))
        if with_cublas:
            (d / "cublas64_13.dll").write_bytes(make_pe(["cublasLt64_13.dll", "KERNEL32.dll"]))
            (d / "cublasLt64_13.dll").write_bytes(make_pe(["KERNEL32.dll"]))
        return d / "strata.exe"

    def test_reader_matches_the_packaging_reader(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.folder(d, with_cublas=True)
            self.assertEqual(loader_diag.pe_imports(exe), binary_deps.pe_imports(exe))

    def test_names_the_missing_dll(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            exe = self.folder(d, with_cublas=False)
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            self.assertEqual(loader_diag.missing_files(exe, [Path(sysdir)]), ["cublas64_13.dll"])

    def test_transitive_import_is_named(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            exe = self.folder(d, with_cublas=True)
            (exe.parent / "cublasLt64_13.dll").unlink()
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            self.assertEqual(loader_diag.missing_files(exe, [Path(sysdir)]), ["cublasLt64_13.dll"])

    def test_complete_folder_names_nothing(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            exe = self.folder(d, with_cublas=True)
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            self.assertEqual(loader_diag.missing_files(exe, [Path(sysdir)]), [])

    def test_unreadable_file_never_raises(self):
        self.assertEqual(loader_diag.missing_files(Path("no-such-folder") / "strata.exe"), [])

    def test_start_note_only_for_the_loader_status(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.folder(d, with_cublas=False)
            note = start_exit_note(0xC0000135, exe)
            self.assertIn("0xC0000135", note)
            self.assertIn("cublas64_13.dll", note)
            self.assertIn("Reinstall the engine in Settings > Engine", note)
            self.assertNotIn("cublas64_13.dll", start_exit_note(1, exe))
            self.assertNotIn("missing a file", start_exit_note(0xC0000135, None))


class LinuxCuda12Diagnostics(unittest.TestCase):
    def test_discovers_nvidia_cu12_wheel_and_toolkit_dirs_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            site_dir = root / "site-packages"
            rt_dir = site_dir / "nvidia" / "cuda_runtime" / "lib"
            blas_dir = site_dir / "nvidia" / "cublas" / "lib"
            tk_dir = root / "cuda-12.8" / "lib64"
            empty_dir = root / "empty"
            for folder in (rt_dir, blas_dir, tk_dir, empty_dir):
                folder.mkdir(parents=True)
            (rt_dir / "libcudart.so.12").write_bytes(b"")
            (blas_dir / "libcublas.so.12").write_bytes(b"")
            (tk_dir / "libcublasLt.so.12").write_bytes(b"")

            found = loader_diag.linux_cuda12_lib_dirs(
                extra_dirs=[empty_dir],
                site_dirs=[site_dir],
                toolkit_dirs=[tk_dir],
            )
            self.assertEqual(found, [str(rt_dir), str(blas_dir), str(tk_dir)])

            env = loader_diag.with_linux_cuda12_env(
                {"LD_LIBRARY_PATH": f"/custom/lib:{rt_dir}"},
                extra_dirs=[empty_dir],
                site_dirs=[site_dir],
                toolkit_dirs=[tk_dir],
            )
            self.assertEqual(
                env["LD_LIBRARY_PATH"],
                f"/custom/lib:{rt_dir}:{blas_dir}:{tk_dir}",
            )

    def test_missing_cuda12_libs_and_arch_cuda13_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sysdir = root / "usr_lib"
            sysdir.mkdir()
            # Arch Linux CUDA 13 has .so.13, not .so.12.
            (sysdir / "libcudart.so.13").write_bytes(b"")
            (sysdir / "libcublas.so.13").write_bytes(b"")
            missing = loader_diag.missing_linux_cuda12_libs(
                env={"LD_LIBRARY_PATH": ""},
                site_dirs=[],
                toolkit_dirs=[],
                system_dirs=[sysdir],
                ldconfig_output="libcudart.so.13 (libc6,x86-64) => /usr/lib/libcudart.so.13\n",
            )
            self.assertEqual(missing, ["libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"])

            note_127 = loader_diag.linux_loader_note(
                127,
                env={"LD_LIBRARY_PATH": ""},
                site_dirs=[],
                toolkit_dirs=[],
                system_dirs=[sysdir],
                ldconfig_output="",
            )
            self.assertIn("libcudart.so.12", note_127)
            self.assertIn("nvidia-cuda-runtime-cu12 nvidia-cublas-cu12", note_127)
            self.assertIn("LD_LIBRARY_PATH", note_127)

            note_log = loader_diag.linux_loader_note(
                None,
                "tundra: error while loading shared libraries: libcublas.so.12: cannot open shared object file",
            )
            self.assertIn("libcublas.so.12", note_log)
            self.assertIn("nvidia-cuda-runtime-cu12 nvidia-cublas-cu12", note_log)

            # CUDA 13 SONAME and patch-level filenames must NOT be mislabeled as exact CUDA 12 SONAMEs.
            for non_match in ("libcublas.so.13", "libcudart.so.12.1", "libcublas.so.120"):
                self.assertEqual(
                    loader_diag.linux_loader_note(
                        None,
                        f"tundra: error while loading shared libraries: {non_match}: cannot open shared object file",
                    ),
                    "",
                )

            # ldconfig -p cache matching must compare exact first-field SONAMEs (libcublas.so.120 != libcublas.so.12).
            self.assertEqual(
                loader_diag.missing_linux_cuda12_libs(
                    env={"LD_LIBRARY_PATH": ""},
                    site_dirs=[],
                    toolkit_dirs=[],
                    system_dirs=[sysdir],
                    ldconfig_output=(
                        "\tlibcublas.so.120 (libc6,x86-64) => /usr/lib/libcublas.so.120\n"
                        "\tlibcudart.so.12.1 (libc6,x86-64) => /usr/lib/libcudart.so.12.1\n"
                    ),
                ),
                ["libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"],
            )

            # Empty colon fields in LD_LIBRARY_PATH are always stripped, even with no discovered CUDA dirs.
            cleaned = loader_diag.with_linux_cuda12_env(
                {"LD_LIBRARY_PATH": ":/custom/a::/custom/b:/custom/a:"},
                site_dirs=[],
                toolkit_dirs=[],
            )
            self.assertEqual(cleaned["LD_LIBRARY_PATH"], "/custom/a:/custom/b")

            all_empty = loader_diag.with_linux_cuda12_env(
                {"LD_LIBRARY_PATH": "::"},
                site_dirs=[],
                toolkit_dirs=[],
            )
            self.assertNotIn("LD_LIBRARY_PATH", all_empty)

            # When all CUDA 12 libs are present in ldconfig, nothing is reported.
            ok_cache = "libcudart.so.12 => /lib\nlibcublas.so.12 => /lib\nlibcublasLt.so.12 => /lib\n"
            self.assertEqual(
                loader_diag.missing_linux_cuda12_libs(
                    env={"LD_LIBRARY_PATH": ""},
                    site_dirs=[],
                    toolkit_dirs=[],
                    system_dirs=[sysdir],
                    ldconfig_output=ok_cache,
                ),
                [],
            )
            self.assertEqual(
                loader_diag.linux_loader_note(
                    127,
                    env={"LD_LIBRARY_PATH": ""},
                    site_dirs=[],
                    toolkit_dirs=[],
                    system_dirs=[sysdir],
                    ldconfig_output=ok_cache,
                ),
                "",
            )


if __name__ == "__main__":
    unittest.main()
