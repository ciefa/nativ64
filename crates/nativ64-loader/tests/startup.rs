//! `nativ64-run` startup errors: the real binary on a tiny PE32+ written to a temporary
//! directory, its environment set on the child only.

use std::path::{Path, PathBuf};
use std::process::Command;

const IMAGE_BASE: u64 = 0x1_4400_0000;
const TEXT_RVA: usize = 0x1000;
const TEXT_RAW: usize = 0x200;
const TEXT_RAW_SIZE: usize = 0x200;
const RELOC: usize = 0x100;

/// What the entry point returns: the exit code of a run.
const EXIT: u8 = 7;

fn put16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

/// `mov eax, EXIT ; ret`.
const RETURN: &[u8] = &[0xB8, EXIT, 0, 0, 0, 0xC3];
/// `jmp $`: never returns.
const SPIN: &[u8] = &[0xEB, 0xFE];

/// One section whose entry is `code`, with an empty relocation block (the preferred base may
/// be taken).
fn build_exe(code: &[u8]) -> Vec<u8> {
    let mut f = vec![0u8; TEXT_RAW + TEXT_RAW_SIZE];
    f[..2].copy_from_slice(b"MZ");
    put32(&mut f, 0x3c, 0x80);
    let nt = 0x80;
    f[nt..nt + 4].copy_from_slice(b"PE\0\0");
    let fh = nt + 4;
    put16(&mut f, fh, 0x8664);
    put16(&mut f, fh + 2, 1);
    put16(&mut f, fh + 16, 240);
    put16(&mut f, fh + 18, 0x22);
    let opt = fh + 20;
    put16(&mut f, opt, 0x20b);
    put32(&mut f, opt + 16, TEXT_RVA as u32);
    put64(&mut f, opt + 24, IMAGE_BASE);
    put32(&mut f, opt + 32, 0x1000);
    put32(&mut f, opt + 36, 0x200);
    put32(&mut f, opt + 56, 0x2000);
    put32(&mut f, opt + 60, 0x200);
    put32(&mut f, opt + 108, 16);
    put32(&mut f, opt + 112 + 5 * 8, (TEXT_RVA + RELOC) as u32);
    put32(&mut f, opt + 112 + 5 * 8 + 4, 8);
    let sh = opt + 240;
    f[sh..sh + 5].copy_from_slice(b".text");
    put32(&mut f, sh + 8, 0x1000);
    put32(&mut f, sh + 12, TEXT_RVA as u32);
    put32(&mut f, sh + 16, TEXT_RAW_SIZE as u32);
    put32(&mut f, sh + 20, TEXT_RAW as u32);
    put32(&mut f, sh + 36, 0xE000_0020);
    let t = &mut f[TEXT_RAW..];
    t[..code.len()].copy_from_slice(code);
    put32(t, RELOC, TEXT_RVA as u32);
    put32(t, RELOC + 4, 8);
    f
}

/// A fresh directory holding the tiny exe as `title.exe`.
fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("nativ64-run-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("title.exe"), build_exe(RETURN)).unwrap();
    d
}

/// Runs `nativ64-run args` with the variables the checks read cleared, then `env` set: the
/// exit code and stderr.
fn run(args: &[&Path], env: &[(&str, &str)]) -> (Option<i32>, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_nativ64-run"));
    c.args(args);
    for v in [
        "WAYLAND_DISPLAY",
        "WAYLAND_SOCKET",
        "NATIV64_WINDOW",
        "NATIV64_GPU_BACKEND",
        "NATIV64_DUMP_FRAMES",
        "NATIV64_PACKAGE_DIRS",
    ] {
        c.env_remove(v);
    }
    c.envs(env.iter().copied());
    let out = c.output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn p(s: &str) -> &Path {
    Path::new(s)
}

#[test]
fn missing_executable() {
    let dir = temp_dir("missing");
    let exe = dir.join("none.exe");
    let (code, err) = run(&[&exe], &[]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.starts_with(&format!(
            "nativ64-run: {}: No such file or directory (os error 2)\n  hint: ",
            exe.display()
        )),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn directory_as_executable() {
    let dir = temp_dir("isdir");
    let (code, err) = run(&[&dir], &[]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.starts_with(&format!(
            "nativ64-run: {}: Is a directory (os error 21)\n  hint: ",
            dir.display()
        )),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_data_dir_is_refused_in_both_modes() {
    let dir = temp_dir("datamissing");
    let (exe, data) = (dir.join("title.exe"), dir.join("none"));
    let want = format!(
        "nativ64-run: --data {}: No such file or directory (os error 2)\n  hint: ",
        data.display()
    );
    for check in [true, false] {
        let mut args = vec![p("--data"), &data, &exe];
        if check {
            args.insert(0, p("--check"));
        }
        let (code, err) = run(&args, &[("NATIV64_WINDOW", "headless")]);
        assert_eq!(code, Some(1), "check={check}: {err}");
        assert!(err.contains(&want), "check={check}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn file_as_data_dir_is_refused() {
    let dir = temp_dir("datafile");
    let exe = dir.join("title.exe");
    let (code, err) = run(&[p("--check"), p("--data"), &exe, &exe], &[]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.starts_with(&format!(
            "nativ64-run: --data {}: Not a directory (os error 20)\n  hint: ",
            exe.display()
        )),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn good_data_dir_is_accepted() {
    let dir = temp_dir("datagood");
    let (code, err) = run(
        &[p("--check"), p("--data"), &dir, &dir.join("title.exe")],
        &[],
    );
    assert_eq!(code, Some(0), "{err}");
    assert!(!err.contains("nativ64-run:"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn stale_package_dir_entry_is_a_warning() {
    let dir = temp_dir("pkgdirs");
    let missing = dir.join("none");
    let list = format!("{}:{}", missing.display(), dir.display());
    let (code, err) = run(
        &[p("--check"), &dir.join("title.exe")],
        &[("NATIV64_PACKAGE_DIRS", &list)],
    );
    assert_eq!(code, Some(0), "{err}");
    assert!(
        err.starts_with(&format!(
            "nativ64-run: NATIV64_PACKAGE_DIRS entry {}: No such file or directory (os error 2); \
             skipped\n  hint: ",
            missing.display()
        )),
        "{err}"
    );
    assert_eq!(err.matches("nativ64-run:").count(), 1, "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn no_wayland_notice_only_when_a_window_was_possible() {
    let dir = temp_dir("window");
    let exe = dir.join("title.exe");
    let notice = "nativ64-run: no window: neither WAYLAND_DISPLAY nor WAYLAND_SOCKET is set, so \
                  the run is headless\n  hint: ";
    // A run: the notice, then the run goes on headless.
    let (code, err) = run(&[&exe], &[]);
    assert_eq!(code, Some(EXIT.into()), "{err}");
    assert!(err.contains(notice), "{err}");
    // Headless asked for, or only a check: silent.
    let (code, err) = run(&[&exe], &[("NATIV64_WINDOW", "headless")]);
    assert_eq!(code, Some(EXIT.into()), "{err}");
    assert!(!err.contains("no window"), "{err}");
    let (code, err) = run(&[p("--check"), &exe], &[]);
    assert_eq!(code, Some(0), "{err}");
    assert!(!err.contains("no window"), "{err}");
    // A compositor that is not there (either variable): the connection fails, the run goes on
    // headless. A WAYLAND_SOCKET that is not a number never becomes a descriptor.
    for var in [
        ("WAYLAND_DISPLAY", "nativ64-test-none"),
        ("WAYLAND_SOCKET", "none"),
    ] {
        let (code, err) = run(&[&exe], &[var]);
        assert_eq!(code, Some(EXIT.into()), "{err}");
        assert!(err.contains("; the run is headless\n  hint: "), "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn vulkan_that_does_not_open_stops_the_run() {
    let dir = temp_dir("vulkan");
    let exe = dir.join("title.exe");
    // Forced Vulkan on a device that does not exist (or no Vulkan at all): refused.
    let (code, err) = run(
        &[&exe],
        &[
            ("NATIV64_WINDOW", "headless"),
            ("NATIV64_GPU_BACKEND", "vulkan"),
            ("NATIV64_GPU", "nativ64-no-such-gpu"),
        ],
    );
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains("nativ64-run: Vulkan is needed to draw: "),
        "{err}"
    );
    assert!(
        err.contains("NATIV64_GPU_BACKEND=null runs without drawing"),
        "{err}"
    );
    // The null backend never opens it.
    let (code, err) = run(
        &[&exe],
        &[
            ("NATIV64_WINDOW", "headless"),
            ("NATIV64_GPU_BACKEND", "null"),
            ("NATIV64_DUMP_FRAMES", "/nonexistent"),
            ("NATIV64_GPU", "nativ64-no-such-gpu"),
        ],
    );
    assert_eq!(code, Some(EXIT.into()), "{err}");
    assert!(!err.contains("Vulkan"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn timeout_says_how_to_change_it() {
    let dir = temp_dir("timeout");
    let exe = dir.join("spin.exe");
    std::fs::write(&exe, build_exe(SPIN)).unwrap();
    let (code, err) = run(
        &[p("--timeout"), p("1"), &exe],
        &[("NATIV64_WINDOW", "headless")],
    );
    assert_eq!(code, Some(124), "{err}");
    assert!(
        err.contains("nativ64: timeout\n  hint: --timeout SECONDS sets it"),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
