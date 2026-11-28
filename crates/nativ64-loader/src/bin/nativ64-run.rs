use nativ64_loader::{Image, LoadOptions};
use std::path::PathBuf;
use std::process::ExitCode;

/// `MemAvailable` under which a run warns: about the resident peak of the title it was
/// measured with, reaching its first screens; later peaks are unknown, so it warns and does not
/// refuse. Host memory only: a container or cgroup limit is not seen.
const LOW_MEMORY: u64 = 4 << 30;

/// Prints a startup problem: what is wrong, then what to do.
fn report(what: impl std::fmt::Display, hint: &str) {
    eprintln!("nativ64-run: {what}\n  hint: {hint}");
}

/// Real windows over Wayland when a compositor is set and `NATIV64_WINDOW` is not "headless";
/// otherwise (or when the connection fails) the headless default stays, with a notice unless
/// headless was asked for. True when the Wayland backend is installed.
fn install_window_backend() -> bool {
    if std::env::var("NATIV64_WINDOW").as_deref() == Ok("headless") {
        return false;
    }
    if std::env::var_os("WAYLAND_DISPLAY").is_none() && std::env::var_os("WAYLAND_SOCKET").is_none()
    {
        report(
            "no window: neither WAYLAND_DISPLAY nor WAYLAND_SOCKET is set, so the run is headless",
            "a window needs a Wayland session (X11 is not supported); NATIV64_WINDOW=headless \
             says headless is intended and silences this",
        );
        return false;
    }
    match nativ64_gpu::wsi::wayland::WaylandBackend::new() {
        Ok(b) => {
            nativ64::windowing::set_backend(Box::new(b));
            true
        }
        Err(e) => {
            report(
                format!("{e}; the run is headless"),
                "check that the Wayland compositor is running; NATIV64_WINDOW=headless says \
                 headless is intended",
            );
            false
        }
    }
}

/// False after refusing a `--data` directory that cannot be listed (a mistake to stop on). Such
/// an entry of `NATIV64_PACKAGE_DIRS` is only reported: stale, and the searches skip it.
fn check_data_dirs(data_dirs: &[PathBuf]) -> bool {
    for d in data_dirs {
        if let Err(e) = std::fs::read_dir(d) {
            report(
                format!("--data {}: {e}", d.display()),
                "--data takes a directory you can read: the one that holds the title's package \
                 files",
            );
            return false;
        }
    }
    let list = std::env::var_os("NATIV64_PACKAGE_DIRS").unwrap_or_default();
    for d in nativ64::paths::parse_dir_list(&list.to_string_lossy()) {
        if let Err(e) = std::fs::read_dir(&d) {
            report(
                format!("NATIV64_PACKAGE_DIRS entry {}: {e}; skipped", d.display()),
                "fix or remove that entry of NATIV64_PACKAGE_DIRS",
            );
        }
    }
    true
}

/// Warns when less than [`LOW_MEMORY`] is available; silent when `/proc/meminfo` says nothing.
fn warn_low_memory() {
    let available = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| mem_available(&t));
    if let Some(b) = available.filter(|&b| b < LOW_MEMORY) {
        report(
            format!(
                "only {} GiB of memory is available ({} GiB advised); the kernel may kill the \
                 run without a message",
                gib(b),
                LOW_MEMORY >> 30
            ),
            "close other applications to free memory, or add swap",
        );
    }
}

/// `MemAvailable` of a `/proc/meminfo` text, in bytes (`None` when missing or malformed).
fn mem_available(meminfo: &str) -> Option<u64> {
    let rest = meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let mut f = rest.split_whitespace();
    let (Some(n), Some("kB"), None) = (f.next(), f.next(), f.next()) else {
        return None;
    };
    n.parse::<u64>().ok()?.checked_mul(1024)
}

/// `bytes` in GiB with one decimal, rounded down (just under 4 GiB never shows as 4.0).
fn gib(bytes: u64) -> String {
    let tenths = (u128::from(bytes) * 10) >> 30;
    format!("{}.{}", tenths / 10, tenths % 10)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = args.iter().any(|a| a == "--check");
    let all = args.iter().any(|a| a == "--all");
    let trace_imports = args.iter().any(|a| a == "--trace-imports");
    let mut timeout = 20u32;
    let mut path = None;
    let mut data_dirs: Vec<PathBuf> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--data" {
            match it.next() {
                Some(v) => data_dirs.push(v.into()),
                None => {
                    eprintln!("nativ64-run: --data needs a directory");
                    return ExitCode::from(64);
                }
            }
            continue;
        }
        if a == "--timeout" {
            match it.next().and_then(|v| v.parse().ok()) {
                Some(v) => timeout = v,
                None => {
                    eprintln!("nativ64-run: --timeout needs a number of seconds");
                    return ExitCode::from(64);
                }
            }
        } else if !a.starts_with("--") {
            path = Some(a);
        }
    }
    let Some(path) = path else {
        eprintln!(
            "usage: nativ64-run [--check [--all]] [--timeout SECONDS] [--trace-imports] [--data DIR]... <exe>"
        );
        return ExitCode::from(64);
    };
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) => {
            report(
                format!("{path}: {e}"),
                "the last argument is the title's executable, a file you can read",
            );
            return ExitCode::from(1);
        }
    };
    if !check_data_dirs(&data_dirs) {
        return ExitCode::from(1);
    }
    if !check {
        // Before the image is mapped: the peak behind `LOW_MEMORY` includes it.
        warn_low_memory();
    }
    nativ64::paths::set_extra_package_dirs(data_dirs);
    // DLL search list: the exe's directory first, then the extra package directories.
    let mut search_dirs = vec![std::fs::canonicalize(path)
        .ok()
        .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
        .unwrap_or_else(|| ".".into())];
    search_dirs.extend(nativ64::paths::extra_package_dirs());
    let native_modules = std::env::var("NATIV64_NATIVE_MODULES")
        .map(|v| {
            v.split(',')
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let img = match Image::load(
        &data,
        &LoadOptions {
            trace_imports,
            search_dirs,
            native_modules,
            ..LoadOptions::default()
        },
    ) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("nativ64-run: {path}: {e}");
            return ExitCode::from(1);
        }
    };
    drop(data);
    if !check {
        let window = install_window_backend();
        let full = std::fs::canonicalize(path)
            .map_or_else(|_| path.clone(), |p| p.to_string_lossy().into_owned());
        nativ64::process::set_main_module(img.base() as usize, &full);
        nativ64_loader::fault::install(img.base(), img.size());
        for d in img.dlls() {
            nativ64_loader::fault::register_dll(d.name(), d.base(), d.size());
        }
        nativ64_loader::fault::set_timeout(timeout);
        // A window with nothing to draw it is not a run: check now that the device the
        // backend opens at the first submission opens. Under the timeout, as that opening
        // is: a driver that hangs ends the run instead of holding it.
        if nativ64_gpu::backend::needs_vulkan(window) {
            if let Err(e) = nativ64_gpu::backend::vk::Gpu::open() {
                report(
                    format!("Vulkan is needed to draw: {e}"),
                    "install the Vulkan loader (libvulkan.so.1) and your GPU's Vulkan driver; \
                     nativ64-vkcheck lists what a device lacks; NATIV64_GPU_BACKEND=null runs \
                     without drawing",
                );
                return ExitCode::from(1);
            }
        }
        return match img.run_main() {
            Ok(code) => ExitCode::from(code as u8),
            Err(e) => {
                eprintln!("nativ64-run: {path}: {e}");
                ExitCode::from(1)
            }
        };
    }
    let unresolved: Vec<_> = img.unresolved().collect();
    println!(
        "image base:   {:#x} (preferred {:#x})",
        img.base(),
        img.preferred_base
    );
    println!("entry point:  {:#x}", img.entry_point());
    println!("sections:     {}", img.section_count);
    println!(
        "imports:      {} total, {} resolved, {} unresolved",
        img.imports.len(),
        img.imports.len() - unresolved.len(),
        unresolved.len()
    );
    for i in unresolved.iter().take(if all { usize::MAX } else { 20 }) {
        println!("  unresolved: {}", i.display());
    }
    println!("package DLLs: {}", img.dlls().len());
    for d in img.dlls() {
        println!(
            "  {} at {:#x} ({}), {} imports, {} unresolved",
            d.name(),
            d.base(),
            d.path(),
            d.imports.len(),
            d.unresolved().count()
        );
    }
    // Unresolved imports per module, for the main image and each DLL.
    for (owner, im) in
        std::iter::once(("exe", &img)).chain(img.dlls().iter().map(|d| (d.name(), d)))
    {
        let mut per: std::collections::BTreeMap<&str, usize> = Default::default();
        for i in im.unresolved() {
            *per.entry(i.module.as_str()).or_default() += 1;
        }
        for (m, n) in per {
            println!("  unresolved in {owner}: {m}: {n}");
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_mem_available() {
        let meminfo = "MemTotal:       32765432 kB\n\
                       MemFree:         1234567 kB\n\
                       MemAvailable:    2097152 kB\n\
                       Buffers:          123456 kB\n";
        assert_eq!(mem_available(meminfo), Some(2 << 30));
        // Kernels before 3.14 have no MemAvailable.
        assert_eq!(mem_available("MemTotal: 32765432 kB\n"), None);
        for garbage in [
            "",
            "MemAvailable:",
            "MemAvailable: lots kB",
            "MemAvailable: 12 MB",
            "MemAvailable: -5 kB",
            "MemAvailable: 1 2 kB",
            "MemAvailable: 99999999999999999999 kB",
            "\u{0}\u{1}binary",
        ] {
            assert_eq!(mem_available(garbage), None, "{garbage:?}");
        }
    }

    #[test]
    fn gib_rounds_down() {
        assert_eq!(gib(LOW_MEMORY - 1), "3.9");
        assert_eq!(gib(LOW_MEMORY), "4.0");
        assert_eq!(gib(1900 << 20), "1.8");
    }
}
