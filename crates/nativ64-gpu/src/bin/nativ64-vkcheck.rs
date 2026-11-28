//! Says whether this machine's Vulkan loader, drivers and devices meet nativ64's needs: for each
//! device, one line per check `Gpu::open` makes and per optional feature it uses, the device it
//! would use, then the verdict of `Gpu::open` itself, with a warning when that device renders on
//! the CPU. The exit status is decided in `exit_code`; 64 on a bad argument.

use ash::vk;
use nativ64_gpu::backend::vk::{Check, DeviceReport, Gpu, Support, Survey, VkError};
use std::io::Write;
use std::process::ExitCode;

const USAGE: &str = "\
usage: nativ64-vkcheck
Prints, for each Vulkan device, every check nativ64 makes on it and the optional features it
uses, then opens the device nativ64 would use. NATIV64_GPU=<index or name part> selects the
devices as it does for nativ64. Exit status: 0 when the device opens (even a CPU one), 1 when
not, 64 on a bad argument.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {}
        [a] if a == "--help" || a == "-h" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(64);
        }
    }
    let over = std::env::var("NATIV64_GPU").ok();
    let survey = match Gpu::survey(over.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", failure(&e));
            return ExitCode::from(exit_code(Verdict::Fail));
        }
    };
    print!("{}", survey_text(&survey, over.as_deref()));
    // Out before `Gpu::open` logs the devices it skips to stderr, just above the result.
    let _ = std::io::stdout().flush();
    // The verdict is the runtime's own: open the device as nativ64 does.
    let opened = Gpu::open().map(|g| g.name().to_string());
    let (verdict, text) = ending(&survey, &opened);
    print!("{text}");
    ExitCode::from(exit_code(verdict))
}

/// How a run ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    /// `Gpu::open` opened a GPU.
    Pass,
    /// `Gpu::open` opened a CPU device: the runtime starts, far too slowly for a title.
    CpuOnly,
    /// No loader, no instance, or `Gpu::open` failed.
    Fail,
}

/// The exit status of each verdict: whether the runtime would start.
fn exit_code(v: Verdict) -> u8 {
    match v {
        Verdict::Pass | Verdict::CpuOnly => 0,
        Verdict::Fail => 1,
    }
}

/// The one line for a survey that stopped before the devices (no loader, no instance).
fn failure(e: &VkError) -> String {
    match e {
        VkError::Load(why) => row("FAIL", &format!("Vulkan loader: {why}")),
        _ => row("FAIL", &format!("Vulkan instance: {e}")),
    }
}

/// A check line: its status in a column, then what it is about.
fn row(status: &str, text: &str) -> String {
    format!("{status:<12}{text}")
}

/// The loader, the instance and every device of `s`, one line per check. `over` is
/// `NATIV64_GPU`.
fn survey_text(s: &Survey, over: Option<&str>) -> String {
    let wsi = if s.window { "present" } else { "missing" };
    let mut out = vec![
        row(
            "pass",
            &format!("Vulkan loader {}", version(s.loader_version)),
        ),
        row(
            "optional",
            &format!("VK_KHR_surface + VK_KHR_wayland_surface: {wsi}"),
        ),
    ];
    if let Some(o) = over {
        let list: Vec<String> = s.order.iter().map(|i| i.to_string()).collect();
        out.push(match list.len() {
            0 => format!("NATIV64_GPU={o} matches no device"),
            1 => format!("NATIV64_GPU={o} matches device {}", list[0]),
            _ => format!("NATIV64_GPU={o} matches devices {}", list.join(", ")),
        });
    }
    if s.devices.is_empty() {
        out.push("no Vulkan device present".into());
    }
    let pick = s.pick();
    for d in &s.devices {
        let mark = if pick == Some(d.index) {
            "  <- nativ64 would use this one"
        } else if !s.order.contains(&d.index) {
            "  (not matched by NATIV64_GPU)"
        } else {
            ""
        };
        out.push(format!(
            "device {}: {} ({}){mark}",
            d.index,
            d.name,
            type_name(d.device_type)
        ));
        out.push(format!(
            "  driver: {}, Vulkan {}",
            driver(d),
            version(d.api_version)
        ));
        for (i, (size, local)) in d.heaps.iter().enumerate() {
            let local = if *local { ", device-local" } else { "" };
            out.push(format!("  heap {i}: {} MiB{local}", size >> 20));
        }
        // The features not read below Vulkan 1.3 take one line, where the first one would be.
        let unread = |c: &&Check| c.support == Support::NotChecked;
        let first_unread = d.checks.iter().position(|c| unread(&c));
        for (i, c) in d.checks.iter().enumerate() {
            if Some(i) == first_unread {
                let n = d.checks.iter().filter(unread).count();
                let text = format!("{n} features: not read below Vulkan 1.3");
                out.push(format!("  {}", row("not checked", &text)));
            }
            if !unread(&c) {
                out.push(format!("  {}", check_line(c)));
            }
        }
        out.push(match d.refusal() {
            None => "  verdict: usable".into(),
            Some(why) => format!("  verdict: not usable, {why}"),
        });
    }
    out.join("\n") + "\n"
}

/// The verdict of `Gpu::open` (`opened`: the name of the device it opened) and its lines: when
/// that device is a CPU one, warnings naming the GPUs refused, then the result.
fn ending(s: &Survey, opened: &Result<String, VkError>) -> (Verdict, String) {
    let cpu = |d: &DeviceReport| d.device_type == vk::PhysicalDeviceType::CPU;
    match opened {
        Err(e) => (Verdict::Fail, format!("result: FAIL, {e}\n")),
        Ok(name) if s.devices.iter().any(|d| d.name == *name && cpu(d)) => {
            let mut out =
                vec!["warning: software rendering on the CPU, far too slow to run a title".into()];
            for d in s.devices.iter().filter(|d| !cpu(d)) {
                if let Some(why) = d.refusal() {
                    out.push(format!(
                        "warning: device {} refused, {}: {why}",
                        d.index, d.name
                    ));
                }
            }
            out.push(format!("result: pass (CPU only), nativ64 opened {name}"));
            (Verdict::CpuOnly, out.join("\n") + "\n")
        }
        Ok(name) => (
            Verdict::Pass,
            format!("result: pass, nativ64 opened {name}\n"),
        ),
    }
}

/// One check: pass, FAIL or not checked and its name, or for an optional one, its state.
fn check_line(c: &Check) -> String {
    let (status, state) = match c.support {
        Support::Present => ("pass", "present"),
        Support::Missing => ("FAIL", "missing"),
        Support::NotChecked => ("not checked", "not checked"),
    };
    if c.required {
        row(status, c.name)
    } else {
        row("optional", &format!("{}: {state}", c.name))
    }
}

/// `major.minor.patch` of a Vulkan version.
fn version(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

/// The driver's name and version text (devices below Vulkan 1.2 do not say).
fn driver(d: &DeviceReport) -> String {
    match &d.driver {
        Some((name, info)) if !name.is_empty() => format!("{name} {info}").trim_end().into(),
        _ => "unknown".into(),
    }
}

fn type_name(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "CPU",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64_gpu::backend::vk::CheckKind;

    fn check(name: &'static str, kind: CheckKind, required: bool, support: Support) -> Check {
        Check {
            name,
            kind,
            required,
            support,
        }
    }

    /// A discrete device that lacks `depthClamp`, a Vulkan 1.1 integrated one, and a CPU one
    /// that has everything.
    fn survey(order: Vec<usize>) -> Survey {
        use CheckKind::*;
        use Support::*;
        let dev = |index, name: &str, device_type, api_version, driver, checks| DeviceReport {
            index,
            name: name.into(),
            device_type,
            api_version,
            driver,
            heaps: vec![(8 << 30, true), (16 << 30, false)],
            checks,
        };
        Survey {
            loader_version: vk::make_api_version(0, 1, 4, 300),
            window: true,
            devices: vec![
                dev(
                    0,
                    "Big GPU",
                    vk::PhysicalDeviceType::DISCRETE_GPU,
                    vk::make_api_version(0, 1, 3, 280),
                    Some(("Vendor".into(), "1.2.3".into())),
                    vec![
                        check("Vulkan 1.3", Version, true, Present),
                        check("depthClamp", Feature, true, Missing),
                        check("graphics+compute queue", Queue, true, Present),
                        check("geometryShader", Feature, false, Present),
                    ],
                ),
                dev(
                    1,
                    "Old GPU",
                    vk::PhysicalDeviceType::INTEGRATED_GPU,
                    vk::make_api_version(0, 1, 1, 0),
                    None,
                    vec![
                        check("Vulkan 1.3", Version, true, Missing),
                        check("depthClamp", Feature, true, NotChecked),
                        check("graphics+compute queue", Queue, true, Present),
                        check("geometryShader", Feature, false, NotChecked),
                    ],
                ),
                dev(
                    2,
                    "llvmpipe",
                    vk::PhysicalDeviceType::CPU,
                    vk::make_api_version(0, 1, 4, 0),
                    Some(("llvmpipe".into(), String::new())),
                    vec![
                        check("Vulkan 1.3", Version, true, Present),
                        check("VK_EXT_memory_budget", Extension, false, Missing),
                    ],
                ),
            ],
            order,
        }
    }

    #[test]
    fn report_lists_every_check_and_warns_on_cpu_only() {
        let s = survey(vec![0, 1, 2]);
        let (verdict, ending) = ending(&s, &Ok("llvmpipe".into()));
        assert_eq!(verdict, Verdict::CpuOnly);
        assert_eq!(
            survey_text(&s, None) + &ending,
            "\
pass        Vulkan loader 1.4.300
optional    VK_KHR_surface + VK_KHR_wayland_surface: present
device 0: Big GPU (discrete)
  driver: Vendor 1.2.3, Vulkan 1.3.280
  heap 0: 8192 MiB, device-local
  heap 1: 16384 MiB
  pass        Vulkan 1.3
  FAIL        depthClamp
  pass        graphics+compute queue
  optional    geometryShader: present
  verdict: not usable, feature depthClamp missing
device 1: Old GPU (integrated)
  driver: unknown, Vulkan 1.1.0
  heap 0: 8192 MiB, device-local
  heap 1: 16384 MiB
  FAIL        Vulkan 1.3
  not checked 2 features: not read below Vulkan 1.3
  pass        graphics+compute queue
  verdict: not usable, Vulkan 1.3 missing
device 2: llvmpipe (CPU)  <- nativ64 would use this one
  driver: llvmpipe, Vulkan 1.4.0
  heap 0: 8192 MiB, device-local
  heap 1: 16384 MiB
  pass        Vulkan 1.3
  optional    VK_EXT_memory_budget: missing
  verdict: usable
warning: software rendering on the CPU, far too slow to run a title
warning: device 0 refused, Big GPU: feature depthClamp missing
warning: device 1 refused, Old GPU: Vulkan 1.3 missing
result: pass (CPU only), nativ64 opened llvmpipe
"
        );
    }

    #[test]
    fn ending_follows_what_opened() {
        let mut s = survey(vec![0, 1, 2]);
        s.devices[0].checks[1].support = Support::Present;
        let (verdict, text) = ending(&s, &Ok("Big GPU".into()));
        assert_eq!(verdict, Verdict::Pass);
        assert_eq!(text, "result: pass, nativ64 opened Big GPU\n");

        // A machine with only a CPU device (CI) is warned too, with no GPU to name.
        s.devices.drain(..2);
        let (verdict, text) = ending(&s, &Ok("llvmpipe".into()));
        assert_eq!(verdict, Verdict::CpuOnly);
        assert_eq!(
            text.lines().filter(|l| l.starts_with("warning:")).count(),
            1
        );

        let e = VkError::NoDevice("Big GPU: feature depthClamp missing".into());
        let (verdict, text) = ending(&s, &Err(e));
        assert_eq!(verdict, Verdict::Fail);
        assert_eq!(
            text,
            "result: FAIL, no usable Vulkan device: Big GPU: feature depthClamp missing\n"
        );
    }

    #[test]
    fn report_follows_the_override() {
        let s = survey(vec![0, 1]);
        let text = survey_text(&s, Some("gpu"));
        assert!(
            text.contains("\nNATIV64_GPU=gpu matches devices 0, 1\n"),
            "{text}"
        );
        assert!(text.contains("\ndevice 2: llvmpipe (CPU)  (not matched by NATIV64_GPU)\n"));
        assert!(!text.contains("would use"));

        let text = survey_text(&survey(vec![]), Some("nomatch"));
        assert!(
            text.contains("\nNATIV64_GPU=nomatch matches no device\n"),
            "{text}"
        );
        assert!(!text.contains("would use"));

        let mut s = survey(vec![]);
        s.devices.clear();
        assert!(survey_text(&s, None).ends_with("\nno Vulkan device present\n"));
    }
}
