//! Physical device choice and the `Gpu` (device + one graphics/compute queue).
//!
//! Order: discrete, integrated, virtual, CPU (llvmpipe). `NATIV64_GPU` is an index into the
//! enumeration or a case-insensitive part of the device name. A device must offer Vulkan 1.3
//! (dynamic rendering, the extended dynamic state of 1.3, demote to helper invocation),
//! `VK_EXT_external_memory_host`, buffer device address, timeline semaphores, 64-bit integers,
//! draw parameters, formatless storage image reads and writes (compute, chunk 10c)
//! and the descriptor indexing the bindless set needs (update after bind,
//! partially bound, runtime arrays, non-uniform indexing of sampled and storage images); the
//! refusal names the first missing feature (chunk 10). It is the first required row of
//! `checks` that fails, and `Gpu::survey` reports the same rows to `nativ64-vkcheck`; the
//! optional rows there only mirror what `create_device` enables, kept in step by hand.

use super::{instance, log_once, vk_try, Result, VkError};
use ash::{ext::external_memory_host, ext::memory_budget, khr, vk, Device, Entry, Instance};
use std::ffi::CStr;
use std::sync::Mutex;

pub struct Gpu {
    pub(super) device: Device,
    pub(super) ext_host: external_memory_host::Device,
    pub(super) queue: Mutex<vk::Queue>,
    pub(super) queue_family: u32,
    pub(super) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(super) import_align: usize,
    pub(super) phys: vk::PhysicalDevice,
    /// `VK_KHR_surface` and `VK_KHR_wayland_surface` are enabled on the instance.
    pub(super) wsi_instance: bool,
    /// `VK_KHR_swapchain` is enabled on the device.
    pub(super) wsi_device: bool,
    pub(super) entry: Entry,
    name: String,
    pub(super) instance: Instance,
    /// Sampler and texture features optional in Vulkan (chunk 10b).
    pub(super) caps: Caps,
    /// `VK_EXT_memory_budget` is enabled on the device.
    memory_budget: bool,
    /// Command pool, buffer and fence `submit_once` reuses (created on first use).
    submit: Mutex<Option<SubmitState>>,
}

struct SubmitState {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

/// Optional features the images and samplers of the replay use when they are there.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Caps {
    /// `samplerAnisotropy`: the largest ratio the device filters with (None: off).
    pub max_anisotropy: Option<f32>,
    /// `samplerMirrorClampToEdge` (core 1.2).
    pub mirror_clamp: bool,
    /// `textureCompressionBC`.
    pub bc: bool,
    /// `geometryShader`: the rectangle lists need it (chunk 10b).
    pub geometry: bool,
}

/// The features of a device we look at, as the 1.0 struct and the 1.1 to 1.3 ones.
#[derive(Default)]
struct Features {
    core: vk::PhysicalDeviceFeatures,
    f11: vk::PhysicalDeviceVulkan11Features<'static>,
    f12: vk::PhysicalDeviceVulkan12Features<'static>,
    f13: vk::PhysicalDeviceVulkan13Features<'static>,
}

impl Features {
    fn query(instance: &Instance, phys: vk::PhysicalDevice) -> Features {
        let mut f = Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f.f11)
            .push_next(&mut f.f12)
            .push_next(&mut f.f13);
        // SAFETY: query on a physical device of this instance.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };
        f.core = f2.features;
        f
    }

    /// The features `Gpu::open` refuses a device without, in the order of the refusal.
    fn required(&self) -> [(vk::Bool32, &'static str); 18] {
        [
            (self.core.shader_int64, "shaderInt64"),
            (
                self.core.shader_storage_image_read_without_format,
                "shaderStorageImageReadWithoutFormat",
            ),
            (
                self.core.shader_storage_image_write_without_format,
                "shaderStorageImageWriteWithoutFormat",
            ),
            (self.core.depth_clamp, "depthClamp"),
            (self.core.independent_blend, "independentBlend"),
            (self.f11.shader_draw_parameters, "shaderDrawParameters"),
            (self.f12.buffer_device_address, "buffer device address"),
            (self.f12.timeline_semaphore, "timeline semaphores"),
            (self.f12.descriptor_indexing, "descriptorIndexing"),
            (self.f12.runtime_descriptor_array, "runtimeDescriptorArray"),
            (
                self.f12.descriptor_binding_partially_bound,
                "descriptorBindingPartiallyBound",
            ),
            (
                self.f12.descriptor_binding_sampled_image_update_after_bind,
                "descriptorBindingSampledImageUpdateAfterBind",
            ),
            (
                self.f12.descriptor_binding_storage_image_update_after_bind,
                "descriptorBindingStorageImageUpdateAfterBind",
            ),
            (
                self.f12.shader_sampled_image_array_non_uniform_indexing,
                "shaderSampledImageArrayNonUniformIndexing",
            ),
            (
                self.f12.shader_storage_image_array_non_uniform_indexing,
                "shaderStorageImageArrayNonUniformIndexing",
            ),
            (self.f13.dynamic_rendering, "dynamicRendering"),
            (self.f13.synchronization2, "synchronization2"),
            (
                self.f13.shader_demote_to_helper_invocation,
                "shaderDemoteToHelperInvocation",
            ),
        ]
    }

    /// The features `create_device` enables when the device has them.
    fn optional(&self) -> [(vk::Bool32, &'static str); 8] {
        [
            (self.core.shader_clip_distance, "shaderClipDistance"),
            (self.core.sample_rate_shading, "sampleRateShading"),
            (self.core.fill_mode_non_solid, "fillModeNonSolid"),
            (self.core.depth_bounds, "depthBounds"),
            (self.core.sampler_anisotropy, "samplerAnisotropy"),
            (self.core.texture_compression_bc, "textureCompressionBC"),
            (self.core.geometry_shader, "geometryShader"),
            (
                self.f12.sampler_mirror_clamp_to_edge,
                "samplerMirrorClampToEdge",
            ),
        ]
    }
}

/// Whether a device has what a check asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    Present,
    Missing,
    /// Not queried: the feature structs are only read on a Vulkan 1.3 device.
    NotChecked,
}

/// What a check looks at, which also words its refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckKind {
    /// The device's Vulkan version.
    Version,
    Extension,
    Feature,
    Queue,
}

/// One thing `Gpu::open` requires of a device, or uses when the device has it (optional).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    pub name: &'static str,
    pub kind: CheckKind,
    pub required: bool,
    pub support: Support,
}

impl Check {
    /// How `Gpu::open` words the refusal of a device that fails this check.
    fn refusal(&self) -> String {
        match self.kind {
            CheckKind::Version | CheckKind::Extension => format!("{} missing", self.name),
            CheckKind::Feature => format!("feature {} missing", self.name),
            CheckKind::Queue => format!("no {}", self.name),
        }
    }
}

/// The refusal of the first required check that is not present (None: the device is usable).
fn refusal(checks: &[Check]) -> Option<String> {
    checks
        .iter()
        .find(|c| c.required && c.support != Support::Present)
        .map(Check::refusal)
}

/// Every check `Gpu::open` makes on `phys`: the required ones in the order of the refusal, then
/// the optional ones `create_device` enables when present; and the graphics+compute queue
/// family. Below Vulkan 1.3 the feature structs are not queried: those checks are `NotChecked`.
fn checks(instance: &Instance, phys: vk::PhysicalDevice) -> (Vec<Check>, Option<u32>) {
    // SAFETY: queries on a physical device of this instance.
    let (p, exts, families) = unsafe {
        (
            instance.get_physical_device_properties(phys),
            instance
                .enumerate_device_extension_properties(phys)
                .unwrap_or_default(),
            instance.get_physical_device_queue_family_properties(phys),
        )
    };
    let v13 = p.api_version >= vk::API_VERSION_1_3;
    let f = if v13 {
        Features::query(instance, phys)
    } else {
        Features::default()
    };
    let family = families
        .iter()
        .position(|q| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })
        .map(|i| i as u32);
    let support = |have| {
        if have {
            Support::Present
        } else {
            Support::Missing
        }
    };
    let ext = |name: &'static CStr, required| Check {
        name: name.to_str().unwrap_or_default(),
        kind: CheckKind::Extension,
        required,
        support: support(exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name))),
    };
    let feature = |(v, name), required| Check {
        name,
        kind: CheckKind::Feature,
        required,
        support: if v13 {
            support(v != 0)
        } else {
            Support::NotChecked
        },
    };
    let mut c = vec![
        Check {
            name: "Vulkan 1.3",
            kind: CheckKind::Version,
            required: true,
            support: support(v13),
        },
        ext(external_memory_host::NAME, true),
    ];
    c.extend(f.required().into_iter().map(|x| feature(x, true)));
    c.push(Check {
        name: "graphics+compute queue",
        kind: CheckKind::Queue,
        required: true,
        support: support(family.is_some()),
    });
    c.extend(
        [
            khr::swapchain::NAME,
            ext_shader_stencil_export_name(),
            memory_budget::NAME,
        ]
        .map(|n| ext(n, false)),
    );
    c.extend(f.optional().into_iter().map(|x| feature(x, false)));
    (c, family)
}

/// The queue family to use on `phys`, or why the device cannot be used.
fn check(instance: &Instance, phys: vk::PhysicalDevice) -> std::result::Result<u32, String> {
    let (checks, family) = checks(instance, phys);
    match refusal(&checks) {
        Some(why) => Err(why),
        // Not reached: the queue check is required, so a family was found.
        None => family.ok_or_else(|| "no graphics+compute queue".into()),
    }
}

/// One physical device as `Gpu::survey` saw it.
#[derive(Clone, Debug)]
pub struct DeviceReport {
    /// Index in the enumeration (what `NATIV64_GPU` takes as a number).
    pub index: usize,
    pub name: String,
    pub device_type: vk::PhysicalDeviceType,
    /// The device's Vulkan version (`apiVersion`).
    pub api_version: u32,
    /// `driverName` and `driverInfo` (Vulkan 1.2 devices; None below).
    pub driver: Option<(String, String)>,
    /// Each memory heap: its size in bytes and whether it is device-local.
    pub heaps: Vec<(u64, bool)>,
    /// Every check `Gpu::open` makes, required first in the order of its refusal.
    pub checks: Vec<Check>,
}

impl DeviceReport {
    /// Why `Gpu::open` refuses the device (None: it is usable).
    pub fn refusal(&self) -> Option<String> {
        refusal(&self.checks)
    }
}

/// The loader, the instance and every physical device, as `Gpu::open_with` sees them.
#[derive(Clone, Debug)]
pub struct Survey {
    /// The loader's Vulkan version.
    pub loader_version: u32,
    /// `VK_KHR_surface` + `VK_KHR_wayland_surface` are on the instance (windows; optional).
    pub window: bool,
    /// Every physical device, in enumeration order.
    pub devices: Vec<DeviceReport>,
    /// The indices `Gpu::open_with` tries, in its order; it takes the first usable one.
    pub order: Vec<usize>,
}

impl Survey {
    /// The index of the device `Gpu::open_with` would take.
    pub fn pick(&self) -> Option<usize> {
        self.order
            .iter()
            .copied()
            .find(|&i| self.devices.get(i).is_some_and(|d| d.refusal().is_none()))
    }
}

/// The report of `phys`, the `index`th device of `instance`.
fn report(instance: &Instance, index: usize, phys: vk::PhysicalDevice) -> DeviceReport {
    // SAFETY: queries on a physical device of this instance, created for 1.2 or later
    // (`instance::create`); the driver properties only on a 1.2 device, where they are core.
    let (p, driver, mem) = unsafe {
        let p = instance.get_physical_device_properties(phys);
        let driver = (p.api_version >= vk::API_VERSION_1_2).then(|| {
            let mut dp = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dp);
            instance.get_physical_device_properties2(phys, &mut p2);
            (
                lossy(dp.driver_name_as_c_str()),
                lossy(dp.driver_info_as_c_str()),
            )
        });
        (
            p,
            driver,
            instance.get_physical_device_memory_properties(phys),
        )
    };
    DeviceReport {
        index,
        name: lossy(p.device_name_as_c_str()),
        device_type: p.device_type,
        api_version: p.api_version,
        driver,
        heaps: mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .map(|h| (h.size, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)))
            .collect(),
        checks: checks(instance, phys).0,
    }
}

/// A fixed-size string of a Vulkan struct, lossily (empty when it has no terminator).
fn lossy(s: std::result::Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    s.map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The enumeration indices `Gpu::open_with` tries, in order: discrete, integrated, virtual,
/// CPU, then by index. With an override, only the device of that index, or those whose name
/// contains it (in any case).
fn order(devs: &[(impl AsRef<str>, vk::PhysicalDeviceType)], over: Option<&str>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..devs.len()).collect();
    if let Some(o) = over {
        let lo = o.to_lowercase();
        let idx = o.parse::<usize>().ok();
        order.retain(|&i| match idx {
            Some(k) => i == k,
            None => devs[i].0.as_ref().to_lowercase().contains(&lo),
        });
    }
    order.sort_by_key(|&i| (type_rank(devs[i].1), i));
    order
}

/// `VK_EXT_shader_stencil_export`, which a pixel stage that writes the stencil reference needs.
fn ext_shader_stencil_export_name() -> &'static std::ffi::CStr {
    c"VK_EXT_shader_stencil_export"
}

fn type_rank(t: vk::PhysicalDeviceType) -> u32 {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        _ => 3, // CPU (llvmpipe) and others
    }
}

impl Gpu {
    /// Open the best device, honouring the `NATIV64_GPU` environment variable.
    pub fn open() -> Result<Gpu> {
        Gpu::open_with(std::env::var("NATIV64_GPU").ok().as_deref())
    }

    /// Like `open`, with the override given explicitly (an index or a name part).
    pub fn open_with(over: Option<&str>) -> Result<Gpu> {
        let _loader = loader_lock();
        let entry = entry()?;
        let (instance, wsi_instance) = instance::create(&entry)?;
        match Self::pick_and_create(&instance, over) {
            Ok((device, queue_family, phys, name, wsi_device)) => {
                // SAFETY: valid handles of this instance.
                let (mem_props, import_align, ext_host, queue) = unsafe {
                    let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
                    instance.get_physical_device_properties2(phys, &mut p2);
                    (
                        instance.get_physical_device_memory_properties(phys),
                        hp.min_imported_host_pointer_alignment as usize,
                        external_memory_host::Device::new(&instance, &device),
                        device.get_device_queue(queue_family, 0),
                    )
                };
                // SAFETY: valid handles of this instance.
                let (have, limits) = unsafe {
                    (
                        Features::query(&instance, phys),
                        instance.get_physical_device_properties(phys).limits,
                    )
                };
                let caps = Caps {
                    max_anisotropy: (have.core.sampler_anisotropy != 0)
                        .then_some(limits.max_sampler_anisotropy),
                    mirror_clamp: have.f12.sampler_mirror_clamp_to_edge != 0,
                    bc: have.core.texture_compression_bc != 0,
                    geometry: have.core.geometry_shader != 0,
                };
                // SAFETY: a valid device of this instance.
                let memory_budget = unsafe { instance.enumerate_device_extension_properties(phys) }
                    .unwrap_or_default()
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(memory_budget::NAME));
                Ok(Gpu {
                    caps,
                    memory_budget,
                    device,
                    ext_host,
                    queue: Mutex::new(queue),
                    queue_family,
                    submit: Mutex::new(None),
                    mem_props,
                    import_align,
                    phys,
                    wsi_instance,
                    wsi_device,
                    entry,
                    name,
                    instance,
                })
            }
            Err(e) => {
                // SAFETY: nothing was created from the instance.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    /// What `open_with(over)` sees, for `nativ64-vkcheck`: the loader's version, the
    /// window-system extensions, every device with its checks, and the order it tries them in.
    /// Creates no device; the instance is destroyed before returning.
    pub fn survey(over: Option<&str>) -> Result<Survey> {
        let _loader = loader_lock();
        let entry = entry()?;
        let loader_version = instance::loader_version(&entry);
        let (instance, wsi) = instance::create(&entry)?;
        // SAFETY: plain enumeration.
        let devs = vk_try("vkEnumeratePhysicalDevices", unsafe {
            instance.enumerate_physical_devices()
        })
        .map(|devs| {
            devs.iter()
                .enumerate()
                .map(|(i, &d)| report(&instance, i, d))
                .collect::<Vec<_>>()
        });
        // SAFETY: nothing was created from the instance.
        unsafe { instance.destroy_instance(None) };
        let devices = devs?;
        let named: Vec<_> = devices
            .iter()
            .map(|d| (d.name.as_str(), d.device_type))
            .collect();
        Ok(Survey {
            loader_version,
            window: wsi,
            order: order(&named, over),
            devices,
        })
    }

    fn pick_and_create(
        instance: &Instance,
        over: Option<&str>,
    ) -> Result<(Device, u32, vk::PhysicalDevice, String, bool)> {
        // SAFETY: plain enumeration.
        let devs = vk_try("vkEnumeratePhysicalDevices", unsafe {
            instance.enumerate_physical_devices()
        })?;
        // (name, type) of each device, in enumeration order
        let named: Vec<_> = devs
            .iter()
            .map(|&d| {
                // SAFETY: valid device.
                let p = unsafe { instance.get_physical_device_properties(d) };
                (lossy(p.device_name_as_c_str()), p.device_type)
            })
            .collect();
        let cands = order(&named, over);
        if cands.is_empty() {
            if let Some(o) = over {
                return Err(VkError::NoDevice(format!(
                    "NATIV64_GPU={o} matches no device"
                )));
            }
        }
        let mut reasons = Vec::new();
        for i in cands {
            let (d, name) = (devs[i], named[i].0.clone());
            match check(instance, d) {
                Ok(family) => {
                    let (device, wsi) = Self::create_device(instance, d, family)?;
                    return Ok((device, family, d, name, wsi));
                }
                Err(why) => {
                    log_once(format!("skipping {name}: {why}"));
                    reasons.push(format!("{name}: {why}"));
                }
            }
        }
        Err(VkError::NoDevice(if reasons.is_empty() {
            "no Vulkan device present".into()
        } else {
            reasons.join("; ")
        }))
    }

    /// The device and whether `VK_KHR_swapchain` was enabled on it.
    fn create_device(
        instance: &Instance,
        phys: vk::PhysicalDevice,
        family: u32,
    ) -> Result<(Device, bool)> {
        let prio = [1.0f32];
        let qi = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        // Everything `Features::required` lists, plus the optional features the pipelines use
        // when they are there (clip distances, sample shading, wireframe, depth bounds,
        // anisotropy, geometry shaders). Keep this in step with `Features::required`,
        // `Features::optional` and the optional extensions of `checks`: nativ64-vkcheck reports
        // those lists, not what is enabled here.
        let have_f = Features::query(instance, phys);
        let core = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_storage_image_read_without_format(true)
            .shader_storage_image_write_without_format(true)
            .depth_clamp(true)
            .independent_blend(true)
            .shader_clip_distance(have_f.core.shader_clip_distance != 0)
            .sample_rate_shading(have_f.core.sample_rate_shading != 0)
            .fill_mode_non_solid(have_f.core.fill_mode_non_solid != 0)
            .depth_bounds(have_f.core.depth_bounds != 0)
            .sampler_anisotropy(have_f.core.sampler_anisotropy != 0)
            .texture_compression_bc(have_f.core.texture_compression_bc != 0)
            .geometry_shader(have_f.core.geometry_shader != 0);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(true)
            .sampler_mirror_clamp_to_edge(have_f.f12.sampler_mirror_clamp_to_edge != 0);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(core);
        // SAFETY: query on a physical device of this instance.
        let have =
            unsafe { instance.enumerate_device_extension_properties(phys) }.unwrap_or_default();
        let swapchain = have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(khr::swapchain::NAME));
        let mut exts: Vec<*const std::ffi::c_char> = vec![external_memory_host::NAME.as_ptr()];
        if swapchain {
            exts.push(khr::swapchain::NAME.as_ptr());
        }
        if have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ext_shader_stencil_export_name()))
        {
            exts.push(ext_shader_stencil_export_name().as_ptr());
        }
        if have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(memory_budget::NAME))
        {
            exts.push(memory_budget::NAME.as_ptr());
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qi)
            .enabled_extension_names(&exts)
            .push_next(&mut f2)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        // SAFETY: `info` and its pointees outlive the call.
        let device = vk_try("vkCreateDevice", unsafe {
            instance.create_device(phys, &info, None)
        })?;
        Ok((device, swapchain))
    }

    /// Name of the chosen physical device.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `minImportedHostPointerAlignment`: required alignment of imported pointers and lengths.
    pub fn import_alignment(&self) -> usize {
        self.import_align
    }

    /// Record one command buffer with `record`, submit it on the queue and wait on a fence.
    ///
    /// One pool, one command buffer and one fence are created on first use and reset for each
    /// call; the `submit` mutex is held for the whole call, so threads take turns.
    pub fn submit_once<F: FnOnce(&Device, vk::CommandBuffer)>(&self, record: F) -> Result<()> {
        let d = &self.device;
        let mut slot = self.submit.lock().unwrap();
        // SAFETY: the objects are owned by `self.submit` (destroyed in `Drop`), used only under
        // its mutex; the previous command buffer has finished (every call waits on the fence).
        unsafe {
            if slot.is_none() {
                let pool = vk_try(
                    "vkCreateCommandPool",
                    d.create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                        None,
                    ),
                )?;
                let made = (|| {
                    let cb = vk_try(
                        "vkAllocateCommandBuffers",
                        d.allocate_command_buffers(
                            &vk::CommandBufferAllocateInfo::default()
                                .command_pool(pool)
                                .command_buffer_count(1),
                        ),
                    )?[0];
                    let fence = vk_try(
                        "vkCreateFence",
                        d.create_fence(&vk::FenceCreateInfo::default(), None),
                    )?;
                    Ok::<_, VkError>((cb, fence))
                })();
                match made {
                    Ok((cb, fence)) => *slot = Some(SubmitState { pool, cb, fence }),
                    Err(e) => {
                        d.destroy_command_pool(pool, None);
                        return Err(e);
                    }
                }
            }
            let st = slot.as_ref().unwrap();
            let (cb, fence) = (st.cb, st.fence);
            vk_try(
                "vkResetCommandPool",
                d.reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty()),
            )?;
            vk_try(
                "vkBeginCommandBuffer",
                d.begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
            )?;
            record(d, cb);
            vk_try("vkEndCommandBuffer", d.end_command_buffer(cb))?;
            let cbs = [cb];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let submitted = {
                let _step = super::profile::step(super::profile::Step::Submit);
                let q = self.queue.lock().unwrap();
                vk_try("vkQueueSubmit", d.queue_submit(*q, &sub, fence))
            };
            submitted?;
            let waited = vk_try("vkWaitForFences", wait_fence(d, fence, "a submission"));
            // The fence is unsignalled again for the next call, even after a failed wait.
            vk_try("vkResetFences", d.reset_fences(&[fence]))?;
            waited
        }
    }

    /// Handles of the reused submit objects (None before the first `submit_once`).
    #[cfg(test)]
    fn submit_handles(&self) -> Option<(vk::CommandPool, vk::CommandBuffer, vk::Fence)> {
        let s = self.submit.lock().unwrap();
        s.as_ref().map(|s| (s.pool, s.cb, s.fence))
    }

    /// How many bytes of images the device should keep alive: 80% of the device-local heap
    /// budget `VK_EXT_memory_budget` reports when the device has it, else 60% of the largest
    /// device-local heap.
    pub(super) fn image_budget(&self) -> u64 {
        let p = &self.mem_props;
        let heaps = &p.memory_heaps[..p.memory_heap_count as usize];
        let local = |h: &vk::MemoryHeap| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let Some((at, largest)) = heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| local(h))
            .max_by_key(|(_, h)| h.size)
        else {
            return u64::MAX;
        };
        if self.memory_budget {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            // SAFETY: a valid physical device of this instance, the extension is enabled.
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.phys, &mut p2)
            };
            let budget = b.heap_budget[at];
            if budget > 0 {
                return budget / 5 * 4;
            }
        }
        largest.size / 5 * 3
    }

    /// Whether images of `format` can be storage images (optimal tiling).
    pub(super) fn storage_format(&self, format: vk::Format) -> bool {
        // SAFETY: a query on a physical device of this instance.
        let p = unsafe {
            self.instance
                .get_physical_device_format_properties(self.phys, format)
        };
        p.optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
    }

    /// First memory type allowed by `bits` with all of `flags`.
    pub(super) fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(flags)
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: objects borrowing the Gpu are gone (lifetimes); device before instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(st) = self.submit.get_mut().unwrap().take() {
                self.device.destroy_fence(st.fence, None);
                self.device.destroy_command_pool(st.pool, None);
            }
            let _loader = loader_lock();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Held while an instance and its device are created or destroyed. The Vulkan loader loads
/// and unloads the drivers and implicit layers there, and doing so on two threads at once
/// (parallel tests opening and dropping `Gpu`s) made one call a null entry point.
fn loader_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process's libvulkan.so.1, loaded once and never unloaded: a `Gpu` dropped on one
/// thread no longer unloads the loader under another thread that is opening one.
fn entry() -> Result<Entry> {
    static ENTRY: std::sync::OnceLock<std::result::Result<Entry, String>> =
        std::sync::OnceLock::new();
    // SAFETY: loads libvulkan.so.1; the static keeps it loaded for the whole process.
    ENTRY
        .get_or_init(|| unsafe { Entry::load() }.map_err(|e| e.to_string()))
        .clone()
        .map_err(VkError::Load)
}

/// How long a fence wait lasts before it logs that the fence is still unsignalled.
const FENCE_PATIENCE_NS: u64 = 2_000_000_000;

/// Waits for `fence` as `wait_for_fences(u64::MAX)` would, but in steps of
/// `FENCE_PATIENCE_NS`, logging each step the fence is still unsignalled (a hung GPU or a
/// deadlock shows in the log instead of a silent stall); the time goes to the execute totals.
///
/// # Safety
/// `fence` belongs to `d` and is not destroyed during the call.
pub(super) unsafe fn wait_fence(
    d: &Device,
    fence: vk::Fence,
    what: &str,
) -> ash::prelude::VkResult<()> {
    let t0 = std::time::Instant::now();
    let _step = super::profile::step(super::profile::Step::Wait);
    let r = loop {
        match d.wait_for_fences(&[fence], true, FENCE_PATIENCE_NS) {
            Err(vk::Result::TIMEOUT) => eprintln!(
                "nativ64-gpu: still waiting for the fence of {what} after {:.1} s",
                t0.elapsed().as_secs_f64()
            ),
            r => break r,
        }
    };
    super::profile::exec_since(super::profile::Exec::WaitNs, t0);
    r
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    #[test]
    fn open_reports_a_name() {
        let Some(g) = gpu_or_skip() else { return };
        println!("device: {}", g.name());
        assert!(!g.name().is_empty());
        assert!(g.import_alignment().is_power_of_two());
    }

    #[test]
    fn gpus_open_and_drop_on_several_threads() {
        let Some(g) = gpu_or_skip() else { return };
        drop(g);
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..8 {
                        drop(Gpu::open().unwrap());
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn override_by_index_and_name() {
        let Some(g) = gpu_or_skip() else { return };
        let name = g.name().to_string();
        drop(g);
        // By name part, in another case.
        let part = name.split_whitespace().next().unwrap().to_uppercase();
        let g2 = Gpu::open_with(Some(&part)).unwrap();
        assert!(g2.name().to_lowercase().contains(&part.to_lowercase()));
        drop(g2);
        // By index: some index works.
        let by_index = (0..8).find_map(|i| Gpu::open_with(Some(&i.to_string())).ok());
        assert!(by_index.is_some());
        // An override matching nothing is an error, not a fallback.
        assert!(matches!(
            Gpu::open_with(Some("no-such-gpu-xyz")),
            Err(VkError::NoDevice(_))
        ));
    }

    #[test]
    fn submit_once_runs_the_recorder() {
        let Some(g) = gpu_or_skip() else { return };
        let mut ran = false;
        g.submit_once(|_, _| ran = true).unwrap();
        assert!(ran);
    }

    fn new_check(name: &'static str, kind: CheckKind, required: bool, support: Support) -> Check {
        Check {
            name,
            kind,
            required,
            support,
        }
    }

    #[test]
    fn refusals_keep_their_wording() {
        let missing = |name, kind| new_check(name, kind, true, Support::Missing).refusal();
        assert_eq!(
            missing("Vulkan 1.3", CheckKind::Version),
            "Vulkan 1.3 missing"
        );
        assert_eq!(
            missing("VK_EXT_external_memory_host", CheckKind::Extension),
            "VK_EXT_external_memory_host missing"
        );
        assert_eq!(
            missing("depthClamp", CheckKind::Feature),
            "feature depthClamp missing"
        );
        assert_eq!(
            missing("graphics+compute queue", CheckKind::Queue),
            "no graphics+compute queue"
        );
    }

    #[test]
    fn refusal_is_the_first_required_check_not_present() {
        use CheckKind::*;
        use Support::*;
        let mut c = vec![
            new_check("Vulkan 1.3", Version, true, Present),
            new_check("geometryShader", Feature, false, Missing),
            new_check("shaderInt64", Feature, true, Present),
            new_check("depthClamp", Feature, true, Missing),
            new_check("independentBlend", Feature, true, Missing),
            new_check("graphics+compute queue", Queue, true, Present),
        ];
        assert_eq!(refusal(&c).as_deref(), Some("feature depthClamp missing"));
        c[3].support = Present;
        c[4].support = Present;
        // Optional checks never refuse a device.
        assert_eq!(refusal(&c), None);
        // A required check that was not made does not pass either.
        c[2].support = NotChecked;
        assert_eq!(refusal(&c).as_deref(), Some("feature shaderInt64 missing"));
        c[0].support = Missing;
        assert_eq!(refusal(&c).as_deref(), Some("Vulkan 1.3 missing"));
    }

    #[test]
    fn order_ranks_types_and_honours_the_override() {
        use vk::PhysicalDeviceType as T;
        let devs = [
            ("llvmpipe (LLVM)", T::CPU),
            ("Big GPU", T::DISCRETE_GPU),
            ("Small GPU", T::INTEGRATED_GPU),
            ("Other Big GPU", T::DISCRETE_GPU),
        ];
        assert_eq!(order(&devs, None), [1, 3, 2, 0]);
        assert_eq!(order(&devs, Some("0")), [0]);
        assert_eq!(order(&devs, Some("big gpu")), [1, 3]);
        assert_eq!(order(&devs, Some("LLVM")), [0]);
        assert!(order(&devs, Some("7")).is_empty());
        assert!(order(&devs, Some("no-such-gpu")).is_empty());
    }

    /// The checker and the runtime never disagree: a device passes its checks exactly when
    /// `open_with` its index succeeds, and the survey picks the device `open_with` opens.
    #[test]
    fn survey_agrees_with_open() {
        let s = match Gpu::survey(None) {
            Ok(s) => s,
            Err(e) => {
                assert!(Gpu::open_with(None).is_err());
                println!("skipped: no Vulkan ({e})");
                return;
            }
        };
        for d in &s.devices {
            let opened = Gpu::open_with(Some(&d.index.to_string()));
            println!("device {} {}: {:?}", d.index, d.name, d.refusal());
            assert_eq!(
                d.refusal().is_none(),
                opened.is_ok(),
                "device {} ({}): checks say {:?}, open says {:?}",
                d.index,
                d.name,
                d.refusal(),
                opened.err()
            );
            if d.api_version >= vk::API_VERSION_1_3 {
                assert!(d.checks.iter().all(|c| c.support != Support::NotChecked));
            }
        }
        let opened = Gpu::open_with(None).ok().map(|g| g.name().to_string());
        let picked = s.pick().map(|i| s.devices[i].name.clone());
        assert_eq!(picked, opened);
        let none = Gpu::survey(Some("no-such-gpu-xyz")).unwrap();
        assert!(none.order.is_empty() && none.pick().is_none());
    }

    #[test]
    fn submit_once_reuses_its_objects() {
        let Some(g) = gpu_or_skip() else { return };
        let mut n = 0;
        g.submit_once(|_, _| n += 1).unwrap();
        let first = g.submit_handles().unwrap();
        g.submit_once(|_, _| n += 1).unwrap();
        assert_eq!(n, 2);
        assert_eq!(g.submit_handles().unwrap(), first);
    }
}
