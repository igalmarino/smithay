//! PROTOTYPE: large shm buffers copied by the CPU into linear GBM buffers the
//! GPU samples directly, with no copy of its own into a tiled texture.
//! `PILA_SHM_PATH=linear` turns it on; `PILA_SHM_MEASURE=1` waits for the GPU
//! around each large copy to tell its part apart (either path).

use std::{os::fd::OwnedFd, sync::OnceLock};

use super::*;
use crate::backend::{
    allocator::{
        Allocator, Modifier,
        dmabuf::{AsDmabuf, DmabufMapping, DmabufMappingMode, DmabufSyncFlags},
        gbm::{GbmAllocator, GbmBufferFlags, GbmDevice},
    },
    drm::NodeType,
};

pub(super) const MIN_BYTES: usize = 8_000_000;
const SLOTS: usize = 3;

pub(super) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PILA_SHM_PATH").is_ok_and(|v| v == "linear"))
}

pub(super) fn measuring() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PILA_SHM_MEASURE").is_some())
}

struct Slot {
    dmabuf: Dmabuf,
    map: DmabufMapping,
    stride: usize,
    texture: GlesTexture,
    /// Damage it hasn't been given yet.
    stale: Vec<Rectangle<i32, BufferCoord>>,
}

/// A surface's linear buffers.
#[derive(Default)]
pub(super) struct Ring {
    slots: Vec<Slot>,
    last: usize,
    size: Size<i32, BufferCoord>,
    fourcc: Option<Fourcc>,
    failed: bool,
}

impl Ring {
    pub(super) fn active(&self, size: Size<i32, BufferCoord>, fourcc: Fourcc) -> bool {
        !self.slots.is_empty() && self.size == size && self.fourcc == Some(fourcc)
    }
}

fn open(renderer: &GlesRenderer) -> Option<GbmAllocator<OwnedFd>> {
    let node = EGLDevice::device_for_display(renderer.egl.display())
        .ok()?
        .try_get_render_node()
        .ok()??;
    let path = node.dev_path_with_type(NodeType::Render)?;
    let file = std::fs::OpenOptions::new().read(true).write(true).open(path).ok()?;
    let gbm = GbmDevice::new(OwnedFd::from(file)).ok()?;
    Some(GbmAllocator::new(gbm, GbmBufferFlags::RENDERING))
}

impl GlesRenderer {
    fn linear_slot(&mut self, size: Size<i32, BufferCoord>, fourcc: Fourcc) -> Result<Slot, String> {
        if self.shm_linear.is_none() {
            self.shm_linear = Some(open(self).ok_or("no GBM device")?);
        }
        let gbm = self.shm_linear.as_mut().ok_or("no GBM device")?;
        let buffer = gbm
            .create_buffer(size.w as u32, size.h as u32, fourcc, &[Modifier::Linear])
            .map_err(|e| format!("allocate: {e}"))?;
        let dmabuf = buffer.export().map_err(|e| format!("export: {e}"))?;
        let stride = dmabuf.strides().next().ok_or("no plane")? as usize;
        let map = dmabuf
            .map_plane(0, DmabufMappingMode::WRITE)
            .map_err(|e| format!("map: {e}"))?;
        if map.length() < stride * size.h as usize {
            return Err(format!("mapped {} of {}", map.length(), stride * size.h as usize));
        }
        // Its pages touched ahead of the first copy.
        unsafe { std::ptr::write_bytes(map.ptr() as *mut u8, 0, stride * size.h as usize) };
        let texture = self.import_dmabuf(&dmabuf, None).map_err(|e| format!("import: {e}"))?;
        Ok(Slot {
            dmabuf,
            map,
            stride,
            texture,
            stale: vec![Rectangle::from_size(size)],
        })
    }

    /// Copy `damage` of `pixels` into a linear buffer of `ring` that the GPU
    /// is done with, with what it missed; its texture, or `None` for the
    /// other path.
    ///
    /// # Safety
    ///
    /// `pixels` holds `size` at `stride`; the context is current.
    pub(super) unsafe fn upload_linear(
        &mut self,
        ring: &mut Ring,
        damage: &[Rectangle<i32, BufferCoord>],
        pixels: *const u8,
        stride: usize,
        size: Size<i32, BufferCoord>,
        fourcc: Fourcc,
    ) -> Option<GlesTexture> {
        if ring.failed {
            return None;
        }
        if !ring.active(size, fourcc) {
            *ring = Ring {
                size,
                fourcc: Some(fourcc),
                ..Default::default()
            };
        }
        let started = std::time::Instant::now();
        for slot in &mut ring.slots {
            slot.stale.extend_from_slice(damage);
        }
        let free = (1..=ring.slots.len())
            .map(|i| (ring.last + i) % ring.slots.len())
            .find(|&i| {
                (i != ring.last) && ring.slots[i].texture.0.sync.read().unwrap().read_done(&self.gl)
            });
        let mut made = false;
        let index = match free {
            Some(index) => index,
            None if ring.slots.len() < SLOTS => {
                match self.linear_slot(size, fourcc) {
                    Ok(slot) => ring.slots.push(slot),
                    Err(err) => {
                        warn!(err, "linear shm buffer failed");
                        ring.failed = true;
                        ring.slots.clear();
                        return None;
                    }
                }
                made = true;
                ring.slots.len() - 1
            }
            None => {
                // PROTOTYPE: waits; the real one would take the other path.
                warn!("no linear buffer free: waiting");
                unsafe { self.gl.Finish() };
                (ring.last + 1) % SLOTS
            }
        };
        let slot = &mut ring.slots[index];
        let ready = started.elapsed();
        let whole = Rectangle::from_size(size);
        let area = |r: &Rectangle<i32, BufferCoord>| r.size.w as usize * r.size.h as usize;
        let mut regions = std::mem::take(&mut slot.stale);
        if regions.iter().map(area).sum::<usize>() > area(&whole) {
            regions = vec![whole];
        }
        let bytes = regions.iter().map(area).sum::<usize>() * 4;
        let _ = slot
            .dmabuf
            .sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::WRITE);
        let synced = started.elapsed();
        let map = slot.map.ptr() as *mut u8;
        for r in &regions {
            let row = r.size.w as usize * 4;
            for y in r.loc.y as usize..(r.loc.y + r.size.h) as usize {
                let x = r.loc.x as usize * 4;
                unsafe {
                    std::ptr::copy_nonoverlapping(pixels.add(y * stride + x), map.add(y * slot.stride + x), row)
                };
            }
        }
        let copied = started.elapsed();
        let _ = slot
            .dmabuf
            .sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::WRITE);
        ring.last = index;
        // Rebinds the image: the driver drops what it cached of it.
        let texture = self.import_dmabuf(&slot.dmabuf, None).ok()?;
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        debug!(
            bytes,
            slot = index,
            made,
            ready_ms = ms(ready),
            sync_ms = ms(synced - ready),
            copy_ms = ms(copied - synced),
            total_ms = ms(started.elapsed()),
            "linear shm copy"
        );
        Some(texture)
    }
}
