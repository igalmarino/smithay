//! Shm buffers uploaded through pixel unpack buffers of the renderer's own
//! (GLES 3), kept and reused.
//!
//! Given client memory, `glTexSubImage2D` has the driver copy it into a
//! staging buffer it allocates: on radeonsi a new buffer object whose pages the
//! kernel faults in as the copy first touches them, so a whole 2560x1440
//! buffer cost 6.5 to 7.5 ms of CPU on a Renoir APU and, when the pages had to
//! be found anew, 13 to 22 ms. Copied instead into a buffer whose pages were
//! touched once ahead (`GlesRenderer::reserve_shm_uploads`), the copy is a
//! plain `memcpy`, ~2.4 ms for the same buffer, and the GPU copies it into the
//! texture. The first upload this way still paid the driver's one-time work
//! for the path (9 ms on that APU's bare metal), so reserving also makes a
//! tiny one through each buffer.
//!
//! Two buffers take turns, each with the fence of the upload that last read
//! it, so a copy rarely waits for the GPU to be done with the previous one,
//! and never for long: past `FENCE_WAIT` the upload goes straight from client
//! memory instead, as before these buffers, which waits for nothing. A GPU
//! that stops answering doesn't hold the caller there.
//!
//! A buffer too small for an upload is made anew, twice what it held (at
//! least the upload), and kept. Making one costs on the spot what reserving
//! it ahead would have: an upload that grew its buffer took 11 to 13 ms
//! against 5 to 6 for a 4096x2304 buffer on that APU. Grown to each upload's
//! own size, every step of a window made larger paid that; doubled, a buffer
//! grows a few times at most. They grow up to a limit
//! (`GlesRenderer::reserve_shm_uploads`, else `DEFAULT_LIMIT`): an upload
//! over it goes straight from client memory, in strips, so a client's huge
//! buffer doesn't leave buffers of its size behind for good.

use std::time::{Duration, Instant};

use tracing::debug;

use super::ffi::{self, Gles2};
use crate::utils::{Buffer as BufferCoord, Rectangle};

/// An upload slower than this logs where its time went.
const SLOW: Duration = Duration::from_millis(4);

/// The longest an upload waits for the GPU to be done with a buffer: with
/// two taking turns the fence has signaled already, or does within a
/// millisecond; one that takes this long means a GPU far behind or hung, and
/// the caller (a compositor's event loop) isn't held any longer for it.
const FENCE_WAIT: Duration = Duration::from_millis(4);

/// Uploads smaller than this go straight from client memory, in strips: the
/// driver's own staging is cheap at that size.
pub(super) const MIN_BYTES: usize = 256 * 1024;

/// The most a buffer grows to until `GlesRenderer::reserve_shm_uploads`
/// sets a limit: a 3840x2160 buffer, 8 bytes a pixel.
const DEFAULT_LIMIT: usize = 3840 * 2160 * 8;

#[derive(Debug)]
struct Slot {
    pbo: ffi::types::GLuint,
    capacity: usize,
    /// The upload that last read the buffer, until the GPU is done with it.
    fence: Option<ffi::types::GLsync>,
}

/// The renderer's pixel unpack buffers for shm uploads.
#[derive(Debug, Default)]
pub(super) struct ShmUploads {
    slots: [Option<Slot>; 2],
    next: usize,
    /// The most a buffer grows to (`DEFAULT_LIMIT` if `None`).
    limit: Option<usize>,
    /// Times a buffer was made, or made again at another size.
    made: u64,
    /// Whether a first upload went through them (`GlesRenderer::reserve_shm_uploads`).
    pub(super) warmed: bool,
    /// Whether an upload through them failed and was told.
    pub(super) failed: bool,
}

impl ShmUploads {
    /// The most a buffer grows to.
    fn limit(&self) -> usize {
        self.limit.unwrap_or(DEFAULT_LIMIT)
    }

    /// Whether an upload of `bytes` goes through the buffers.
    pub(super) fn takes(&self, bytes: usize) -> bool {
        bytes >= MIN_BYTES && bytes <= self.limit()
    }

    /// Make both buffers hold at least `bytes` (`MIN_BYTES`, if that's
    /// more), their pages touched once: the one-time cost a first upload of
    /// that size would otherwise pay. They grow up to `limit` (at least
    /// `bytes`) from then on, and one larger now is made `bytes` again. A
    /// buffer that holds that much already, and no more than the limit, is
    /// left as it is, with no wait for the GPU: reserving again what's
    /// there costs nothing.
    ///
    /// # Safety
    ///
    /// The renderer's context is current.
    pub(super) unsafe fn reserve(&mut self, gl: &Gles2, bytes: usize, limit: usize) -> bool {
        let bytes = bytes.max(MIN_BYTES);
        let limit = limit.max(bytes);
        self.limit = Some(limit);
        let mut reserved = true;
        for index in 0..self.slots.len() {
            match &mut self.slots[index] {
                Some(slot) if (bytes..=limit).contains(&slot.capacity) => continue,
                // Short of `bytes` or past the limit: made anew by `slot`,
                // once the GPU is done with it.
                Some(slot) => slot.capacity = 0,
                None => {}
            }
            reserved &= unsafe { self.slot(gl, index, bytes, bytes) }.is_some();
        }
        unsafe { gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0) };
        reserved
    }

    /// The buffer at `index`, done with by the GPU and holding at least
    /// `bytes`, bound to `PIXEL_UNPACK_BUFFER`. One that holds less is made
    /// anew to hold `capacity` (at least `bytes`), its pages touched; `None`
    /// if it can't be made, or if the GPU still isn't done with it after
    /// `FENCE_WAIT` (its fence is kept, for a later call).
    unsafe fn slot(&mut self, gl: &Gles2, index: usize, bytes: usize, capacity: usize) -> Option<&mut Slot> {
        let size = isize::try_from(capacity).ok()?;
        let slot = self.slots[index].get_or_insert_with(|| {
            let mut pbo = 0;
            unsafe { gl.GenBuffers(1, &mut pbo) };
            Slot {
                pbo,
                capacity: 0,
                fence: None,
            }
        });
        if slot.pbo == 0 {
            return None;
        }
        unsafe {
            gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, slot.pbo);
            if let Some(fence) = slot.fence.take() {
                let wait = FENCE_WAIT.as_nanos() as u64;
                if gl.ClientWaitSync(fence, ffi::SYNC_FLUSH_COMMANDS_BIT, wait) == ffi::TIMEOUT_EXPIRED {
                    debug!(slot = index, "shm upload buffer still in use by the GPU");
                    slot.fence = Some(fence);
                    gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0);
                    return None;
                }
                gl.DeleteSync(fence);
            }
            if slot.capacity < bytes {
                gl.GetError();
                gl.BufferData(ffi::PIXEL_UNPACK_BUFFER, size, std::ptr::null(), ffi::STREAM_DRAW);
                let map = gl.MapBufferRange(ffi::PIXEL_UNPACK_BUFFER, 0, size, ffi::MAP_WRITE_BIT);
                if map.is_null() || gl.GetError() != ffi::NO_ERROR {
                    slot.capacity = 0;
                    gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0);
                    return None;
                }
                // Touched once now, so an upload's copy finds its pages: a
                // copy into pages never touched took up to three times as
                // long as touching them here first.
                std::ptr::write_bytes(map as *mut u8, 0, capacity);
                gl.UnmapBuffer(ffi::PIXEL_UNPACK_BUFFER);
                slot.capacity = capacity;
                self.made += 1;
            }
        }
        Some(slot)
    }

    /// Upload `regions` of the buffer at `pixels` (`stride` bytes a row,
    /// `pixelsize` bytes a pixel) to the bound texture through the next
    /// buffer; false if it couldn't, and nothing was uploaded.
    ///
    /// # Safety
    ///
    /// The renderer's context is current, the texture is bound, and `pixels`
    /// holds every region at that stride.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn upload(
        &mut self,
        gl: &Gles2,
        regions: &[Rectangle<i32, BufferCoord>],
        pixels: *const u8,
        stride: usize,
        pixelsize: usize,
        format: ffi::types::GLenum,
        type_: ffi::types::GLenum,
    ) -> bool {
        let bytes: usize = regions
            .iter()
            .map(|r| r.size.w as usize * r.size.h as usize * pixelsize)
            .sum();
        if bytes == 0 {
            return true;
        }
        let index = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let started = Instant::now();
        let (waited, held) = self.slots[index]
            .as_ref()
            .map_or((false, 0), |slot| (slot.fence.is_some(), slot.capacity));
        let grown = held < bytes;
        // Twice what it held, if it must grow (at least this upload, at
        // most the limit): uploads that get larger one after the other, a
        // window being resized, grow it a few times, not each time.
        let capacity = bytes.max(held.saturating_mul(2).min(self.limit()));
        let Some(slot) = (unsafe { self.slot(gl, index, bytes, capacity) }) else {
            return false;
        };
        let ready = started.elapsed();
        unsafe {
            let map = gl.MapBufferRange(
                ffi::PIXEL_UNPACK_BUFFER,
                0,
                bytes as isize,
                ffi::MAP_WRITE_BIT | ffi::MAP_UNSYNCHRONIZED_BIT | ffi::MAP_INVALIDATE_RANGE_BIT,
            ) as *mut u8;
            if map.is_null() {
                gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0);
                return false;
            }
            let mapped = started.elapsed();
            // Each region packed, its rows `row` bytes apart.
            let mut offset = 0;
            let mut placed = Vec::with_capacity(regions.len());
            for region in regions {
                let row = region.size.w as usize * pixelsize;
                let first = region.loc.y as usize * stride + region.loc.x as usize * pixelsize;
                if row == stride {
                    std::ptr::copy_nonoverlapping(
                        pixels.add(first),
                        map.add(offset),
                        row * region.size.h as usize,
                    );
                } else {
                    for y in 0..region.size.h as usize {
                        std::ptr::copy_nonoverlapping(
                            pixels.add(first + y * stride),
                            map.add(offset + y * row),
                            row,
                        );
                    }
                }
                placed.push((*region, offset));
                offset += row * region.size.h as usize;
            }
            let copied = started.elapsed();
            gl.UnmapBuffer(ffi::PIXEL_UNPACK_BUFFER);
            let unmapped = started.elapsed();
            for (region, offset) in placed {
                gl.PixelStorei(ffi::UNPACK_ROW_LENGTH, region.size.w);
                gl.TexSubImage2D(
                    ffi::TEXTURE_2D,
                    0,
                    region.loc.x,
                    region.loc.y,
                    region.size.w,
                    region.size.h,
                    format,
                    type_,
                    offset as *const _,
                );
            }
            slot.fence = Some(gl.FenceSync(ffi::SYNC_GPU_COMMANDS_COMPLETE, 0));
            gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0);
            let total = started.elapsed();
            if total > SLOW {
                let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                debug!(
                    bytes,
                    slot = index,
                    waited,
                    grown,
                    ready_ms = ms(ready),
                    map_ms = ms(mapped - ready),
                    copy_ms = ms(copied - mapped),
                    unmap_ms = ms(unmapped - copied),
                    texture_ms = ms(total - unmapped),
                    "slow shm upload"
                );
            }
        }
        true
    }

    /// The bytes the buffers hold.
    pub(super) fn room(&self) -> usize {
        self.slots.iter().flatten().map(|slot| slot.capacity).sum()
    }

    /// Times a buffer was made, or made again at another size.
    pub(super) fn made(&self) -> u64 {
        self.made
    }

    /// Delete the buffers and fences.
    ///
    /// # Safety
    ///
    /// The renderer's context is current.
    pub(super) unsafe fn destroy(&mut self, gl: &Gles2) {
        for slot in self.slots.iter_mut().filter_map(Option::take) {
            unsafe {
                if let Some(fence) = slot.fence {
                    gl.DeleteSync(fence);
                }
                gl.DeleteBuffers(1, &slot.pbo);
            }
        }
    }
}
