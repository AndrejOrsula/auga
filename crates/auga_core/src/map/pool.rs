//! Pre-sized slab pool: all block storage allocated up front, none on the
//! hot path.

use core::sync::atomic::{AtomicU64, Ordering};

/// Why [`SlabPool::new`] could not build a pool. Capacity and allocation
/// failures return errors, allowing the caller to adjust the requested
/// capacity or memory requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SlabPoolError {
    /// `capacity` does not fit the `u32` slot space a [`BlockHandle`]
    /// addresses. Nothing was allocated.
    #[error("slab pool capacity {capacity} exceeds the u32 handle space")]
    CapacityExceedsHandleSpace {
        /// The requested slot count.
        capacity: usize,
    },
    /// Reserving storage for `capacity` slots failed: the byte size
    /// overflows `isize` or the allocator refused it. Nothing is kept.
    #[error("slab pool could not reserve storage for {capacity} slots")]
    AllocationFailed {
        /// The requested slot count.
        capacity: usize,
    },
}

/// Source of [`SlabPool`] identities. Every new pool takes the next value,
/// so a handle never resolves in a pool that did not issue it or its
/// ancestor (see the clone note on [`SlabPool`]). Persisted maps and the
/// canonical state hash exclude the identity, so the process-wide counter
/// does not change them. It does appear in the derived `Debug` text of a
/// handle or pool, and in a handle's derived `Hash` and `Ord`; handles of
/// one pool share it, so it never reorders or distinguishes handles of the
/// same pool. The counter is 64-bit: at one pool per nanosecond it would
/// take over 500 years to repeat an identity.
static NEXT_POOL: AtomicU64 = AtomicU64::new(0);

fn next_pool_identity() -> u64 {
    NEXT_POOL.fetch_add(1, Ordering::Relaxed)
}

/// Handle to a slot in a [`SlabPool`]. Opaque; valid only for the pool
/// that issued it and only until released.
///
/// The handle carries its slot, the slot's generation at acquisition and
/// the issuing pool's identity, and the pool checks all three: a released
/// handle stays stale after its slot is reused, and a handle from another
/// pool resolves to nothing there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockHandle {
    slot: u32,
    generation: u64,
    pool: u64,
}

impl BlockHandle {
    /// The slot index this handle refers to.
    #[must_use]
    pub const fn index(self) -> usize {
        self.slot as usize
    }
}

/// A fixed-capacity object pool with all storage allocated at construction.
///
/// Capacity comes from validated parameters (config/bounds), never from
/// sensor input, and is **fixed**: [`SlabPool::acquire`] returns `None`
/// when the pool is exhausted — there is no growth path, so the hot loop
/// can never allocate. Growing a map's worst case is a reconfiguration,
/// not a runtime event.
///
/// Slot reuse is LIFO over releases (deterministic for a given operation
/// sequence); on a fresh pool, handles are issued in ascending slot order.
/// Released slots are reset to `T::default()` before reuse, so an acquired
/// slot is always in the default state. Each release advances the slot's
/// generation, so a released handle never reaches the slot's next
/// occupant. A clone keeps the identity and generations, so the handles a
/// map stores keep resolving in its clone; a handle issued by one copy
/// after the split can therefore resolve in the other copy when that copy
/// reached the same slot generation independently.
///
/// ```
/// use auga_core::map::SlabPool;
/// let mut pool: SlabPool<u32> = SlabPool::new(2)?;
/// let a = pool.acquire().unwrap();
/// let b = pool.acquire().unwrap();
/// assert_eq!(pool.acquire(), None, "exhaustion is a value, not a panic");
/// *pool.get_mut(a).unwrap() = 7;
/// assert_eq!(pool.get(a), Some(&7));
/// assert!(pool.release(a));
/// let c = pool.acquire().unwrap();
/// assert_eq!(c.index(), a.index(), "LIFO reuse");
/// assert_eq!(pool.get(c), Some(&0), "reset to default on release");
/// assert_eq!(pool.get(a), None, "the released handle stays stale");
/// # let _ = b;
/// # Ok::<(), auga_core::map::SlabPoolError>(())
/// ```
#[derive(Debug, Clone)]
pub struct SlabPool<T> {
    slots: Vec<T>,
    live: Vec<bool>,
    generations: Vec<u64>,
    free: Vec<u32>,
    identity: u64,
}

impl<T: Default> SlabPool<T> {
    /// A pool of exactly `capacity` slots, each initialised to
    /// `T::default()` during construction. A zero capacity is
    /// valid: the pool is born exhausted.
    ///
    /// The pool has exactly `capacity` logical slots; each backing vector
    /// reserves at least that many elements with `try_reserve_exact` before
    /// any slot is initialised. A capacity the allocator cannot serve is a
    /// returned error, never an abort, and no partial pool is kept.
    ///
    /// # Errors
    ///
    /// [`SlabPoolError::CapacityExceedsHandleSpace`] when `capacity` does
    /// not fit the `u32` handle space; [`SlabPoolError::AllocationFailed`] when a
    /// reservation fails.
    pub fn new(capacity: usize) -> Result<Self, SlabPoolError> {
        let cap = u32::try_from(capacity)
            .map_err(|_| SlabPoolError::CapacityExceedsHandleSpace { capacity })?;
        let failed = |_| SlabPoolError::AllocationFailed { capacity };
        let mut slots: Vec<T> = Vec::new();
        slots.try_reserve_exact(capacity).map_err(failed)?;
        let mut live: Vec<bool> = Vec::new();
        live.try_reserve_exact(capacity).map_err(failed)?;
        let mut generations: Vec<u64> = Vec::new();
        generations.try_reserve_exact(capacity).map_err(failed)?;
        let mut free: Vec<u32> = Vec::new();
        free.try_reserve_exact(capacity).map_err(failed)?;
        // Each vector now has room for at least `capacity` elements, so
        // these fills never reallocate.
        slots.resize_with(capacity, T::default);
        live.resize(capacity, false);
        generations.resize(capacity, 0);
        // Reverse order so pops issue slot 0 first.
        free.extend((0..cap).rev());
        Ok(Self {
            slots,
            live,
            generations,
            free,
            identity: next_pool_identity(),
        })
    }

    /// Total number of slots.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of currently acquired slots.
    #[must_use]
    pub fn in_use(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    /// Number of slots still available.
    #[must_use]
    pub fn available(&self) -> usize {
        self.free.len()
    }

    /// Acquires a free slot (in its `T::default()` state), or `None` when
    /// the pool is exhausted. Never allocates.
    #[must_use]
    pub fn acquire(&mut self) -> Option<BlockHandle> {
        let slot = self.free.pop()?;
        // Slot indices in `free` are < capacity by construction.
        if let Some(l) = self.live.get_mut(slot as usize) {
            *l = true;
        }
        let generation = self.generations.get(slot as usize).copied().unwrap_or(0);
        Some(BlockHandle {
            slot,
            generation,
            pool: self.identity,
        })
    }

    /// Releases an acquired slot back to the pool, resetting it to
    /// `T::default()` and advancing its generation. Returns `false` (and
    /// does nothing) when the handle is not currently live — double
    /// release, a stale handle and a foreign handle are checked, not
    /// undefined.
    pub fn release(&mut self, handle: BlockHandle) -> bool {
        let i = handle.index();
        if !self.issued(handle) {
            return false;
        }
        match (
            self.slots.get_mut(i),
            self.live.get_mut(i),
            self.generations.get_mut(i),
        ) {
            (Some(slot), Some(live @ true), Some(generation)) => {
                *live = false;
                *slot = T::default();
                *generation = generation.wrapping_add(1);
                self.free.push(handle.slot);
                true
            }
            _ => false,
        }
    }

    /// The value in an acquired slot, or `None` when the handle is stale
    /// or foreign.
    #[must_use]
    pub fn get(&self, handle: BlockHandle) -> Option<&T> {
        let i = handle.index();
        if self.issued(handle) && *self.live.get(i)? {
            self.slots.get(i)
        } else {
            None
        }
    }

    /// Mutable access to an acquired slot, or `None` when the handle is
    /// stale or foreign.
    #[must_use]
    pub fn get_mut(&mut self, handle: BlockHandle) -> Option<&mut T> {
        let i = handle.index();
        if self.issued(handle) && *self.live.get(i)? {
            self.slots.get_mut(i)
        } else {
            None
        }
    }

    /// Whether `handle` came from this pool for its slot's current
    /// generation. Generations are 64-bit, so one slot would need 2^64
    /// releases to repeat one.
    fn issued(&self, handle: BlockHandle) -> bool {
        handle.pool == self.identity
            && self.generations.get(handle.index()) == Some(&handle.generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustion_returns_none_and_never_grows() {
        let mut pool: SlabPool<u8> = SlabPool::new(3).expect("small capacity fits u32");
        let handles: Vec<_> = (0..3)
            .map(|_| pool.acquire().expect("under capacity"))
            .collect();
        assert_eq!(pool.acquire(), None);
        assert_eq!(pool.capacity(), 3, "no growth on exhaustion");
        assert_eq!(pool.available(), 0);
        assert!(pool.release(handles[1]));
        assert_eq!(pool.available(), 1);
        assert!(pool.acquire().is_some());
        assert_eq!(pool.acquire(), None);
    }

    #[test]
    fn fresh_pool_issues_ascending_slots() {
        let mut pool: SlabPool<u8> = SlabPool::new(4).expect("small capacity fits u32");
        let idx: Vec<_> = (0..4)
            .map(|_| pool.acquire().expect("under capacity").index())
            .collect();
        assert_eq!(idx, vec![0, 1, 2, 3]);
    }

    #[test]
    fn in_use_tracks_acquire_and_release() {
        let mut pool: SlabPool<u8> = SlabPool::new(4).expect("small capacity fits u32");
        assert_eq!(pool.in_use(), 0);

        let first = pool.acquire().expect("under capacity");
        assert_eq!(pool.in_use(), 1);
        let second = pool.acquire().expect("under capacity");
        assert_eq!(pool.in_use(), 2);

        assert!(pool.release(first));
        assert_eq!(pool.in_use(), 1);
        assert!(pool.release(second));
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn double_release_and_stale_access_are_checked() {
        let mut pool: SlabPool<u8> = SlabPool::new(1).expect("small capacity fits u32");
        let h = pool.acquire().expect("under capacity");
        assert!(pool.release(h));
        assert!(!pool.release(h), "double release is rejected");
        assert_eq!(pool.get(h), None, "stale handle reads nothing");
        assert!(pool.get_mut(h).is_none());
        let foreign = h; // same shape as a handle from another pool sized differently
        let mut other: SlabPool<u8> = SlabPool::new(0).expect("zero capacity is valid");
        assert_eq!(
            other.acquire(),
            None,
            "zero-capacity pool is born exhausted"
        );
        assert_eq!(other.get(foreign), None);
    }

    #[test]
    fn a_released_handle_stays_stale_after_its_slot_is_reused() {
        let mut pool: SlabPool<u32> = SlabPool::new(1).expect("small capacity fits u32");
        let old = pool.acquire().expect("under capacity");
        assert!(pool.release(old));
        let new = pool.acquire().expect("slot was released");
        assert_eq!(new.index(), old.index(), "the slot is reused");
        *pool.get_mut(new).expect("live handle") = 5;
        assert_eq!(pool.get(old), None, "the old handle reads nothing");
        assert!(pool.get_mut(old).is_none());
        assert!(
            !pool.release(old),
            "the old handle cannot free the new occupant"
        );
        assert_eq!(pool.get(new), Some(&5), "the new occupant is untouched");
    }

    #[test]
    fn a_handle_from_another_pool_resolves_to_nothing() {
        let mut first: SlabPool<u32> = SlabPool::new(2).expect("small capacity fits u32");
        let mut second: SlabPool<u32> = SlabPool::new(2).expect("small capacity fits u32");
        let foreign = first.acquire().expect("under capacity");
        let own = second.acquire().expect("under capacity");
        assert_eq!(foreign.index(), own.index(), "same slot in both pools");
        *second.get_mut(own).expect("live handle") = 9;
        assert_eq!(second.get(foreign), None);
        assert!(second.get_mut(foreign).is_none());
        assert!(!second.release(foreign));
        assert_eq!(second.get(own), Some(&9));
    }

    #[test]
    fn a_clone_resolves_the_handles_issued_before_it() {
        let mut pool: SlabPool<u32> = SlabPool::new(2).expect("small capacity fits u32");
        let h = pool.acquire().expect("under capacity");
        *pool.get_mut(h).expect("live handle") = 3;
        let mut copy = pool.clone();
        assert_eq!(copy.get(h), Some(&3), "stored handles survive a clone");
        assert!(copy.release(h));
        assert_eq!(
            copy.get(h),
            None,
            "and go stale in the copy that releases them"
        );
        assert_eq!(pool.get(h), Some(&3), "without touching the original");
    }

    #[test]
    fn released_slot_is_reset_to_default() {
        let mut pool: SlabPool<u32> = SlabPool::new(1).expect("small capacity fits u32");
        let h = pool.acquire().expect("under capacity");
        *pool.get_mut(h).expect("live handle") = 99;
        assert!(pool.release(h));
        let h2 = pool.acquire().expect("slot was released");
        assert_eq!(pool.get(h2), Some(&0));
    }

    #[test]
    fn zero_capacity_is_valid_and_born_exhausted() {
        let mut pool: SlabPool<u32> = SlabPool::new(0).expect("zero capacity is valid");
        assert_eq!(
            (pool.capacity(), pool.in_use(), pool.available()),
            (0, 0, 0)
        );
        assert_eq!(pool.acquire(), None);
    }

    /// The case the constructor used to report as `None`.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_capacity_beyond_the_handle_space_is_a_typed_error() {
        // 2^32 is one past `u32::MAX`; `usize::MAX` is the far end.
        for capacity in [1_usize << 32, usize::MAX] {
            assert_eq!(
                SlabPool::<u8>::new(capacity).err(),
                Some(SlabPoolError::CapacityExceedsHandleSpace { capacity })
            );
        }
    }

    /// A 4 GiB slot type makes `u32::MAX` slots `2^64 - 2^32` bytes, beyond
    /// `isize::MAX`, so the first reservation fails deterministically and
    /// without calling the allocator — no reliance on overcommit. `u32::MAX`
    /// also shows the handle-space check admits its own boundary.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_reservation_that_cannot_be_served_is_a_typed_error() {
        struct Huge {
            _bytes: [u8; 1 << 32],
        }
        impl Default for Huge {
            fn default() -> Self {
                panic!("never materialised: the reservation must fail first")
            }
        }
        let capacity = u32::MAX as usize;
        assert_eq!(
            SlabPool::<Huge>::new(capacity).err(),
            Some(SlabPoolError::AllocationFailed { capacity })
        );
    }
}
