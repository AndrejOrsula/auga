//! Pre-sized slab pool: all block storage allocated up front, none on the
//! hot path.

/// Handle to a slot in a [`SlabPool`]. Opaque; valid only for the pool
/// that issued it and only until released.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockHandle(u32);

impl BlockHandle {
    /// The slot index this handle refers to.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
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
/// slot is always in the default state.
///
/// ```
/// use auga_core::map::SlabPool;
/// let mut pool: SlabPool<u32> = SlabPool::new(2).unwrap();
/// let a = pool.acquire().unwrap();
/// let b = pool.acquire().unwrap();
/// assert_eq!(pool.acquire(), None, "exhaustion is a value, not a panic");
/// *pool.get_mut(a).unwrap() = 7;
/// assert_eq!(pool.get(a), Some(&7));
/// assert!(pool.release(a));
/// let c = pool.acquire().unwrap();
/// assert_eq!(c, a, "LIFO reuse");
/// assert_eq!(pool.get(c), Some(&0), "reset to default on release");
/// # let _ = b;
/// ```
#[derive(Debug, Clone)]
pub struct SlabPool<T> {
    slots: Vec<T>,
    live: Vec<bool>,
    free: Vec<u32>,
}

impl<T: Default> SlabPool<T> {
    /// A pool of exactly `capacity` slots, each initialised to
    /// `T::default()`, allocated here and never again.
    ///
    /// Returns `None` when `capacity` does not fit the `u32` handle space.
    #[must_use]
    pub fn new(capacity: usize) -> Option<Self> {
        u32::try_from(capacity).ok().map(|cap| Self {
            slots: (0..capacity).map(|_| T::default()).collect(),
            live: vec![false; capacity],
            // Reverse order so pops issue slot 0 first.
            free: (0..cap).rev().collect(),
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
        Some(BlockHandle(slot))
    }

    /// Releases an acquired slot back to the pool, resetting it to
    /// `T::default()`. Returns `false` (and does nothing) when the handle
    /// is not currently live — double release is checked, not undefined.
    pub fn release(&mut self, handle: BlockHandle) -> bool {
        let i = handle.index();
        match (self.slots.get_mut(i), self.live.get_mut(i)) {
            (Some(slot), Some(live @ true)) => {
                *live = false;
                *slot = T::default();
                self.free.push(handle.0);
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
        if *self.live.get(i)? {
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
        if *self.live.get(i)? {
            self.slots.get_mut(i)
        } else {
            None
        }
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
    fn released_slot_is_reset_to_default() {
        let mut pool: SlabPool<u32> = SlabPool::new(1).expect("small capacity fits u32");
        let h = pool.acquire().expect("under capacity");
        *pool.get_mut(h).expect("live handle") = 99;
        assert!(pool.release(h));
        let h2 = pool.acquire().expect("slot was released");
        assert_eq!(pool.get(h2), Some(&0));
    }
}
