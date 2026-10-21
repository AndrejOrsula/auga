//! The Nießner-style sparse block table.
//!
//! A hash table keyed by integer block coordinates stores only occupied
//! blocks — sparsity is the data structure, not an optimisation. Lookup is
//! O(1) through a `HashMap`; **traversal is only ever exposed in sorted
//! [`BlockId`] order**, because hash-order iteration reaching a numeric
//! result is forbidden by the determinism contract.

use std::collections::HashMap;

use super::index::BlockId;

/// A sparse map from [`BlockId`] to `V` with deterministic traversal.
///
/// Internally a `HashMap` (Nießner-style block hashing: O(1) point
/// queries); deliberately **no** unsorted iteration API exists. All
/// traversal goes through [`BlockHash::iter_sorted`] /
/// [`BlockHash::sorted_ids`], which visit entries in ascending `BlockId`
/// (lexicographic `(x, y, z)`) order regardless of insertion order or hash
/// state.
///
/// ```
/// use auga_core::map::{BlockHash, BlockId};
/// let mut h: BlockHash<u32> = BlockHash::with_capacity(8).unwrap();
/// h.insert(BlockId::new(1, 0, 0), 10);
/// h.insert(BlockId::new(-1, 5, 2), 20);
/// h.insert(BlockId::new(0, 0, 0), 30);
/// let order: Vec<_> = h.iter_sorted().map(|(id, _)| id).collect();
/// assert_eq!(order, vec![
///     BlockId::new(-1, 5, 2),
///     BlockId::new(0, 0, 0),
///     BlockId::new(1, 0, 0),
/// ]);
/// ```
#[derive(Debug, Clone)]
pub struct BlockHash<V> {
    map: HashMap<BlockId, V>,
}

impl<V> Default for BlockHash<V> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
        }
    }
}

impl<V> BlockHash<V> {
    /// An empty table pre-sized for `capacity` blocks, so inserts up to the
    /// stated worst case do not rehash on the hot path.
    ///
    /// # Errors
    ///
    /// Returns [`std::collections::TryReserveError`] if the requested
    /// reservation cannot be made.
    pub fn with_capacity(capacity: usize) -> Result<Self, std::collections::TryReserveError> {
        let mut map = HashMap::new();
        map.try_reserve(capacity)?;
        Ok(Self { map })
    }

    /// Number of occupied entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// `true` when no block is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// `true` when `id` has an entry.
    #[must_use]
    pub fn contains(&self, id: BlockId) -> bool {
        self.map.contains_key(&id)
    }

    /// The value stored for `id`, if any. O(1).
    #[must_use]
    pub fn get(&self, id: BlockId) -> Option<&V> {
        self.map.get(&id)
    }

    /// Mutable access to the value stored for `id`, if any. O(1).
    #[must_use]
    pub fn get_mut(&mut self, id: BlockId) -> Option<&mut V> {
        self.map.get_mut(&id)
    }

    /// Inserts or replaces the value for `id`, returning the previous value
    /// if there was one.
    pub fn insert(&mut self, id: BlockId, value: V) -> Option<V> {
        self.map.insert(id, value)
    }

    /// Removes the entry for `id`, returning its value if there was one.
    pub fn remove(&mut self, id: BlockId) -> Option<V> {
        self.map.remove(&id)
    }

    /// All occupied block ids in ascending [`BlockId`] order.
    ///
    /// Allocates one `Vec` per call; hot paths that traverse repeatedly
    /// should hold the result. Deterministic for a given set of keys.
    #[must_use]
    pub fn sorted_ids(&self) -> Vec<BlockId> {
        let mut ids: Vec<BlockId> = self.map.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Iterates entries in ascending [`BlockId`] order — the only traversal
    /// this type offers.
    pub fn iter_sorted(&self) -> impl Iterator<Item = (BlockId, &V)> {
        let mut entries: Vec<(BlockId, &V)> = self.map.iter().map(|(k, v)| (*k, v)).collect();
        entries.sort_unstable_by_key(|(id, _)| *id);
        entries.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrambled_insertion_iterates_sorted() {
        // Deliberately scrambled, duplicated-axis, negative-heavy keys.
        let keys = [
            BlockId::new(5, 0, 0),
            BlockId::new(-3, 7, 1),
            BlockId::new(0, 0, 0),
            BlockId::new(-3, -8, 100),
            BlockId::new(0, -1, 63),
            BlockId::new(5, -2, 9),
            BlockId::new(-3, 7, 0),
        ];
        let mut h: BlockHash<usize> = BlockHash::default();
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(h.insert(*k, i), None);
        }
        let sorted: Vec<BlockId> = h.iter_sorted().map(|(id, _)| id).collect();
        let mut expected = keys.to_vec();
        expected.sort_unstable();
        assert_eq!(sorted, expected);
        assert_eq!(h.sorted_ids(), expected);
        // Values still reachable through the sorted view.
        for (id, v) in h.iter_sorted() {
            assert_eq!(keys[*v], id);
        }
    }

    #[test]
    fn basic_map_operations() {
        let mut h: BlockHash<&str> = BlockHash::with_capacity(4).expect("reserve table");
        let id = BlockId::new(1, 2, 3);
        assert!(h.is_empty());
        assert_eq!(h.insert(id, "a"), None);
        assert_eq!(h.insert(id, "b"), Some("a"));
        assert!(h.contains(id));
        assert_eq!(h.get(id), Some(&"b"));
        *h.get_mut(id).expect("present") = "c";
        assert_eq!(h.remove(id), Some("c"));
        assert_eq!(h.len(), 0);
    }

    #[test]
    fn with_capacity_reserves_requested_slots() {
        let h: BlockHash<()> = BlockHash::with_capacity(32).expect("reserve table");
        assert!(h.map.capacity() >= 32);
    }

    #[test]
    fn with_capacity_reports_reservation_failure() {
        let result = BlockHash::<()>::with_capacity(usize::MAX);
        assert!(result.is_err(), "huge reservation unexpectedly succeeded");
    }

    #[test]
    fn contains_distinguishes_absent_and_present_ids() {
        let mut h = BlockHash::default();
        let present = BlockId::new(-2, 4, 9);
        let absent = BlockId::new(-2, 4, 10);

        assert!(!h.contains(present));
        h.insert(present, ());
        assert!(h.contains(present));
        assert!(!h.contains(absent));
    }
}
