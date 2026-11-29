//! Decoded planes and volumes kept for reuse, newest last, within a byte budget, and the
//! lossy previews of planes not yet held exactly.
use super::*;

/// Lossy previews kept for planes whose exact pixels have not arrived, at most.
const PREVIEWS: usize = 64;

pub(super) struct Cache {
    pub(super) epoch: u64,
    entries: HashMap<Key, Asset>,
    order: VecDeque<Key>,
    pub(super) bytes: usize,
    pub(super) budget: usize,
    /// The last lossy previews of planes not yet held exactly, oldest first: stepping back to a
    /// slice whose exact plane is still on a slow link shows its preview at once.
    previews: VecDeque<(Key, Asset)>,
}

impl Cache {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            epoch: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            budget,
            previews: VecDeque::new(),
        }
    }

    pub(super) fn preview(&self, key: &Key) -> Option<Asset> {
        self.previews
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, a)| a.clone())
    }

    pub(super) fn keep_preview(&mut self, key: Key, asset: Asset) {
        if key.epoch != self.epoch || self.entries.contains_key(&key) {
            return;
        }
        self.previews.retain(|(k, _)| k != &key);
        if self.previews.len() >= PREVIEWS {
            self.previews.pop_front();
        }
        self.previews.push_back((key, asset));
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.previews.clear();
        self.bytes = 0;
    }

    pub(super) fn get(&mut self, key: &Key) -> Option<Asset> {
        let asset = self.entries.get(key)?.clone();
        self.order.retain(|k| k != key);
        self.order.push_back(key.clone());
        Some(asset)
    }

    pub(super) fn insert(&mut self, key: Key, asset: Asset) {
        if key.epoch != self.epoch || asset.bytes() > self.budget {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes();
        }
        self.order.retain(|k| k != &key);
        while self.bytes + asset.bytes() > self.budget || self.entries.len() >= 256 {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(asset) = self.entries.remove(&old) {
                self.bytes -= asset.bytes();
            }
        }
        self.bytes += asset.bytes();
        self.previews.retain(|(k, _)| k != &key);
        self.order.push_back(key.clone());
        self.entries.insert(key, asset);
    }
}
