//! Registered worker-backed plane and volume views.
mod remote;
use remote::Remote;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;
use studio_core::{
    engine::{Engine, FileReads},
    pixels::Encoding,
    protocol::Response,
};

use super::{PlaneData, VolumeData, reader};
use studio_core::protocol::ArrayDescriptor;
use studio_core::sync::Locked;

const MAX_SLOTS: usize = 32;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum ImagingStatus {
    #[default]
    Idle,
    Loading,
    Refining,
    Ready,
    Error(String),
}

#[derive(Clone, Debug)]
pub struct LatencySample {
    pub slot: u32,
    pub milliseconds: f64,
    pub cache_hit: bool,
    pub refined: bool,
    pub bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    epoch: u64,
    source: Arc<str>,
    plane: Option<(usize, usize)>,
    edge: usize,
    encoding: Encoding,
}

#[derive(Clone)]
enum Asset {
    Plane(Arc<PlaneData>),
    Volume(Arc<VolumeData>),
}

impl Asset {
    fn bytes(&self) -> usize {
        match self {
            Self::Plane(p) => p.values.len() * 4,
            Self::Volume(v) => v.texels.len() * 2,
        }
    }
}

/// Lossy previews kept for planes whose exact pixels have not arrived, at most.
const PREVIEWS: usize = 64;

struct Cache {
    epoch: u64,
    entries: HashMap<Key, Asset>,
    order: VecDeque<Key>,
    bytes: usize,
    budget: usize,
    /// The last lossy previews of planes not yet held exactly, oldest first: stepping back to a
    /// slice whose exact plane is still on a slow link shows its preview at once.
    previews: VecDeque<(Key, Asset)>,
}

impl Cache {
    fn preview(&self, key: &Key) -> Option<Asset> {
        self.previews
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, a)| a.clone())
    }

    fn keep_preview(&mut self, key: Key, asset: Asset) {
        if key.epoch != self.epoch || self.entries.contains_key(&key) {
            return;
        }
        self.previews.retain(|(k, _)| k != &key);
        if self.previews.len() >= PREVIEWS {
            self.previews.pop_front();
        }
        self.previews.push_back((key, asset));
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.previews.clear();
        self.bytes = 0;
    }

    fn get(&mut self, key: &Key) -> Option<Asset> {
        let asset = self.entries.get(key)?.clone();
        self.order.retain(|k| k != key);
        self.order.push_back(key.clone());
        Some(asset)
    }

    fn insert(&mut self, key: Key, asset: Asset) {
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

#[derive(Clone)]
struct Request {
    slot: u32,
    generation: u64,
    descriptor: Arc<ArrayDescriptor>,
    key: Key,
    crop: Option<super::data::PlaneCrop>,
    submitted: Instant,
    lineage: u64,
    /// Bytes per read of a 3D preview.
    slab: usize,
}

#[derive(Default)]
struct Inbox {
    pending: HashMap<u32, Request>,
    /// Installed under the same lock that removes a pending request. A retired
    /// artifact must never appear idle between queueing and its first file open.
    active: HashMap<u64, Arc<ArrayDescriptor>>,
    desired: HashMap<u32, u64>,
    waiting_for_plane: bool,
    /// Planes are on their way from the worker; a 3D preview's next read waits for them.
    planes_busy: bool,
    stopping: bool,
}

struct Shared {
    files: Mutex<Option<FileReads>>,
    inbox: Mutex<Inbox>,
    changed: Condvar,
    cache: Mutex<Cache>,
    waker: Mutex<rune::Waker>,
}

struct Completion {
    request: Request,
    asset: Result<Asset, String>,
    finished: bool,
    cache_hit: bool,
}

struct Slot {
    request: Request,
    asset: Option<Asset>,
    status: ImagingStatus,
    displayed: (u64, bool),
}

impl Slot {
    fn awaiting_first_plane(&self) -> bool {
        self.request.key.plane.is_some()
            && self.asset.is_none()
            && self.status == ImagingStatus::Loading
    }
}

/// Owns two background readers and a byte-bounded LRU. Hot cache hits need no worker roundtrip.
pub struct Imaging {
    remote: Option<Remote>,
    shared: Arc<Shared>,
    events: Option<mpsc::Receiver<Completion>>,
    threads: Vec<JoinHandle<()>>,
    slots: HashMap<u32, Slot>,
    next_generation: u64,
    epoch: u64,
    timings: VecDeque<LatencySample>,
}

impl Default for Imaging {
    fn default() -> Self {
        Self::with_budget(256 * 1024 * 1024)
    }
}

impl Imaging {
    pub fn with_budget(bytes: usize) -> Self {
        let shared = Arc::new(Shared {
            files: Mutex::new(None),
            inbox: Mutex::new(Inbox::default()),
            changed: Condvar::new(),
            cache: Mutex::new(Cache {
                epoch: 0,
                entries: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
                budget: bytes.clamp(8 * 1024 * 1024, 1024 * 1024 * 1024),
                previews: VecDeque::new(),
            }),
            waker: Mutex::new(Arc::new(|| {})),
        });
        let (send, events) = mpsc::sync_channel(16);
        let threads = (0..2)
            .map(|_| {
                let shared = shared.clone();
                let send = send.clone();
                std::thread::spawn(move || worker(shared, send))
            })
            .collect();
        Self {
            remote: Some(Remote::new(shared.clone())),
            shared,
            events: Some(events),
            threads,
            slots: HashMap::new(),
            next_generation: 0,
            epoch: 0,
            timings: VecDeque::new(),
        }
    }

    pub fn bind(&mut self, engine: &Engine) {
        *self.shared.files.locked() = Some(engine.files());
    }
    pub fn dispatch(
        &mut self,
        engine: &mut Engine,
        windows: &[Option<[f32; 2]>],
        primary: Option<u32>,
    ) -> bool {
        // Consume completed reads before opening another round of up to MAX_SLOTS fetches.
        let changed = self.poll();
        // A transverse thumbnail or a 3D preview can hold the HDF5 lock for seconds.
        let first = primary.filter(|id| self.slots.get(id).is_some_and(Slot::awaiting_first_plane));
        if first.is_none() && std::mem::take(&mut self.shared.inbox.locked().waiting_for_plane) {
            self.shared.changed.notify_all();
        }
        let dispatched = self
            .remote
            .as_mut()
            .is_some_and(|r| r.dispatch(engine, &mut self.slots, windows, first));
        // A 3D preview reads between plane deliveries, so it never holds back a slice.
        let busy = first.is_some() || self.remote.as_ref().is_some_and(Remote::busy);
        let mut inbox = self.shared.inbox.locked();
        if inbox.planes_busy != busy {
            inbox.planes_busy = busy;
            self.shared.changed.notify_all();
        }
        dispatched || changed
    }

    pub fn worker_reply(&mut self, response: Response, stale: bool) -> Option<Response> {
        match &mut self.remote {
            Some(remote) => remote.receive(response, stale),
            None => Some(response),
        }
    }

    /// Drop the connection's request IDs and decoder. Displayed samples stay
    /// available until a source changes or the next worker verifies the project.
    pub fn detach(&mut self) {
        *self.shared.files.locked() = None;
        if self.remote.is_some() {
            self.remote = Some(Remote::new(self.shared.clone()));
        }
    }

    pub fn disconnected(&mut self) {
        if self.remote.is_some() {
            self.detach();
            self.shared.cache.locked().clear();
            for slot in self
                .slots
                .values_mut()
                .filter(|s| s.request.key.plane.is_some())
            {
                self.next_generation += 1;
                slot.request.generation = self.next_generation;
                slot.request.lineage = self.next_generation;
                slot.request.crop = None;
                slot.asset = None;
                slot.status = ImagingStatus::Loading;
            }
        }
    }

    pub fn set_waker(&mut self, waker: rune::Waker) {
        *self.shared.waker.locked() = waker;
    }

    pub fn request_plane(
        &mut self,
        slot: u32,
        descriptor: ArrayDescriptor,
        axis: usize,
        index: usize,
        max_edge: usize,
    ) -> Result<(), String> {
        reader::validate(&descriptor)?;
        if axis >= descriptor.shape.len()
            || (descriptor.shape.len() == 3 && index >= descriptor.shape[axis])
        {
            return Err("The requested slice is outside the dataset.".into());
        }
        if !(32..=4096).contains(&max_edge) {
            return Err("Slice quality must be between 32 and 4096 pixels.".into());
        }
        let longest = descriptor
            .shape
            .iter()
            .enumerate()
            .filter(|(a, _)| descriptor.shape.len() == 2 || *a != axis)
            .map(|(_, &length)| length)
            .max()
            .unwrap_or(max_edge);
        self.request(
            slot,
            descriptor,
            Some((axis, index)),
            (max_edge.min(longest), 0),
            Encoding::Float32,
        )
    }

    /// Keep the settled overview on screen while the pane refines its new crop.
    pub fn view_region(&mut self, id: u32, display: Option<&super::DisplaySettings>) -> bool {
        let Some(slot) = self.slots.get_mut(&id) else {
            return false;
        };
        let Some(Asset::Plane(overview)) = &mut slot.asset else {
            return false;
        };
        if slot.request.crop.is_none() && slot.status != ImagingStatus::Ready {
            return false;
        }
        let crop = display.and_then(|d| overview.visible_region(d, slot.request.key.edge));
        if crop == slot.request.crop {
            return false;
        }
        self.next_generation += 1;
        slot.request.generation = self.next_generation;
        slot.request.crop = crop;
        slot.request.submitted = Instant::now();
        Arc::make_mut(overview).detail = None;
        slot.status = if crop.is_some() {
            ImagingStatus::Refining
        } else {
            slot.displayed = (self.next_generation, true);
            ImagingStatus::Ready
        };
        let wake = self.shared.waker.locked().clone();
        wake();
        true
    }

    /// Asks for a 3D preview up to `max_edge` voxels a side, read `slab` bytes at a time. It
    /// arrives coarse first and refines; each read waits while planes are in flight.
    pub fn request_volume(
        &mut self,
        slot: u32,
        descriptor: ArrayDescriptor,
        (max_edge, slab): (usize, usize),
        encoding: Encoding,
    ) -> Result<(), String> {
        reader::validate(&descriptor)?;
        if descriptor.shape.len() != 3 {
            return Err("Volume rendering requires a three-dimensional array.".into());
        }
        if !(32..=2048).contains(&max_edge) {
            return Err(
                "Volume preview quality must be between 32 and 2048 voxels per edge.".into(),
            );
        }
        self.request(slot, descriptor, None, (max_edge, slab), encoding)
    }

    fn request(
        &mut self,
        slot: u32,
        descriptor: ArrayDescriptor,
        plane: Option<(usize, usize)>,
        (edge, slab): (usize, usize),
        encoding: Encoding,
    ) -> Result<(), String> {
        if self.events.is_none() {
            return Err("The image reader has been shut down.".into());
        }
        let key = Key {
            epoch: self.epoch,
            source: serde_json::to_string(&descriptor)
                .map_err(|e| e.to_string())?
                .into(),
            plane,
            edge,
            encoding,
        };
        if self
            .slots
            .get(&slot)
            .is_some_and(|s| s.request.key == key && !matches!(s.status, ImagingStatus::Error(_)))
        {
            return Ok(());
        }
        self.next_generation += 1;
        let remote_plane = plane.is_some();
        let previous = self.slots.remove(&slot).filter(|s| {
            s.request.key.source == key.source
                && s.request.key.plane.map(|p| p.0) == plane.map(|p| p.0)
        });
        let lineage = previous
            .as_ref()
            .map_or(self.next_generation, |s| s.request.lineage);
        let displayed = previous.as_ref().map_or((0, false), |s| s.displayed);
        if previous.is_none()
            && let Some(remote) = &mut self.remote
        {
            remote.clear(slot);
        }
        let request = Request {
            slot,
            generation: self.next_generation,
            descriptor: Arc::new(descriptor),
            key: key.clone(),
            crop: None,
            submitted: Instant::now(),
            lineage,
            slab,
        };
        let (cached, preview) = {
            let mut cache = self.shared.cache.locked();
            let cached = cache.get(&key);
            let preview = cached.is_none().then(|| cache.preview(&key)).flatten();
            (cached, preview)
        };
        let mut inbox = self.shared.inbox.locked();
        if inbox.desired.len() >= MAX_SLOTS && !inbox.desired.contains_key(&slot) {
            return Err("The workbench already has 32 active image views.".into());
        }
        inbox.desired.insert(slot, request.generation);
        if cached.is_some() || remote_plane {
            inbox.pending.remove(&slot);
        } else {
            inbox.waiting_for_plane = self.slots.values().any(Slot::awaiting_first_plane);
            inbox.pending.insert(slot, request.clone());
        }
        drop(inbox);
        self.slots.insert(
            slot,
            Slot {
                request: request.clone(),
                asset: cached
                    .clone()
                    .or_else(|| preview.clone())
                    .or_else(|| previous.and_then(|s| s.asset)),
                displayed: match (&cached, &preview) {
                    (Some(_), _) => (request.generation, true),
                    (None, Some(_)) => (request.generation, false),
                    (None, None) => displayed,
                },
                status: match (&cached, &preview) {
                    (Some(_), _) => ImagingStatus::Ready,
                    (None, Some(_)) => ImagingStatus::Refining,
                    (None, None) => ImagingStatus::Loading,
                },
            },
        );
        if let Some(asset) = cached {
            self.record(&request, &asset, true, true);
        } else if remote_plane {
            let wake = self.shared.waker.locked().clone();
            wake();
        } else {
            self.shared.changed.notify_one();
        }
        Ok(())
    }

    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Some(event) = self
            .events
            .as_ref()
            .and_then(|r| r.try_recv().ok())
            .or_else(|| self.remote.as_ref().and_then(Remote::poll))
        {
            changed |= self.install(event);
        }
        changed
    }

    fn install(&mut self, event: Completion) -> bool {
        let Some(slot) = self.slots.get_mut(&event.request.slot) else {
            return false;
        };
        let current = slot.request.generation == event.request.generation;
        let arrival = (event.request.generation, event.finished);
        let interim = event.request.crop.is_none()
            && slot.request.crop.is_none()
            && !event.finished
            && matches!(&event.asset, Ok(Asset::Plane(p)) if !p.lossless)
            && event.request.lineage == slot.request.lineage;
        if arrival < slot.displayed || (!current && !interim) {
            return false;
        }
        match event.asset {
            Ok(asset) => {
                if event.request.crop.is_some() {
                    let (Some(Asset::Plane(overview)), Asset::Plane(detail)) =
                        (&mut slot.asset, &asset)
                    else {
                        return false;
                    };
                    Arc::make_mut(overview).detail = Some(detail.clone());
                } else {
                    slot.asset = Some(asset.clone());
                }
                slot.displayed = arrival;
                slot.status = if !current {
                    ImagingStatus::Loading
                } else if event.finished {
                    ImagingStatus::Ready
                } else {
                    ImagingStatus::Refining
                };
                if event.request.key.plane.is_some() && event.request.crop.is_none() {
                    let mut cache = self.shared.cache.locked();
                    if event.finished {
                        cache.insert(event.request.key.clone(), asset.clone());
                    } else {
                        cache.keep_preview(event.request.key.clone(), asset.clone());
                    }
                }
                self.record(&event.request, &asset, event.cache_hit, event.finished);
            }
            // The previous pixels are no longer the requested plane.
            Err(error) => {
                if event.request.crop.is_none() {
                    slot.asset = None;
                }
                slot.status = ImagingStatus::Error(error);
            }
        }
        true
    }

    fn record(&mut self, request: &Request, asset: &Asset, cache_hit: bool, refined: bool) {
        self.timings.push_back(LatencySample {
            slot: request.slot,
            milliseconds: request.submitted.elapsed().as_secs_f64() * 1000.,
            cache_hit,
            refined,
            bytes: asset.bytes(),
        });
        if self.timings.len() > 256 {
            self.timings.pop_front();
        }
    }

    pub fn plane(&self, slot: u32) -> Option<&Arc<PlaneData>> {
        match self.slots.get(&slot)?.asset.as_ref()? {
            Asset::Plane(p) => Some(p),
            _ => None,
        }
    }
    pub fn volume(&self, slot: u32) -> Option<&Arc<VolumeData>> {
        match self.slots.get(&slot)?.asset.as_ref()? {
            Asset::Volume(v) => Some(v),
            _ => None,
        }
    }
    pub fn status(&self, slot: u32) -> &ImagingStatus {
        self.slots
            .get(&slot)
            .map_or(&ImagingStatus::Idle, |s| &s.status)
    }
    pub fn cache_bytes(&self) -> usize {
        self.shared.cache.locked().bytes
    }
    pub fn timings(&self) -> &VecDeque<LatencySample> {
        &self.timings
    }

    pub fn retain_source(&mut self, slot: u32, descriptor: &ArrayDescriptor, axis: Option<usize>) {
        if self.slots.get(&slot).is_some_and(|s| {
            s.request.descriptor.as_ref() != descriptor || s.request.key.plane.map(|p| p.0) != axis
        }) {
            self.clear(slot);
        }
    }

    pub fn clear(&mut self, slot: u32) {
        if let Some(remote) = &mut self.remote {
            remote.clear(slot);
        }
        self.slots.remove(&slot);
        let mut inbox = self.shared.inbox.locked();
        inbox.desired.remove(&slot);
        inbox.pending.remove(&slot);
    }

    /// After the caller clears/rebinds every obsolete view, this remains true
    /// until pending reads, refinements and neighbor prefetch have all stopped
    /// using the scalar *and coordinate* artifacts. Decoded cache entries own
    /// their bytes and do not retain a filesystem lease.
    pub fn artifacts_in_use(&self, artifacts: &BTreeSet<String>) -> bool {
        if artifacts.is_empty() {
            return false;
        }
        if self.remote.as_ref().is_some_and(|r| r.uses(artifacts)) {
            return true;
        }
        let inbox = self.shared.inbox.locked();
        inbox
            .pending
            .values()
            .map(|request| &request.descriptor)
            .chain(inbox.active.values())
            .any(|descriptor| {
                descriptor
                    .artifacts()
                    .any(|artifact| artifacts.contains(artifact))
            })
    }

    /// Forget all decoded data after project replacement, relinking or explicit source
    /// refresh. No filesystem checks run on hot navigation; the project owns this boundary.
    /// An epoch prevents a reader already working on old storage from repopulating the cache.
    pub fn invalidate(&mut self) {
        if let Some(remote) = &mut self.remote {
            remote.invalidate();
        }
        self.epoch += 1;
        self.slots.clear();
        {
            let mut inbox = self.shared.inbox.locked();
            inbox.pending.clear();
            inbox.desired.clear();
        }
        let mut cache = self.shared.cache.locked();
        cache.epoch = self.epoch;
        cache.clear();
    }

    pub fn shutdown(&mut self) {
        self.remote.take();
        {
            let mut inbox = self.shared.inbox.locked();
            inbox.stopping = true;
            inbox.pending.clear();
        }
        self.shared.changed.notify_all();
        self.events.take();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        self.slots.clear();
    }
}

impl Drop for Imaging {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn current(shared: &Shared, request: &Request) -> bool {
    let inbox = shared.inbox.locked();
    !inbox.stopping && inbox.desired.get(&request.slot) == Some(&request.generation)
}

fn load(shared: &Shared, request: &Request, key: &Key) -> Result<(Asset, bool), String> {
    if let Some(asset) = shared.cache.locked().get(key) {
        return Ok((asset, true));
    }
    let files = shared
        .files
        .locked()
        .clone()
        .ok_or("The file worker is disconnected")?;
    let proceed = || {
        let inbox = shared.inbox.locked();
        let waiting = |inbox: &mut Inbox| {
            inbox.planes_busy
                && !inbox.stopping
                && inbox.desired.get(&request.slot) == Some(&request.generation)
        };
        let inbox = shared
            .changed
            .wait_while(inbox, waiting)
            .unwrap_or_else(PoisonError::into_inner);
        !inbox.stopping && inbox.desired.get(&request.slot) == Some(&request.generation)
    };
    let asset = Asset::Volume(Arc::new(reader::volume(
        &files,
        &request.descriptor,
        (key.edge, request.slab),
        key.encoding,
        &proceed,
    )?));
    shared.cache.locked().insert(key.clone(), asset.clone());
    Ok((asset, false))
}

fn worker(shared: Arc<Shared>, events: mpsc::SyncSender<Completion>) {
    loop {
        let request = {
            let inbox = shared.inbox.locked();
            let mut inbox = shared
                .changed
                .wait_while(inbox, |inbox| {
                    (inbox.pending.is_empty() || inbox.waiting_for_plane) && !inbox.stopping
                })
                .unwrap_or_else(PoisonError::into_inner);
            if inbox.stopping {
                return;
            }
            let slot = inbox
                .pending
                .values()
                .max_by_key(|request| request.generation)
                .map(|request| request.slot);
            let Some(request) = slot.and_then(|slot| inbox.pending.remove(&slot)) else {
                continue;
            };
            inbox
                .active
                .insert(request.generation, request.descriptor.clone());
            request
        };
        let _reading = ActiveRead {
            shared: &shared,
            generation: request.generation,
        };
        let edges = stages(&request.descriptor.shape, request.key.edge);
        for (i, edge) in edges.iter().enumerate() {
            if !current(&shared, &request) {
                break;
            }
            let mut key = request.key.clone();
            key.edge = *edge;
            let result = load(&shared, &request, &key);
            if !current(&shared, &request) {
                break;
            }
            let (asset, cache_hit) = match result {
                Ok((a, hit)) => (Ok(a), hit),
                Err(e) => (Err(e), false),
            };
            let failed = asset.is_err();
            if events
                .send(Completion {
                    request: request.clone(),
                    asset,
                    finished: i + 1 == edges.len(),
                    cache_hit,
                })
                .is_err()
            {
                return;
            }
            let wake = shared.waker.locked().clone();
            wake();
            if failed {
                break;
            }
        }
    }
}

/// The edges a 3D preview arrives at: a coarse one that shows something at once, one that
/// is already usable, then the requested one; steps that would read the same samples are
/// skipped.
fn stages(shape: &[usize], edge: usize) -> Vec<usize> {
    let Ok(shape) = <[usize; 3]>::try_from(shape) else {
        return vec![edge];
    };
    let mut edges: Vec<usize> = vec![];
    for step in [80, 192, edge] {
        let step = step.min(edge);
        let stride = reader::volume_stride(shape, step);
        if edges
            .last()
            .is_none_or(|&last| reader::volume_stride(shape, last) > stride)
        {
            edges.push(step);
        }
    }
    edges
}

struct ActiveRead<'a> {
    shared: &'a Shared,
    generation: u64,
}
impl Drop for ActiveRead<'_> {
    fn drop(&mut self) {
        self.shared.inbox.locked().active.remove(&self.generation);
        let wake = self.shared.waker.locked().clone();
        wake();
    }
}

#[cfg(test)]
mod generation_tests;
