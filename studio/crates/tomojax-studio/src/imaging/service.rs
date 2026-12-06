//! Registered worker-backed plane and volume views.
mod cache;
mod remote;
mod volume;
use cache::Cache;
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
use volume::{canonical_edge, worker};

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
    progress: Arc<Mutex<Option<VolumeProgress>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct VolumeProgress {
    pub shape: [usize; 3],
    pub percent: usize,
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
    progress: Option<VolumeProgress>,
}

#[derive(Clone, Copy)]
pub enum PlanePriority {
    All,
    Main(u32),
}

impl PlanePriority {
    fn includes(self, slot: u32) -> bool {
        match self {
            Self::All => true,
            Self::Main(main) => slot == main,
        }
    }
}

impl VolumeProgress {
    pub fn caption(self) -> String {
        let [x, y, z] = self.shape;
        format!("Loading {x} × {y} × {z} view · {}%", self.percent)
    }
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
            cache: Mutex::new(Cache::new(bytes.clamp(8 * 1024 * 1024, 1024 * 1024 * 1024))),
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
        priority: PlanePriority,
    ) -> bool {
        // Consume completed reads before opening another round of up to MAX_SLOTS fetches.
        let changed = self.poll();
        // A transverse thumbnail or a 3D preview can hold the HDF5 lock for seconds.
        let waiting = self
            .slots
            .iter()
            .any(|(&id, slot)| priority.includes(id) && slot.awaiting_first_plane());
        if !waiting && std::mem::take(&mut self.shared.inbox.locked().waiting_for_plane) {
            self.shared.changed.notify_all();
        }
        let dispatched = self
            .remote
            .as_mut()
            .is_some_and(|r| r.dispatch(engine, &mut self.slots, windows, priority, waiting));
        // A 3D preview reads between plane deliveries, so it never holds back a slice.
        let busy = waiting || self.remote.as_ref().is_some_and(Remote::busy);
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
            return Err("The 3D view needs a volume.".into());
        }
        if !(32..=2048).contains(&max_edge) {
            return Err(
                "Volume preview quality must be between 32 and 2048 voxels per edge.".into(),
            );
        }
        let shape = [
            descriptor.shape[0],
            descriptor.shape[1],
            descriptor.shape[2],
        ];
        let edge = canonical_edge(shape, max_edge);
        self.request(slot, descriptor, None, (edge, slab), encoding)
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
            progress: Default::default(),
        };
        let (cached, preview) = {
            let mut cache = self.shared.cache.locked();
            let cached = cache.get(&key);
            let preview = cached.is_none().then(|| cache.preview(&key)).flatten();
            (cached, preview)
        };
        let mut inbox = self.shared.inbox.locked();
        if inbox.desired.len() >= MAX_SLOTS && !inbox.desired.contains_key(&slot) {
            return Err("Studio already shows 32 images. Close one to open another.".into());
        }
        inbox.desired.insert(slot, request.generation);
        if cached.is_some() || remote_plane {
            inbox.pending.remove(&slot);
        } else {
            inbox.waiting_for_plane = self.slots.values().any(Slot::awaiting_first_plane);
            inbox.pending.insert(slot, request.clone());
        }
        drop(inbox);
        let (displayed, status) = match (&cached, &preview) {
            (Some(_), _) => ((request.generation, true), ImagingStatus::Ready),
            (_, Some(_)) => ((request.generation, false), ImagingStatus::Refining),
            _ => (displayed, ImagingStatus::Loading),
        };
        self.slots.insert(
            slot,
            Slot {
                request: request.clone(),
                progress: None,
                asset: cached
                    .clone()
                    .or_else(|| preview.clone())
                    .or_else(|| previous.and_then(|s| s.asset)),
                displayed,
                status,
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
        for slot in self
            .slots
            .values_mut()
            .filter(|s| s.request.key.plane.is_none())
        {
            let progress = *slot.request.progress.locked();
            changed |= slot.progress != progress;
            slot.progress = progress;
        }
        changed
    }

    pub fn volume_progress(&self, id: u32) -> Option<VolumeProgress> {
        let slot = self.slots.get(&id)?;
        matches!(
            slot.status,
            ImagingStatus::Loading | ImagingStatus::Refining
        )
        .then_some(slot.progress)
        .flatten()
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

    pub fn pending_reads(&self) -> impl Iterator<Item = u32> + '_ {
        self.slots
            .iter()
            .filter(|(_, slot)| {
                matches!(
                    slot.status,
                    ImagingStatus::Loading | ImagingStatus::Refining
                )
            })
            .map(|(&id, _)| id)
    }

    /// Stop reading slot `id`: its pane stops waiting at once, and TomoJAX is asked to stop
    /// the read. Returns why that request could not be sent; the read then runs to its end.
    pub fn cancel_read(&mut self, id: u32, engine: Option<&mut Engine>) -> Result<(), String> {
        let sent = match &mut self.remote {
            Some(remote) => remote.cancel(id, engine),
            None => Ok(()),
        };
        let mut inbox = self.shared.inbox.locked();
        inbox.desired.remove(&id);
        inbox.pending.remove(&id);
        if let Some(slot) = self.slots.get_mut(&id) {
            self.next_generation += 1;
            slot.request.generation = self.next_generation;
            slot.request.lineage = self.next_generation;
            slot.status = if slot.asset.is_some() {
                ImagingStatus::Ready
            } else {
                ImagingStatus::Idle
            };
        }
        drop(inbox);
        sent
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

#[cfg(test)]
mod generation_tests;
