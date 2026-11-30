//! Background reads and progressive sampling of a registered volume.
use super::*;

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
        .ok_or("Lost the connection to the files. Reconnect, then try again.")?;
    let shape = &request.descriptor.shape;
    let stride = reader::volume_stride([shape[0], shape[1], shape[2]], key.edge);
    let sampled = ["x", "y", "z"].map(|name| {
        request
            .descriptor
            .axes
            .iter()
            .position(|a| a.name == name)
            .map_or(0, |i| shape[i].div_ceil(stride))
    });
    let proceed = |done: usize, total: usize| {
        let progress = VolumeProgress {
            shape: sampled,
            percent: 100 * done / total,
        };
        {
            let mut last = request.progress.locked();
            if last.is_none_or(|p| p.shape != sampled || p.percent < progress.percent) {
                *last = Some(progress);
                shared.waker.locked().clone()();
            }
        }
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

pub(super) fn worker(shared: Arc<Shared>, events: mpsc::SyncSender<Completion>) {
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

/// Intermediate grids bridge the wait for the full pane on a slow link. Panes that
/// resolve to the same grid share a cache entry and an in-flight request.
pub(super) fn stages(shape: &[usize], edge: usize) -> Vec<usize> {
    let Ok(shape) = <[usize; 3]>::try_from(shape) else {
        return vec![edge];
    };
    let mut edges: Vec<_> = [crate::imaging::INITIAL_VOLUME_EDGE, 128, 192, 256, edge]
        .map(|step| canonical_edge(shape, step.min(edge)))
        .into();
    edges.dedup();
    edges
}

pub(super) fn canonical_edge(shape: [usize; 3], edge: usize) -> usize {
    shape
        .into_iter()
        .max()
        .unwrap_or(1)
        .div_ceil(reader::volume_stride(shape, edge))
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
