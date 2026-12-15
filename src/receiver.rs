//! L1 Representative Receiver Hub.
//!
//! A single persistent TCP connection to the representative server, multiplexed
//! by a monotonic request id. High priority work (`PREFETCH` / `REPACK`) is
//! queued on its own channel and awaited with a deadline; `TRIGGER` work is
//! fire-and-forget on a second channel so inference is never blocked.
//!
//! The connection itself is owned by a small background connection manager
//! that reconnects with exponential backoff and jitter, sends `PING`
//! keep-alives, and gates traffic through an atomic three-state circuit
//! breaker. Every response is folded into the local hot cache and published as
//! an immutable snapshot before the waiting caller is woken.
//!
//! `std` only, safe Rust, zero external crates.

use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver as MpscReceiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::exoskeleton::SlotRole;
use crate::l1_cache::{
    L1CacheSnapshot, L1HotCache, L1SnapshotHandle, DEFAULT_MAX_ARENA_BYTES, DEFAULT_MAX_CHUNKS,
};
use crate::net_proto::{
    auth_proof_for_token, AuthReq, AuthResp, ErrorResp, Frame, IngestReq, IngestResp, Opcode,
    PingPayload, PrefetchReq, PrefetchResp, ProtoError, RepackEvent, RepackReq, RepackResp,
    TriggerReq, TriggerResp, VocabTriggerId, FLAG_COMPRESSED_RGB_LZSS, FLAG_HIGH_PRIORITY,
    FLAG_INSUFFICIENT_U4, FLAG_SHARD_EPOCH_CHANGED,
};
use crate::pnrlm4::XorShift64;

/// Why the receiver had to fall back to a local answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemoteFallbackReason {
    /// The remote did not answer before the per-request deadline.
    Timeout,
    /// The circuit breaker is open and the request was never attempted.
    CircuitOpen,
    /// No live connection to the representative server.
    IoDisconnected,
    /// A header or payload checksum did not match.
    ChecksumMismatch,
    /// The remote answered with an unusable frame.
    ProtocolError,
    /// The remote answered with its `U4` insufficiency flag: it has no grounded evidence for
    /// this query right now, but the link itself is healthy (a `REPACK` may still refill it).
    InsufficientEvidence,
    /// The remote answered, but had nothing useful to contribute.
    ZeroHits,
}

/// Three-state circuit breaker over the persistent link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CircuitState {
    Closed = 0,
    Open = 1,
    HalfOpen = 2,
}

impl CircuitState {
    fn from_u8(value: u8) -> Self {
        match value {
            1 => CircuitState::Open,
            2 => CircuitState::HalfOpen,
            _ => CircuitState::Closed,
        }
    }
}

/// Tunables for [`RepresentativeReceiver`].
#[derive(Clone)]
pub struct ReceiverConfig {
    pub addr: String,
    pub connect_timeout_ms: u64,
    pub prefetch_timeout_ms: u64,
    pub repack_timeout_ms: u64,
    pub max_inflight: usize,
    pub high_queue_cap: usize,
    pub trigger_queue_cap: usize,
    pub cb_failure_threshold: u32,
    pub cb_half_open_ms: u64,
    pub keepalive_ms: u64,
    pub max_cache_bytes: usize,
    pub max_cache_chunks: usize,
    pub max_classification: u8,
    pub max_prefetch_chunks: u16,
    pub max_trigger_chunks: u8,
    pub compress: bool,
    pub auth_token: Option<String>,
}

impl fmt::Debug for ReceiverConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReceiverConfig")
            .field("addr", &self.addr)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("prefetch_timeout_ms", &self.prefetch_timeout_ms)
            .field("repack_timeout_ms", &self.repack_timeout_ms)
            .field("max_inflight", &self.max_inflight)
            .field("high_queue_cap", &self.high_queue_cap)
            .field("trigger_queue_cap", &self.trigger_queue_cap)
            .field("cb_failure_threshold", &self.cb_failure_threshold)
            .field("cb_half_open_ms", &self.cb_half_open_ms)
            .field("keepalive_ms", &self.keepalive_ms)
            .field("max_cache_bytes", &self.max_cache_bytes)
            .field("max_cache_chunks", &self.max_cache_chunks)
            .field("max_classification", &self.max_classification)
            .field("max_prefetch_chunks", &self.max_prefetch_chunks)
            .field("max_trigger_chunks", &self.max_trigger_chunks)
            .field("compress", &self.compress)
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

impl Default for ReceiverConfig {
    fn default() -> Self {
        ReceiverConfig {
            addr: "127.0.0.1:9470".into(),
            connect_timeout_ms: 50,
            prefetch_timeout_ms: 12,
            repack_timeout_ms: 20,
            max_inflight: 256,
            high_queue_cap: 64,
            trigger_queue_cap: 64,
            cb_failure_threshold: 3,
            cb_half_open_ms: 500,
            keepalive_ms: 5000,
            max_cache_bytes: DEFAULT_MAX_ARENA_BYTES,
            max_cache_chunks: DEFAULT_MAX_CHUNKS,
            max_classification: 1,
            max_prefetch_chunks: 16,
            max_trigger_chunks: 4,
            compress: true,
            auth_token: None,
        }
    }
}

/// Lightweight read-only receiver statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiverStats {
    pub shard_epoch: u32,
    pub l1_chunks: usize,
    pub l1_arena_bytes: usize,
    pub connected: bool,
}

/// Local or remote supplier of L1 snapshots.
pub trait KnowledgeSource: Send + Sync {
    fn current_snapshot(&self) -> Arc<L1CacheSnapshot>;

    fn read_snapshot_wait_free(
        &self,
        local_cache: &mut Arc<L1CacheSnapshot>,
    ) -> Arc<L1CacheSnapshot>;

    fn prefetch(
        &self,
        query: &str,
        domains: &[u16],
        budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason>;

    fn try_trigger_async(&self, vocab_ids: &[VocabTriggerId], active_domain: u16);

    fn repack(
        &self,
        event: RepackEvent,
        domains: &[u16],
        ident_keys: &[String],
        spec_texts: &[String],
        budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason>;
}

/// Always-offline knowledge source; every remote call reports disconnection.
pub struct OfflineKnowledgeSource {
    snapshot: Arc<L1CacheSnapshot>,
}

impl OfflineKnowledgeSource {
    pub fn new() -> Self {
        OfflineKnowledgeSource {
            snapshot: Arc::new(L1CacheSnapshot::empty()),
        }
    }
}

impl Default for OfflineKnowledgeSource {
    fn default() -> Self {
        OfflineKnowledgeSource::new()
    }
}

impl KnowledgeSource for OfflineKnowledgeSource {
    fn current_snapshot(&self) -> Arc<L1CacheSnapshot> {
        Arc::clone(&self.snapshot)
    }

    fn read_snapshot_wait_free(
        &self,
        local_cache: &mut Arc<L1CacheSnapshot>,
    ) -> Arc<L1CacheSnapshot> {
        *local_cache = Arc::clone(&self.snapshot);
        Arc::clone(&self.snapshot)
    }

    fn prefetch(
        &self,
        _query: &str,
        _domains: &[u16],
        _budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        Err(RemoteFallbackReason::IoDisconnected)
    }

    fn try_trigger_async(&self, _vocab_ids: &[VocabTriggerId], _active_domain: u16) {}

    fn repack(
        &self,
        _event: RepackEvent,
        _domains: &[u16],
        _ident_keys: &[String],
        _spec_texts: &[String],
        _budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        Err(RemoteFallbackReason::IoDisconnected)
    }
}

/// A frame queued for one of the two writer channels.
struct Outgoing {
    frame: Frame,
    request_id: u64,
}

/// One in-flight request and its eventual outcome.
struct WaitSlot {
    done: bool,
    outcome: Option<Result<Arc<L1CacheSnapshot>, RemoteFallbackReason>>,
}

/// One in-flight live ingest request and its eventual outcome.
struct IngestWaitSlot {
    done: bool,
    outcome: Option<Result<IngestResp, RemoteFallbackReason>>,
}

/// Hot cache plus its published snapshot handle, kept behind one lock so that
/// a mutation and its publication are never observed apart.
struct CacheCore {
    hot: L1HotCache,
    handle: L1SnapshotHandle,
}

impl CacheCore {
    fn commit<F>(&mut self, update: F) -> Arc<L1CacheSnapshot>
    where
        F: FnOnce(&mut L1HotCache),
    {
        update(&mut self.hot);
        let snapshot = self.hot.build_snapshot();
        self.handle.publish(Arc::clone(&snapshot));
        snapshot
    }
}

/// State shared by the public handle and every background thread.
struct Shared {
    config: ReceiverConfig,
    base: Instant,
    request_id: AtomicU64,
    circuit: AtomicU8,
    opened_at_ms: AtomicU64,
    failures: AtomicU32,
    inflight: AtomicU32,
    last_epoch: AtomicU32,
    online: AtomicBool,
    shutdown: AtomicBool,
    cache: Mutex<CacheCore>,
    waiters: Mutex<HashMap<u64, WaitSlot>>,
    waiters_cv: Condvar,
    ingest_waiters: Mutex<HashMap<u64, IngestWaitSlot>>,
    ingest_cv: Condvar,
    conn: Mutex<Option<TcpStream>>,
    conn_cv: Condvar,
    ctrl: Mutex<Option<TcpStream>>,
    reader: Mutex<Option<JoinHandle<()>>>,
    high_tx: SyncSender<Outgoing>,
    trigger_tx: SyncSender<Outgoing>,
}

impl Shared {
    fn now_ms(&self) -> u64 {
        self.base.elapsed().as_millis() as u64
    }

    fn next_request_id(&self) -> u64 {
        self.request_id.fetch_add(1, Ordering::Relaxed)
    }

    fn epoch(&self) -> u32 {
        self.last_epoch.load(Ordering::Acquire)
    }

    fn is_online(&self) -> bool {
        self.online.load(Ordering::Acquire)
    }

    fn ready(&self) -> bool {
        !self.shutdown.load(Ordering::Acquire) && self.is_online()
    }

    fn circuit_state(&self) -> CircuitState {
        CircuitState::from_u8(self.circuit.load(Ordering::Acquire))
    }

    fn record_success(&self) {
        self.failures.store(0, Ordering::Release);
        if self.circuit_state() != CircuitState::Closed {
            self.circuit
                .store(CircuitState::Closed as u8, Ordering::Release);
        }
    }

    fn record_failure(&self) {
        let previous = self.failures.fetch_add(1, Ordering::AcqRel).saturating_add(1);
        let threshold = self.config.cb_failure_threshold.max(1);
        if previous >= threshold || self.circuit_state() == CircuitState::HalfOpen {
            self.opened_at_ms.store(self.now_ms(), Ordering::Release);
            self.circuit.store(CircuitState::Open as u8, Ordering::Release);
        }
    }

    fn allow_request(&self) -> bool {
        match self.circuit_state() {
            CircuitState::Closed => true,
            CircuitState::HalfOpen => true,
            CircuitState::Open => {
                let opened = self.opened_at_ms.load(Ordering::Acquire);
                if self.now_ms().saturating_sub(opened) >= self.config.cb_half_open_ms {
                    self.circuit
                        .store(CircuitState::HalfOpen as u8, Ordering::Release);
                    true
                } else {
                    false
                }
            }
        }
    }

    fn request_flags(&self) -> u16 {
        let mut flags = FLAG_HIGH_PRIORITY;
        if self.config.compress {
            flags |= FLAG_COMPRESSED_RGB_LZSS;
        }
        flags
    }

    fn trigger_flags(&self) -> u16 {
        if self.config.compress {
            FLAG_COMPRESSED_RGB_LZSS
        } else {
            0
        }
    }

    fn commit<F>(&self, update: F) -> Arc<L1CacheSnapshot>
    where
        F: FnOnce(&mut L1HotCache),
    {
        let mut core = self.cache.lock().unwrap();
        core.commit(update)
    }

    fn apply_epoch(&self, epoch: u32) {
        self.last_epoch.store(epoch, Ordering::Release);
        let mut core = self.cache.lock().unwrap();
        core.commit(|hot| hot.purge_stale_epoch(epoch));
    }

    fn reserve_waiter(&self, request_id: u64) -> bool {
        let limit = self.config.max_inflight.max(1) as u32;
        loop {
            let current = self.inflight.load(Ordering::Acquire);
            if current >= limit {
                return false;
            }
            if self
                .inflight
                .compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        let mut waiters = self.waiters.lock().unwrap();
        waiters.insert(
            request_id,
            WaitSlot {
                done: false,
                outcome: None,
            },
        );
        true
    }

    fn discard_waiter(&self, request_id: u64) {
        let mut waiters = self.waiters.lock().unwrap();
        if waiters.remove(&request_id).is_some() {
            self.inflight.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn complete(
        &self,
        request_id: u64,
        outcome: Result<Arc<L1CacheSnapshot>, RemoteFallbackReason>,
    ) {
        let mut waiters = self.waiters.lock().unwrap();
        if let Some(slot) = waiters.get_mut(&request_id) {
            if !slot.done {
                slot.done = true;
                slot.outcome = Some(outcome);
            }
        }
        drop(waiters);
        self.waiters_cv.notify_all();
    }

    fn fail_all(&self, reason: RemoteFallbackReason) {
        let mut waiters = self.waiters.lock().unwrap();
        for slot in waiters.values_mut() {
            if !slot.done {
                slot.done = true;
                slot.outcome = Some(Err(reason));
            }
        }
        drop(waiters);
        self.waiters_cv.notify_all();
        let mut ingests = self.ingest_waiters.lock().unwrap();
        for slot in ingests.values_mut() {
            if !slot.done {
                slot.done = true;
                slot.outcome = Some(Err(reason));
            }
        }
        drop(ingests);
        self.ingest_cv.notify_all();
    }

    fn reserve_ingest_waiter(&self, request_id: u64) -> bool {
        let limit = self.config.max_inflight.max(1) as u32;
        loop {
            let current = self.inflight.load(Ordering::Acquire);
            if current >= limit {
                return false;
            }
            if self
                .inflight
                .compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        let mut waiters = self.ingest_waiters.lock().unwrap();
        waiters.insert(
            request_id,
            IngestWaitSlot {
                done: false,
                outcome: None,
            },
        );
        true
    }

    fn discard_ingest_waiter(&self, request_id: u64) {
        let mut waiters = self.ingest_waiters.lock().unwrap();
        if waiters.remove(&request_id).is_some() {
            self.inflight.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn complete_ingest(&self, request_id: u64, outcome: Result<IngestResp, RemoteFallbackReason>) {
        let mut waiters = self.ingest_waiters.lock().unwrap();
        if let Some(slot) = waiters.get_mut(&request_id) {
            if !slot.done {
                slot.done = true;
                slot.outcome = Some(outcome);
            }
        }
        drop(waiters);
        self.ingest_cv.notify_all();
    }

    fn wait_for_ingest(
        &self,
        request_id: u64,
        timeout: Duration,
    ) -> Result<IngestResp, RemoteFallbackReason> {
        let deadline = Instant::now() + timeout;
        let mut waiters = self.ingest_waiters.lock().unwrap();
        loop {
            let done = match waiters.get(&request_id) {
                Some(slot) => slot.done,
                None => return Err(RemoteFallbackReason::IoDisconnected),
            };
            if done {
                let slot = match waiters.remove(&request_id) {
                    Some(slot) => slot,
                    None => return Err(RemoteFallbackReason::ProtocolError),
                };
                self.inflight.fetch_sub(1, Ordering::AcqRel);
                return match slot.outcome {
                    Some(outcome) => outcome,
                    None => Err(RemoteFallbackReason::ProtocolError),
                };
            }
            let now = Instant::now();
            if now >= deadline {
                waiters.remove(&request_id);
                self.inflight.fetch_sub(1, Ordering::AcqRel);
                return Err(RemoteFallbackReason::Timeout);
            }
            let (next, _) = self
                .ingest_cv
                .wait_timeout(waiters, deadline - now)
                .unwrap();
            waiters = next;
        }
    }

    fn submit_ingest(
        &self,
        frame: Frame,
        request_id: u64,
        timeout: Duration,
    ) -> Result<IngestResp, RemoteFallbackReason> {
        if !self.reserve_ingest_waiter(request_id) {
            return Err(RemoteFallbackReason::ProtocolError);
        }
        if self
            .high_tx
            .try_send(Outgoing { frame, request_id })
            .is_err()
        {
            self.discard_ingest_waiter(request_id);
            return Err(RemoteFallbackReason::ProtocolError);
        }
        let result = self.wait_for_ingest(request_id, timeout);
        match &result {
            Ok(_) => self.record_success(),
            Err(reason) => {
                if matches!(
                    reason,
                    RemoteFallbackReason::ZeroHits | RemoteFallbackReason::InsufficientEvidence
                ) {
                    self.record_success();
                } else {
                    self.record_failure();
                }
            }
        }
        result
    }

    fn wait_for(
        &self,
        request_id: u64,
        timeout: Duration,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        let deadline = Instant::now() + timeout;
        let mut waiters = self.waiters.lock().unwrap();
        loop {
            let done = match waiters.get(&request_id) {
                Some(slot) => slot.done,
                None => return Err(RemoteFallbackReason::IoDisconnected),
            };
            if done {
                let slot = match waiters.remove(&request_id) {
                    Some(slot) => slot,
                    None => return Err(RemoteFallbackReason::ProtocolError),
                };
                self.inflight.fetch_sub(1, Ordering::AcqRel);
                return match slot.outcome {
                    Some(outcome) => outcome,
                    None => Err(RemoteFallbackReason::ProtocolError),
                };
            }
            let now = Instant::now();
            if now >= deadline {
                waiters.remove(&request_id);
                self.inflight.fetch_sub(1, Ordering::AcqRel);
                return Err(RemoteFallbackReason::Timeout);
            }
            let (next, _) = self
                .waiters_cv
                .wait_timeout(waiters, deadline - now)
                .unwrap();
            waiters = next;
        }
    }

    fn submit(
        &self,
        frame: Frame,
        request_id: u64,
        timeout: Duration,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        if !self.reserve_waiter(request_id) {
            return Err(RemoteFallbackReason::ProtocolError);
        }
        if self
            .high_tx
            .try_send(Outgoing { frame, request_id })
            .is_err()
        {
            self.discard_waiter(request_id);
            return Err(RemoteFallbackReason::ProtocolError);
        }
        let result = self.wait_for(request_id, timeout);
        let link_alive = match &result {
            Ok(_) => true,
            // A healthy link that simply has no grounded evidence is not a circuit failure.
            Err(reason) => matches!(
                reason,
                RemoteFallbackReason::ZeroHits | RemoteFallbackReason::InsufficientEvidence
            ),
        };
        if link_alive {
            self.record_success();
        } else {
            self.record_failure();
        }
        result
    }

    fn mark_disconnected(&self) {
        self.online.store(false, Ordering::Release);
        {
            let mut conn = self.conn.lock().unwrap();
            if let Some(stream) = conn.take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        {
            let mut ctrl = self.ctrl.lock().unwrap();
            if let Some(stream) = ctrl.take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        self.conn_cv.notify_all();
    }
}

/// One live link: the socket, a reader clone, and a control clone.
struct Link {
    stream: TcpStream,
    reader: TcpStream,
    ctrl: TcpStream,
}

fn rng_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|delta| delta.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    nanos ^ 0x5DEE_CE66_D1CA_1AB3
}

fn jitter(rng: &mut XorShift64) -> u64 {
    rng.next_u64() % 41
}

fn backoff_millis(attempt: u32) -> u64 {
    let shift = attempt.min(7);
    (10u64 << shift).min(1000)
}

fn sleep_until_shutdown(shared: &Shared, total: Duration) {
    if total.as_nanos() == 0 {
        return;
    }
    let deadline = Instant::now() + total;
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let step = (deadline - now).min(Duration::from_millis(10));
        thread::sleep(step);
    }
}

fn map_proto_error(err: &ProtoError) -> RemoteFallbackReason {
    match err {
        ProtoError::HeaderChecksumMismatch | ProtoError::PayloadChecksumMismatch => {
            RemoteFallbackReason::ChecksumMismatch
        }
        ProtoError::Io(_) => RemoteFallbackReason::IoDisconnected,
        ProtoError::TruncatedFrame => RemoteFallbackReason::ProtocolError,
        _ => RemoteFallbackReason::ProtocolError,
    }
}

fn connect_link(shared: &Shared) -> Result<Link, ()> {
    let timeout = Duration::from_millis(shared.config.connect_timeout_ms.max(1));
    let mut addrs = shared.config.addr.to_socket_addrs().map_err(|_| ())?;
    let addr = addrs.next().ok_or(())?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(|_| ())?;
    stream.set_nodelay(true).map_err(|_| ())?;
    if let Some(token) = shared.config.auth_token.as_deref() {
        let request = AuthReq {
            proof: auth_proof_for_token(token),
        };
        let mut payload = Vec::with_capacity(32);
        request.encode(&mut payload).map_err(|_| ())?;
        let request_id = shared.next_request_id();
        let frame = Frame::new(
            Opcode::AuthReq,
            0,
            request_id,
            shared.epoch(),
            payload,
        )
        .map_err(|_| ())?;
        stream.set_read_timeout(Some(timeout)).map_err(|_| ())?;
        stream.set_write_timeout(Some(timeout)).map_err(|_| ())?;
        frame.write_to(&mut stream).map_err(|_| ())?;
        stream.flush().map_err(|_| ())?;
        let response = Frame::read_from(&mut stream).map_err(|_| ())?;
        match response.header.opcode {
            Opcode::AuthResp => {
                let auth_resp = AuthResp::decode(&response.payload).map_err(|_| ())?;
                if auth_resp.status != 0 {
                    return Err(());
                }
            }
            _ => return Err(()),
        }
        stream.set_read_timeout(None).map_err(|_| ())?;
        stream.set_write_timeout(None).map_err(|_| ())?;
    }
    let reader = stream.try_clone().map_err(|_| ())?;
    let ctrl = stream.try_clone().map_err(|_| ())?;
    Ok(Link {
        stream,
        reader,
        ctrl,
    })
}

/// Folds one decoded response frame into the cache and wakes its waiter.
fn handle_frame(shared: &Shared, frame: Frame) {
    let request_id = frame.header.request_id;
    let epoch = frame.header.shard_epoch;
    let flags = frame.header.flags;

    if epoch > 0 {
        let prev = shared.epoch();
        if (flags & FLAG_SHARD_EPOCH_CHANGED != 0) || (prev > 0 && epoch != prev) {
            shared.apply_epoch(epoch);
        } else if prev == 0 {
            shared.last_epoch.store(epoch, Ordering::Release);
        }
    }
    let compressed = flags & FLAG_COMPRESSED_RGB_LZSS != 0;
    let insufficient = flags & FLAG_INSUFFICIENT_U4 != 0;

    match frame.header.opcode {
        Opcode::PrefetchResp => {
            if insufficient {
                shared.complete(request_id, Err(RemoteFallbackReason::InsufficientEvidence));
                return;
            }
            match PrefetchResp::decode(&frame.payload, compressed) {
                Ok(resp) => {
                    if resp.status != 0 || resp.chunks.is_empty() {
                        shared.complete(request_id, Err(RemoteFallbackReason::ZeroHits));
                    } else {
                        let snapshot = shared
                            .commit(|hot| hot.insert_chunks(&resp.chunks, epoch, true));
                        shared.complete(request_id, Ok(snapshot));
                    }
                }
                Err(err) => shared.complete(request_id, Err(map_proto_error(&err))),
            }
        }
        Opcode::TriggerResp => {
            if insufficient {
                return;
            }
            if let Ok(resp) = TriggerResp::decode(&frame.payload, compressed) {
                if resp.status == 0 && !resp.chunks.is_empty() {
                    shared.commit(|hot| hot.insert_chunks(&resp.chunks, epoch, false));
                }
            }
        }
        Opcode::RepackResp => {
            if insufficient {
                shared.complete(request_id, Err(RemoteFallbackReason::InsufficientEvidence));
                return;
            }
            match RepackResp::decode(&frame.payload, compressed) {
                Ok(resp) => {
                    let flush_probationary = (resp.repack_flags & 1) != 0;
                    if resp.status != 0 || resp.chunks.is_empty() {
                        if flush_probationary {
                            shared.commit(|hot| hot.demote_probationary());
                        }
                        shared.complete(request_id, Err(RemoteFallbackReason::ZeroHits));
                    } else {
                        let snapshot = shared.commit(|hot| {
                            if flush_probationary {
                                hot.demote_probationary();
                            }
                            hot.insert_chunks(&resp.chunks, epoch, true);
                        });
                        shared.complete(request_id, Ok(snapshot));
                    }
                }
                Err(err) => shared.complete(request_id, Err(map_proto_error(&err))),
            }
        }
        Opcode::ErrorResp => {
            let _ = ErrorResp::decode(&frame.payload);
            shared.complete(request_id, Err(RemoteFallbackReason::ProtocolError));
            shared.complete_ingest(request_id, Err(RemoteFallbackReason::ProtocolError));
        }
        Opcode::IngestResp => match IngestResp::decode(&frame.payload) {
            Ok(resp) => {
                if resp.status != 0 {
                    shared.complete_ingest(request_id, Err(RemoteFallbackReason::ProtocolError));
                } else {
                    if resp.shard_epoch > 0 {
                        shared.apply_epoch(resp.shard_epoch);
                    }
                    shared.complete_ingest(request_id, Ok(resp));
                }
            }
            Err(err) => {
                shared.complete_ingest(request_id, Err(map_proto_error(&err)));
            }
        },
        Opcode::Pong => {
            let _ = PingPayload::decode(&frame.payload);
        }
        _ => {}
    }
}

fn reader_loop(shared: Arc<Shared>, mut stream: TcpStream) {
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        match Frame::read_from(&mut stream) {
            Ok(frame) => handle_frame(&shared, frame),
            Err(err) => {
                if map_proto_error(&err) == RemoteFallbackReason::ChecksumMismatch {
                    shared.record_failure();
                    shared.fail_all(RemoteFallbackReason::ChecksumMismatch);
                } else {
                    shared.fail_all(RemoteFallbackReason::IoDisconnected);
                }
                break;
            }
        }
    }
    shared.mark_disconnected();
}

fn write_outgoing(shared: &Shared, outgoing: Outgoing) {
    let request_id = outgoing.request_id;
    let outcome = {
        let mut conn = shared.conn.lock().unwrap();
        match conn.as_mut() {
            Some(stream) => match outgoing.frame.write_to(&mut *stream) {
                Ok(()) => stream.flush().map_err(|_| ()),
                Err(_) => Err(()),
            },
            None => Err(()),
        }
    };
    if outcome.is_err() {
        shared.complete(request_id, Err(RemoteFallbackReason::IoDisconnected));
        shared.complete_ingest(request_id, Err(RemoteFallbackReason::IoDisconnected));
        shared.mark_disconnected();
    }
}

fn writer_loop(shared: Arc<Shared>, rx: MpscReceiver<Outgoing>) {
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(outgoing) => {
                if shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                write_outgoing(&shared, outgoing);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn keepalive_loop(shared: Arc<Shared>) {
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        sleep_until_shutdown(
            &shared,
            Duration::from_millis(shared.config.keepalive_ms.max(1)),
        );
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        if !shared.is_online() {
            continue;
        }
        let timestamp_ns = shared.base.elapsed().as_nanos() as u64;
        let ping = PingPayload { timestamp_ns };
        let mut payload = Vec::with_capacity(8);
        if ping.encode(&mut payload).is_err() {
            continue;
        }
        let request_id = shared.next_request_id();
        let epoch = shared.epoch();
        if let Ok(frame) = Frame::new(Opcode::Ping, 0, request_id, epoch, payload) {
            let _ = shared.trigger_tx.try_send(Outgoing { frame, request_id });
        }
    }
}

fn manager_loop(shared: Arc<Shared>) {
    let mut rng = XorShift64::new(rng_seed());
    let mut attempt: u32 = 0;
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        let mut connected = false;
        {
            let conn = shared.conn.lock().unwrap();
            if conn.is_some() {
                connected = true;
                let _woke = shared
                    .conn_cv
                    .wait_timeout(conn, Duration::from_millis(200))
                    .unwrap();
            }
        }
        if connected {
            continue;
        }
        if !shared.allow_request() {
            let pause = shared.config.cb_half_open_ms.clamp(1, 50);
            sleep_until_shutdown(&shared, Duration::from_millis(pause));
            continue;
        }
        match connect_link(&shared) {
            Ok(link) => {
                let Link {
                    stream,
                    reader,
                    ctrl,
                } = link;
                *shared.ctrl.lock().unwrap() = Some(ctrl);
                *shared.conn.lock().unwrap() = Some(stream);
                shared.online.store(true, Ordering::Release);
                let reader_shared = Arc::clone(&shared);
                let handle = thread::spawn(move || reader_loop(reader_shared, reader));
                *shared.reader.lock().unwrap() = Some(handle);
                attempt = 0;
            }
            Err(()) => {
                attempt = attempt.saturating_add(1);
                shared.record_failure();
                let delay = backoff_millis(attempt) + jitter(&mut rng);
                sleep_until_shutdown(&shared, Duration::from_millis(delay));
            }
        }
    }
}

/// The L1 representative receiver hub.
pub struct RepresentativeReceiver {
    inner: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl RepresentativeReceiver {
    /// Starts the background connection manager, the two writer loops, and the
    /// keep-alive loop. Connection establishment happens off-thread.
    pub fn start(config: ReceiverConfig) -> Self {
        let high_cap = config.high_queue_cap.max(1);
        let trigger_cap = config.trigger_queue_cap.max(1);
        let (high_tx, high_rx) = mpsc::sync_channel::<Outgoing>(high_cap);
        let (trigger_tx, trigger_rx) = mpsc::sync_channel::<Outgoing>(trigger_cap);

        let mut hot = L1HotCache::new(config.max_cache_bytes, config.max_cache_chunks);
        let handle = L1SnapshotHandle::new_empty();
        handle.publish(hot.build_snapshot());

        let shared = Arc::new(Shared {
            config,
            base: Instant::now(),
            request_id: AtomicU64::new(1),
            circuit: AtomicU8::new(CircuitState::Closed as u8),
            opened_at_ms: AtomicU64::new(0),
            failures: AtomicU32::new(0),
            inflight: AtomicU32::new(0),
            last_epoch: AtomicU32::new(0),
            online: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            cache: Mutex::new(CacheCore { hot, handle }),
            waiters: Mutex::new(HashMap::new()),
            waiters_cv: Condvar::new(),
            ingest_waiters: Mutex::new(HashMap::new()),
            ingest_cv: Condvar::new(),
            conn: Mutex::new(None),
            conn_cv: Condvar::new(),
            ctrl: Mutex::new(None),
            reader: Mutex::new(None),
            high_tx,
            trigger_tx,
        });

        let mut threads = Vec::with_capacity(4);
        let high_shared = Arc::clone(&shared);
        threads.push(thread::spawn(move || writer_loop(high_shared, high_rx)));
        let trigger_shared = Arc::clone(&shared);
        threads.push(thread::spawn(move || {
            writer_loop(trigger_shared, trigger_rx)
        }));
        let keepalive_shared = Arc::clone(&shared);
        threads.push(thread::spawn(move || keepalive_loop(keepalive_shared)));
        let manager_shared = Arc::clone(&shared);
        threads.push(thread::spawn(move || manager_loop(manager_shared)));

        RepresentativeReceiver {
            inner: shared,
            threads: Mutex::new(threads),
        }
    }

    pub fn circuit_state(&self) -> CircuitState {
        self.inner.circuit_state()
    }

    pub fn last_shard_epoch(&self) -> u32 {
        self.inner.epoch()
    }

    /// Snapshot of epoch, L1 cache occupancy and link health.
    pub fn stats(&self) -> ReceiverStats {
        let shared = &self.inner;
        let snapshot = {
            let core = shared.cache.lock().unwrap();
            core.handle.current()
        };
        ReceiverStats {
            shard_epoch: shared.epoch(),
            l1_chunks: snapshot.chunks.len(),
            l1_arena_bytes: snapshot.rgb_arena.len().saturating_mul(3),
            connected: shared.is_online(),
        }
    }

    /// Pushes one live fact into the remote knowledge server.
    pub fn ingest_remote(
        &self,
        domain_id: u16,
        role: SlotRole,
        classification: u8,
        text: &str,
        keywords: &[String],
    ) -> Result<IngestResp, RemoteFallbackReason> {
        let shared = &self.inner;
        if !shared.ready() {
            return Err(RemoteFallbackReason::IoDisconnected);
        }
        if !shared.allow_request() {
            return Err(RemoteFallbackReason::CircuitOpen);
        }
        let request = IngestReq {
            domain_id,
            role,
            classification,
            text: text.to_owned(),
            keywords: keywords.to_vec(),
        };
        let mut payload = Vec::with_capacity(48 + text.len() + keywords.len() * 16);
        request
            .encode(&mut payload)
            .map_err(|_| RemoteFallbackReason::ProtocolError)?;
        let request_id = shared.next_request_id();
        let frame = Frame::new(
            Opcode::IngestReq,
            shared.request_flags(),
            request_id,
            shared.epoch(),
            payload,
        )
        .map_err(|_| RemoteFallbackReason::ProtocolError)?;
        let timeout = Duration::from_millis(shared.config.repack_timeout_ms.max(1));
        shared.submit_ingest(frame, request_id, timeout)
    }

    /// Stops every background thread and closes the connection.
    pub fn shutdown(&self) {
        let inner = &self.inner;
        inner.shutdown.store(true, Ordering::Release);
        {
            let mut conn = inner.conn.lock().unwrap();
            if let Some(stream) = conn.take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        {
            let mut ctrl = inner.ctrl.lock().unwrap();
            if let Some(stream) = ctrl.take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        inner.conn_cv.notify_all();
        inner.waiters_cv.notify_all();
        inner.fail_all(RemoteFallbackReason::IoDisconnected);

        let handles: Vec<JoinHandle<()>> = {
            let mut threads = self.threads.lock().unwrap();
            std::mem::take(&mut *threads)
        };
        for handle in handles {
            let _ = handle.join();
        }
        let reader = self.inner.reader.lock().unwrap().take();
        if let Some(handle) = reader {
            let _ = handle.join();
        }
    }

    fn request_snapshot(&self) -> Arc<L1CacheSnapshot> {
        let core = self.inner.cache.lock().unwrap();
        core.handle.current()
    }

    fn request_snapshot_wait_free(
        &self,
        local_cache: &mut Arc<L1CacheSnapshot>,
    ) -> Arc<L1CacheSnapshot> {
        let core = self.inner.cache.lock().unwrap();
        core.handle.read_wait_free(local_cache)
    }

    fn request_prefetch(
        &self,
        query: &str,
        domains: &[u16],
        budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        let shared = &self.inner;
        if !shared.ready() {
            return Err(RemoteFallbackReason::IoDisconnected);
        }
        if !shared.allow_request() {
            return Err(RemoteFallbackReason::CircuitOpen);
        }
        let request = PrefetchReq {
            budget_tokens: budget,
            max_chunks: shared.config.max_prefetch_chunks,
            max_classification: shared.config.max_classification,
            domains: domains.to_vec(),
            query: query.to_owned(),
        };
        let mut payload = Vec::with_capacity(32 + query.len());
        request
            .encode(&mut payload)
            .map_err(|_| RemoteFallbackReason::ProtocolError)?;
        let request_id = shared.next_request_id();
        let frame = Frame::new(
            Opcode::PrefetchReq,
            shared.request_flags(),
            request_id,
            shared.epoch(),
            payload,
        )
        .map_err(|_| RemoteFallbackReason::ProtocolError)?;
        let timeout = Duration::from_millis(shared.config.prefetch_timeout_ms.max(1));
        shared.submit(frame, request_id, timeout)
    }

    fn request_repack(
        &self,
        event: RepackEvent,
        domains: &[u16],
        ident_keys: &[String],
        spec_texts: &[String],
        budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        let shared = &self.inner;
        if !shared.ready() {
            return Err(RemoteFallbackReason::IoDisconnected);
        }
        if !shared.allow_request() {
            return Err(RemoteFallbackReason::CircuitOpen);
        }
        let request = RepackReq {
            event,
            max_classification: shared.config.max_classification,
            budget_tokens: budget,
            domains: domains.to_vec(),
            ident_keys: ident_keys.to_vec(),
            spec_texts: spec_texts.to_vec(),
        };
        let mut payload = Vec::with_capacity(32 + ident_keys.len() * 16 + spec_texts.len() * 32);
        request
            .encode(&mut payload)
            .map_err(|_| RemoteFallbackReason::ProtocolError)?;
        let request_id = shared.next_request_id();
        let frame = Frame::new(
            Opcode::RepackReq,
            shared.request_flags(),
            request_id,
            shared.epoch(),
            payload,
        )
        .map_err(|_| RemoteFallbackReason::ProtocolError)?;
        let timeout = Duration::from_millis(shared.config.repack_timeout_ms.max(1));
        shared.submit(frame, request_id, timeout)
    }

    fn enqueue_trigger(&self, vocab_ids: &[VocabTriggerId], active_domain: u16) {
        if vocab_ids.is_empty() {
            return;
        }
        let shared = &self.inner;
        if !shared.ready() {
            return;
        }
        if !shared.allow_request() {
            return;
        }
        let request = TriggerReq {
            active_domain,
            max_chunks: shared.config.max_trigger_chunks,
            max_classification: shared.config.max_classification,
            vocab_ids: vocab_ids.to_vec(),
            exclude_chunk_ids: Vec::new(),
        };
        let mut payload = Vec::with_capacity(16 + vocab_ids.len() * 4);
        if request.encode(&mut payload).is_err() {
            return;
        }
        let request_id = shared.next_request_id();
        let frame = match Frame::new(
            Opcode::TriggerReq,
            shared.trigger_flags(),
            request_id,
            shared.epoch(),
            payload,
        ) {
            Ok(frame) => frame,
            Err(_) => return,
        };
        let _ = shared.trigger_tx.try_send(Outgoing { frame, request_id });
    }
}

impl Drop for RepresentativeReceiver {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl KnowledgeSource for RepresentativeReceiver {
    fn current_snapshot(&self) -> Arc<L1CacheSnapshot> {
        self.request_snapshot()
    }

    fn read_snapshot_wait_free(
        &self,
        local_cache: &mut Arc<L1CacheSnapshot>,
    ) -> Arc<L1CacheSnapshot> {
        self.request_snapshot_wait_free(local_cache)
    }

    fn prefetch(
        &self,
        query: &str,
        domains: &[u16],
        budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        self.request_prefetch(query, domains, budget)
    }

    fn try_trigger_async(&self, vocab_ids: &[VocabTriggerId], active_domain: u16) {
        self.enqueue_trigger(vocab_ids, active_domain)
    }

    fn repack(
        &self,
        event: RepackEvent,
        domains: &[u16],
        ident_keys: &[String],
        spec_texts: &[String],
        budget: u16,
    ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
        self.request_repack(event, domains, ident_keys, spec_texts, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::thread;
    use std::time::{Duration, Instant};

    fn test_config(addr: String) -> ReceiverConfig {
        ReceiverConfig {
            addr,
            connect_timeout_ms: 100,
            prefetch_timeout_ms: 500,
            repack_timeout_ms: 500,
            max_inflight: 16,
            high_queue_cap: 8,
            trigger_queue_cap: 8,
            cb_failure_threshold: 3,
            cb_half_open_ms: 500,
            keepalive_ms: 2000,
            max_prefetch_chunks: 4,
            max_trigger_chunks: 2,
            compress: false,
            ..ReceiverConfig::default()
        }
    }

    fn wait_online(receiver: &RepresentativeReceiver, limit: Duration) -> bool {
        let start = Instant::now();
        while start.elapsed() < limit {
            if receiver.inner.is_online() {
                return true;
            }
            thread::sleep(Duration::from_millis(1));
        }
        false
    }

    fn spawn_server<F>(handler: F) -> (String, Arc<AtomicUsize>)
    where
        F: Fn(TcpStream, usize) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr").to_string();
        let accepts = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&accepts);
        let handler = Arc::new(handler);
        thread::spawn(move || {
            let mut index = 0usize;
            while let Ok((stream, _)) = listener.accept() {
                counter.fetch_add(1, AtomicOrdering::SeqCst);
                let handler = Arc::clone(&handler);
                let connection_index = index;
                index += 1;
                thread::spawn(move || {
                    let handler_ref: &F = &handler;
                    handler_ref(stream, connection_index);
                });
            }
        });
        (addr, accepts)
    }

    #[test]
    fn one_connection_serves_prefetch_trigger_repack_and_epoch_change() {
        let trigger_hits = Arc::new(AtomicUsize::new(0));
        let hits = Arc::clone(&trigger_hits);
        let (addr, accepts) = spawn_server(move |mut stream: TcpStream, _index: usize| {
            while let Ok(frame) = Frame::read_from(&mut stream) {
                let request_id = frame.header.request_id;
                let epoch = frame.header.shard_epoch;
                let response = match frame.header.opcode {
                    Opcode::PrefetchReq => Frame::new(
                        Opcode::PrefetchResp,
                        FLAG_INSUFFICIENT_U4 | FLAG_SHARD_EPOCH_CHANGED,
                        request_id,
                        7,
                        Vec::new(),
                    ),
                    Opcode::TriggerReq => {
                        hits.fetch_add(1, AtomicOrdering::SeqCst);
                        Frame::new(
                            Opcode::TriggerResp,
                            FLAG_INSUFFICIENT_U4,
                            request_id,
                            7,
                            Vec::new(),
                        )
                    }
                    Opcode::RepackReq => Frame::new(
                        Opcode::RepackResp,
                        FLAG_INSUFFICIENT_U4 | FLAG_SHARD_EPOCH_CHANGED,
                        request_id,
                        7,
                        Vec::new(),
                    ),
                    Opcode::Ping => Frame::new(Opcode::Pong, 0, request_id, epoch, Vec::new()),
                    _ => continue,
                };
                match response {
                    Ok(frame) => {
                        if frame.write_to(&mut stream).is_err() {
                            break;
                        }
                        let _ = stream.flush();
                    }
                    Err(_) => break,
                }
            }
        });

        let receiver = RepresentativeReceiver::start(test_config(addr));
        assert!(
            wait_online(&receiver, Duration::from_millis(1000)),
            "receiver never connected"
        );

        assert_eq!(
            receiver.prefetch("hello", &[1, 2], 32).err(),
            Some(RemoteFallbackReason::InsufficientEvidence)
        );

        receiver.try_trigger_async(&[VocabTriggerId(9)], 3);
        let start = Instant::now();
        while trigger_hits.load(AtomicOrdering::SeqCst) == 0 && start.elapsed() < Duration::from_millis(1000) {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(trigger_hits.load(AtomicOrdering::SeqCst), 1);

        assert_eq!(
            receiver
                .repack(RepackEvent::StageBoundary, &[1], &[], &[], 16)
                .err(),
            Some(RemoteFallbackReason::InsufficientEvidence)
        );
        assert_eq!(receiver.last_shard_epoch(), 7);
        assert_eq!(
            accepts.load(AtomicOrdering::SeqCst),
            1,
            "receiver must reuse one persistent connection"
        );
        receiver.shutdown();
    }

    #[test]
    fn three_timeouts_open_the_circuit_and_fourth_fails_fast() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr").to_string();
        thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                thread::sleep(Duration::from_millis(1500));
                drop(stream);
            }
        });

        let mut config = test_config(addr);
        config.prefetch_timeout_ms = 30;
        let receiver = RepresentativeReceiver::start(config);
        assert!(
            wait_online(&receiver, Duration::from_millis(1000)),
            "receiver never connected"
        );

        for attempt in 0..3 {
            assert_eq!(
                receiver.prefetch("q", &[], 8).err(),
                Some(RemoteFallbackReason::Timeout),
                "attempt {} should time out",
                attempt
            );
        }
        assert_eq!(receiver.circuit_state(), CircuitState::Open);

        let start = Instant::now();
        let fast = receiver.prefetch("q", &[], 8);
        let elapsed = start.elapsed();
        assert_eq!(fast.err(), Some(RemoteFallbackReason::CircuitOpen));
        assert!(
            elapsed < Duration::from_millis(2),
            "open circuit took {:?}",
            elapsed
        );
        receiver.shutdown();
    }

    #[test]
    fn corrupted_payload_reports_checksum_mismatch() {
        let (addr, _accepts) = spawn_server(|mut stream: TcpStream, _index: usize| {
            if let Ok(frame) = Frame::read_from(&mut stream) {
                if let Ok(response) = Frame::new(
                    Opcode::PrefetchResp,
                    0,
                    frame.header.request_id,
                    frame.header.shard_epoch,
                    vec![0x5Au8; 24],
                ) {
                    let mut bytes = Vec::new();
                    if response.write_to(&mut bytes).is_ok() && !bytes.is_empty() {
                        let last = bytes.len() - 1;
                        bytes[last] ^= 0b0000_0001;
                        if stream.write_all(&bytes).is_ok() {
                            let _ = stream.flush();
                        }
                    }
                }
            }
            thread::sleep(Duration::from_millis(100));
        });

        let receiver = RepresentativeReceiver::start(test_config(addr));
        assert!(
            wait_online(&receiver, Duration::from_millis(1000)),
            "receiver never connected"
        );
        assert_eq!(
            receiver.prefetch("q", &[1], 8).err(),
            Some(RemoteFallbackReason::ChecksumMismatch)
        );
        receiver.shutdown();
    }

    #[test]
    fn insufficient_u4_flag_reports_insufficient_evidence() {
        let (addr, _accepts) = spawn_server(|mut stream: TcpStream, _index: usize| {
            if let Ok(frame) = Frame::read_from(&mut stream) {
                if let Ok(response) = Frame::new(
                    Opcode::PrefetchResp,
                    FLAG_INSUFFICIENT_U4,
                    frame.header.request_id,
                    frame.header.shard_epoch,
                    Vec::new(),
                ) {
                    let _ = response.write_to(&mut stream);
                    let _ = stream.flush();
                }
            }
            thread::sleep(Duration::from_millis(100));
        });

        let receiver = RepresentativeReceiver::start(test_config(addr));
        assert!(
            wait_online(&receiver, Duration::from_millis(1000)),
            "receiver never connected"
        );
        assert_eq!(
            receiver.prefetch("q", &[], 8).err(),
            Some(RemoteFallbackReason::InsufficientEvidence)
        );
        receiver.shutdown();
    }

    #[test]
    fn trigger_is_non_blocking_while_offline() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr").to_string();
        drop(listener);

        let mut config = test_config(addr);
        config.connect_timeout_ms = 5;
        let receiver = RepresentativeReceiver::start(config);

        let start = Instant::now();
        for _ in 0..64 {
            receiver.try_trigger_async(&[VocabTriggerId(1), VocabTriggerId(2)], 1);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(1),
            "offline trigger took {:?}",
            elapsed
        );
        assert_eq!(
            receiver.prefetch("q", &[], 4).err(),
            Some(RemoteFallbackReason::IoDisconnected)
        );
        receiver.shutdown();
    }
}
