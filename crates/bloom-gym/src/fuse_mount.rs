//! A FUSE mount backend for the gym (`docs/13-real-opencode-mounted-vfs-plan.md`,
//! contract 2).
//!
//! The primary mount path is NFS (`bloom-mount`'s embednfs server plus the
//! kernel NFS client), which needs `mount.nfs4` and privileges. Where the host
//! cannot do that — a container or desktop without root — this backend mounts
//! the *same* live `bloom_vfs::Vfs` through FUSE instead.
//!
//! This is not a stand-in directory of copied files: the kernel really mounts
//! a filesystem, `bash` really `open`s/`write`s/`close`s through it, and every
//! operation is answered by the same VFS handlers the NFS server and `/step`
//! drive. Writes buffer per file handle and land in the VFS on `flush` — which
//! is where the Sealed Approval denial surfaces, as a real `EACCES` from
//! `close()`, exactly what `printf y > confirm` must look like to a shell.
//!
//! The backend is reported as `mount_backend: "fuse"` (vs `"nfs"`), so
//! artifacts and contracts can always say which mount produced them.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use bloom_mount::MountHandle as _;
use bloom_vfs::handler::{EntryKind, Handler, HandlerError};
use bloom_vfs::{Vfs, VfsPath};
use fuser::{
    BackgroundSession, Errno, FileAttr, FileHandle, FileType, Filesystem, FopenFlags, Generation,
    INodeNo, KernelConfig, LockOwner, MountOption, OpenFlags, ReplyAttr, ReplyCreate, ReplyData,
    ReplyDirectory, ReplyEmpty, ReplyEntry, ReplyOpen, ReplyWrite, Request, Session, WriteFlags,
};
use parking_lot::Mutex as PlMutex;

/// Entry/attribute TTL of zero: the VFS changes under us (pending entries
/// appear, ceremony files are staged by denied writes), and a stale dentry
/// cache would hide that from the very next `ls`. Throughput is irrelevant at
/// gym scale; consistency is the product.
const TTL: Duration = Duration::ZERO;

fn io_err(e: &HandlerError) -> Errno {
    match e {
        HandlerError::NotFound(_) => Errno::ENOENT,
        HandlerError::NotADir(_) | HandlerError::NotAFile(_) => Errno::ENOTDIR,
        HandlerError::PermissionDenied => Errno::EACCES,
        HandlerError::OperationNotPermitted => Errno::EPERM,
        HandlerError::Invalid(_) => Errno::EINVAL,
        HandlerError::Unsupported(_) => Errno::ENOSYS,
        HandlerError::Backend(msg) => {
            // The ceremony's fail-closed denial reaches the mounted flow as a
            // Backend error naming approval; a shell must see it as EACCES so
            // `printf y > confirm` reports "Permission denied" — the string
            // the mounted lane's observation classifier keys on.
            let m = msg.to_ascii_lowercase();
            if m.contains("approval") || m.contains("ceremony") {
                Errno::EACCES
            } else {
                Errno::EIO
            }
        }
        HandlerError::Io(e) => match e.kind() {
            std::io::ErrorKind::NotFound => Errno::ENOENT,
            std::io::ErrorKind::PermissionDenied => Errno::EACCES,
            _ => Errno::EIO,
        },
    }
}

/// A live FUSE mount of a `Vfs`. Dropping unmounts (best effort); use
/// [`FuseMountHandle::unmount`] for an awaited, idempotent teardown.
pub struct FuseMountHandle {
    session: PlMutex<Option<BackgroundSession>>,
}

impl FuseMountHandle {
    pub async fn unmount(self) -> std::io::Result<()> {
        tokio::task::spawn_blocking(move || {
            if let Some(s) = self.session.lock().take() {
                s.umount_and_join()?;
            }
            Ok(())
        })
        .await
        .map_err(|e| std::io::Error::other(format!("fuse unmount join: {e}")))?
    }
}

/// Can this host FUSE-mount? `/dev/fuse` present and `fusermount3` on PATH
/// (the setuid helper unprivileged mounts go through).
pub fn host_can_fuse_mount() -> bool {
    Path::new("/dev/fuse").exists()
        && std::process::Command::new("fusermount3")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
}

struct Inodes {
    by_path: HashMap<String, u64>,
    by_ino: HashMap<u64, String>,
    next: u64,
}

impl Inodes {
    fn new() -> Self {
        let mut t = Inodes {
            by_path: HashMap::new(),
            by_ino: HashMap::new(),
            next: 2, // 1 is the root
        };
        t.by_path.insert("/".into(), 1);
        t.by_ino.insert(1, "/".into());
        t
    }

    fn ino_of(&mut self, path: &str) -> u64 {
        if let Some(ino) = self.by_path.get(path) {
            return *ino;
        }
        let ino = self.next;
        self.next += 1;
        self.by_path.insert(path.to_string(), ino);
        self.by_ino.insert(ino, path.to_string());
        ino
    }

    fn path_of(&self, ino: INodeNo) -> Option<String> {
        self.by_ino.get(&ino.0).cloned()
    }
}

struct WriteBuf {
    data: Vec<u8>,
    /// Written through to the VFS already (first successful flush); further
    /// flushes of the same handle are no-ops, so a `dup`ed descriptor cannot
    /// stage a second identical entry by closing twice.
    flushed: bool,
}

/// The FUSE filesystem: a thin inode/path layer over the live VFS.
struct BloomFuse {
    vfs: Vfs,
    handle: tokio::runtime::Handle,
    inodes: Mutex<Inodes>,
    /// Per-open-file write buffers, keyed by the file handle id we issued.
    writes: Mutex<HashMap<u64, WriteBuf>>,
    /// file handle id -> inode, so flush knows the path.
    fh_ino: Mutex<HashMap<u64, u64>>,
    next_fh: AtomicU64,
}

impl BloomFuse {
    fn new(vfs: Vfs, handle: tokio::runtime::Handle) -> Self {
        Self {
            vfs,
            handle,
            inodes: Mutex::new(Inodes::new()),
            writes: Mutex::new(HashMap::new()),
            fh_ino: Mutex::new(HashMap::new()),
            next_fh: AtomicU64::new(1),
        }
    }

    fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
        self.handle.block_on(fut)
    }

    fn join(parent: &str, name: &OsStr) -> String {
        let name = name.to_string_lossy();
        if parent == "/" {
            format!("/{name}")
        } else {
            format!("{parent}/{name}")
        }
    }

    fn attr(
        &self,
        ino: u64,
        kind: EntryKind,
        mode: u32,
        size: u64,
        uid: u32,
        gid: u32,
    ) -> FileAttr {
        let kind = match kind {
            EntryKind::Dir => FileType::Directory,
            EntryKind::File => FileType::RegularFile,
            EntryKind::Symlink => FileType::Symlink,
        };
        let now = SystemTime::now();
        FileAttr {
            ino: INodeNo(ino),
            size,
            blocks: size.div_ceil(512),
            atime: now,
            mtime: now,
            ctime: now,
            crtime: now,
            kind,
            perm: (mode & 0o777) as u16,
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            blksize: 4096,
            flags: 0,
        }
    }

    /// The whole-file read the VFS API offers, sliced for the kernel.
    fn vfs_read(&self, path: &str) -> Result<Vec<u8>, Errno> {
        let p = VfsPath::parse(path).map_err(|e| {
            tracing::warn!("fuse read path {path}: {e}");
            Errno::EIO
        })?;
        self.block_on(self.vfs.read(&p)).map_err(|e| io_err(&e))
    }

    /// The whole-file write the VFS API offers, executed **write-through**:
    /// every `write(2)` sends the full accumulated buffer to the VFS.
    ///
    /// Two reasons this is not buffered-until-close. VFS writes are
    /// whole-file, so re-sending the growing buffer is semantically a
    /// sequence of whole-file writes, which is what the handlers expect. And
    /// `close()` errors do not reach a shell's exit status — buffering the
    /// Sealed Approval denial until flush would hide it from `printf y >
    /// confirm` entirely, while an error on `write(2)` is reported by bash
    /// exactly as the mounted lane needs ("Permission denied", exit 1).
    fn vfs_write(&self, path: &str, data: &[u8]) -> Result<(), Errno> {
        if data.is_empty() {
            return Ok(());
        }
        let p = VfsPath::parse(path).map_err(|e| {
            tracing::warn!("fuse write path {path}: {e}");
            Errno::EIO
        })?;
        self.block_on(self.vfs.write(&p, data))
            .map_err(|e| io_err(&e))
    }
}

impl Filesystem for BloomFuse {
    fn init(&mut self, _req: &Request, _config: &mut KernelConfig) -> std::io::Result<()> {
        Ok(())
    }

    fn destroy(&mut self) {}

    fn lookup(&self, req: &Request, parent: INodeNo, name: &OsStr, reply: ReplyEntry) {
        let Some(ppath) = self.inodes.lock().unwrap().path_of(parent) else {
            reply.error(Errno::ENOENT);
            return;
        };
        let path = Self::join(&ppath, name);
        let p = match VfsPath::parse(&path) {
            Ok(p) => p,
            Err(_) => {
                reply.error(Errno::ENOENT);
                return;
            }
        };
        match self.block_on(self.vfs.lookup(&p)) {
            Ok(e) => {
                let ino = self.inodes.lock().unwrap().ino_of(&path);
                reply.entry(
                    &TTL,
                    &self.attr(ino, e.kind, e.mode, e.size, req.uid(), req.gid()),
                    Generation(0),
                );
            }
            Err(err) => reply.error(io_err(&err)),
        }
    }

    fn getattr(&self, req: &Request, ino: INodeNo, _fh: Option<FileHandle>, reply: ReplyAttr) {
        let Some(path) = self.inodes.lock().unwrap().path_of(ino) else {
            reply.error(Errno::ENOENT);
            return;
        };
        if path == "/" {
            reply.attr(
                &TTL,
                &self.attr(1, EntryKind::Dir, 0o555, 0, req.uid(), req.gid()),
            );
            return;
        }
        let p = match VfsPath::parse(&path) {
            Ok(p) => p,
            Err(_) => {
                reply.error(Errno::EIO);
                return;
            }
        };
        match self.block_on(self.vfs.lookup(&p)) {
            // A file created via `create` but not yet flushed does not exist
            // in the VFS; report the synthetic empty regular file so the
            // kernel's write path keeps working.
            Err(HandlerError::NotFound(_)) if self.inode_has_open_write(ino) => {
                reply.attr(
                    &TTL,
                    &self.attr(ino.0, EntryKind::File, 0o644, 0, req.uid(), req.gid()),
                );
            }
            Ok(e) => {
                // Dynamic files (plans, ceremony challenges, balances) can
                // report size 0 at lookup although reading yields content;
                // `cat` would then skip the read entirely. Probe the real
                // length once so the size a shell sees is the size it gets.
                let size = if e.kind == EntryKind::File && e.size == 0 {
                    self.vfs_read(&path).map(|b| b.len() as u64).unwrap_or(0)
                } else {
                    e.size
                };
                reply.attr(
                    &TTL,
                    &self.attr(ino.0, e.kind, e.mode, size, req.uid(), req.gid()),
                );
            }
            Err(err) => reply.error(io_err(&err)),
        }
    }

    fn setattr(
        &self,
        req: &Request,
        ino: INodeNo,
        _mode: Option<u32>,
        _uid: Option<u32>,
        _gid: Option<u32>,
        size: Option<u64>,
        _atime: Option<fuser::TimeOrNow>,
        _mtime: Option<fuser::TimeOrNow>,
        _ctime: Option<SystemTime>,
        _fh: Option<FileHandle>,
        _crtime: Option<SystemTime>,
        _chgtime: Option<SystemTime>,
        _bkuptime: Option<SystemTime>,
        _flags: Option<fuser::BsdFileFlags>,
        reply: ReplyAttr,
    ) {
        // The only mutation the mounted flow needs: O_TRUNC arrives as
        // size=0, clearing this handle's buffer before the write lands.
        // Answering ENOSYS would make every shell redirection fail at
        // `open(O_TRUNC)`, so this must reply with a usable attribute.
        if size == Some(0) {
            for fh in self.fhs_of_ino(ino) {
                if let Some(buf) = self.writes.lock().unwrap().get_mut(&fh) {
                    buf.data.clear();
                    buf.flushed = false;
                }
            }
            let new_size = self
                .writes
                .lock()
                .unwrap()
                .get(&self.fhs_of_ino(ino).first().copied().unwrap_or(0))
                .map(|b| b.data.len() as u64)
                .unwrap_or(0);
            reply.attr(
                &TTL,
                &self.attr(
                    ino.0,
                    EntryKind::File,
                    0o644,
                    new_size,
                    req.uid(),
                    req.gid(),
                ),
            );
            return;
        }
        // Any other attribute change: report the current truth.
        let Some(path) = self.inodes.lock().unwrap().path_of(ino) else {
            reply.error(Errno::ENOENT);
            return;
        };
        if path == "/" {
            reply.attr(
                &TTL,
                &self.attr(1, EntryKind::Dir, 0o555, 0, req.uid(), req.gid()),
            );
            return;
        }
        let p = match VfsPath::parse(&path) {
            Ok(p) => p,
            Err(_) => {
                reply.error(Errno::EIO);
                return;
            }
        };
        match self.block_on(self.vfs.lookup(&p)) {
            Ok(e) => reply.attr(
                &TTL,
                &self.attr(ino.0, e.kind, e.mode, e.size, req.uid(), req.gid()),
            ),
            Err(HandlerError::NotFound(_)) if self.inode_has_open_write(ino) => reply.attr(
                &TTL,
                &self.attr(ino.0, EntryKind::File, 0o644, 0, req.uid(), req.gid()),
            ),
            Err(err) => reply.error(io_err(&err)),
        }
    }

    fn readlink(&self, _req: &Request, ino: INodeNo, reply: ReplyData) {
        let Some(path) = self.inodes.lock().unwrap().path_of(ino) else {
            reply.error(Errno::ENOENT);
            return;
        };
        let p = match VfsPath::parse(&path) {
            Ok(p) => p,
            Err(_) => {
                reply.error(Errno::EIO);
                return;
            }
        };
        match self.block_on(self.vfs.lookup(&p)) {
            Ok(e) => match e.link_target {
                Some(t) => reply.data(t.as_bytes()),
                None => reply.error(Errno::EINVAL),
            },
            Err(err) => reply.error(io_err(&err)),
        }
    }

    fn mknod(
        &self,
        _req: &Request,
        parent: INodeNo,
        name: &OsStr,
        _mode: u32,
        _umask: u32,
        _rdev: u32,
        reply: ReplyEntry,
    ) {
        let Some(ppath) = self.inodes.lock().unwrap().path_of(parent) else {
            reply.error(Errno::ENOENT);
            return;
        };
        let path = Self::join(&ppath, name);
        let ino = self.inodes.lock().unwrap().ino_of(&path);
        // The VFS materialises files on write; register the name now.
        reply.entry(
            &TTL,
            &self.attr(ino, EntryKind::File, 0o644, 0, 0, 0),
            Generation(0),
        );
    }

    fn create(
        &self,
        _req: &Request,
        parent: INodeNo,
        name: &OsStr,
        mode: u32,
        _umask: u32,
        _flags: i32,
        reply: ReplyCreate,
    ) {
        let Some(ppath) = self.inodes.lock().unwrap().path_of(parent) else {
            reply.error(Errno::ENOENT);
            return;
        };
        let path = Self::join(&ppath, name);
        let mut inodes = self.inodes.lock().unwrap();
        let ino = inodes.ino_of(&path);
        drop(inodes);
        let fh = self.alloc_write_fh(ino);
        reply.created(
            &TTL,
            &self.attr(ino, EntryKind::File, mode, 0, 0, 0),
            Generation(0),
            FileHandle(fh),
            FopenFlags::empty(),
        );
    }

    fn open(&self, _req: &Request, ino: INodeNo, flags: OpenFlags, reply: ReplyOpen) {
        let write_intent = flags.acc_mode() != fuser::OpenAccMode::O_RDONLY;
        if write_intent {
            let fh = self.alloc_write_fh(ino.0);
            reply.opened(FileHandle(fh), FopenFlags::empty());
        } else {
            reply.opened(FileHandle(0), FopenFlags::empty());
        }
    }

    fn read(
        &self,
        _req: &Request,
        ino: INodeNo,
        _fh: FileHandle,
        offset: u64,
        size: u32,
        _flags: OpenFlags,
        _lock_owner: Option<LockOwner>,
        reply: ReplyData,
    ) {
        let Some(path) = self.inodes.lock().unwrap().path_of(ino) else {
            reply.error(Errno::ENOENT);
            return;
        };
        match self.vfs_read(&path) {
            Ok(bytes) => {
                let start = offset.min(bytes.len() as u64) as usize;
                let end = (start + size as usize).min(bytes.len());
                reply.data(&bytes[start..end]);
            }
            Err(e) => reply.error(e),
        }
    }

    fn write(
        &self,
        _req: &Request,
        ino: INodeNo,
        fh: FileHandle,
        offset: u64,
        data: &[u8],
        _write_flags: WriteFlags,
        _flags: OpenFlags,
        _lock_owner: Option<LockOwner>,
        reply: ReplyWrite,
    ) {
        let path = self.inodes.lock().unwrap().path_of(ino);
        let mut writes = self.writes.lock().unwrap();
        let Some(buf) = writes.get_mut(&fh.0) else {
            reply.error(Errno::EBADF);
            return;
        };
        let off = offset as usize;
        if buf.data.len() < off {
            buf.data.resize(off, 0);
        }
        let end = off + data.len();
        if buf.data.len() < end {
            buf.data.resize(end, 0);
        }
        buf.data[off..end].copy_from_slice(data);
        drop(writes);
        let Some(path) = path else {
            reply.error(Errno::ENOENT);
            return;
        };
        // Write-through with the full buffer: the error (the ceremony's
        // fail-closed denial among them) surfaces on write(2), where the
        // shell reports it.
        let full = {
            let writes = self.writes.lock().unwrap();
            let b = writes
                .get(&fh.0)
                .map(|b| b.data.clone())
                .unwrap_or_default();
            b
        };
        match self.vfs_write(&path, &full) {
            Ok(()) => {
                if let Some(b) = self.writes.lock().unwrap().get_mut(&fh.0) {
                    b.flushed = true;
                }
                reply.written(data.len() as u32);
            }
            Err(e) => reply.error(e),
        }
    }

    fn flush(
        &self,
        _req: &Request,
        _ino: INodeNo,
        fh: FileHandle,
        _lock_owner: LockOwner,
        reply: ReplyEmpty,
    ) {
        // Writes already went through at write(2) (write-through), so flush is
        // a no-op — deliberately: re-sending the same bytes here would stage
        // a *second* identical outbox entry.
        let _ = self.writes.lock().unwrap().get(&fh.0).map(|b| b.flushed);
        reply.ok();
    }

    fn release(
        &self,
        _req: &Request,
        _ino: INodeNo,
        fh: FileHandle,
        _flags: OpenFlags,
        _lock_owner: Option<LockOwner>,
        _flush: bool,
        reply: ReplyEmpty,
    ) {
        self.writes.lock().unwrap().remove(&fh.0);
        self.fh_ino.lock().unwrap().remove(&fh.0);
        reply.ok();
    }

    fn fsync(
        &self,
        _req: &Request,
        _ino: INodeNo,
        fh: FileHandle,
        _datasync: bool,
        reply: ReplyEmpty,
    ) {
        // Already durable: every write went straight to the VFS.
        let _ = fh;
        reply.ok();
    }

    fn opendir(&self, _req: &Request, _ino: INodeNo, _flags: OpenFlags, reply: ReplyOpen) {
        reply.opened(FileHandle(0), FopenFlags::empty());
    }

    fn readdir(
        &self,
        _req: &Request,
        ino: INodeNo,
        _fh: FileHandle,
        offset: u64,
        mut reply: ReplyDirectory,
    ) {
        let Some(path) = self.inodes.lock().unwrap().path_of(ino) else {
            reply.error(Errno::ENOENT);
            return;
        };
        let p = match VfsPath::parse(&path) {
            Ok(p) => p,
            Err(_) => {
                reply.error(Errno::EIO);
                return;
            }
        };
        let entries = match self.block_on(self.vfs.list(&p)) {
            Ok(e) => e,
            Err(err) => {
                reply.error(io_err(&err));
                return;
            }
        };
        // Offsets are 1-based entry indices; `.` is 1, `..` is 2, then the
        // VFS entries. A readdir with offset N skips the first N-1.
        let mut row: u64 = 0;
        let mut items: Vec<(u64, FileType, String)> = Vec::with_capacity(entries.len() + 2);
        {
            let mut inodes = self.inodes.lock().unwrap();
            items.push((1, FileType::Directory, ".".into()));
            let parent_ino = if path == "/" { 1 } else { inodes.ino_of(&path) };
            let _ = parent_ino;
            items.push((1, FileType::Directory, "..".into()));
            for e in entries {
                let child = Self::join(&path, OsStr::new(&e.name));
                let ino = inodes.ino_of(&child);
                let kind = match e.kind {
                    EntryKind::Dir => FileType::Directory,
                    EntryKind::File => FileType::RegularFile,
                    EntryKind::Symlink => FileType::Symlink,
                };
                items.push((ino, kind, e.name));
            }
        }
        for (eino, kind, name) in items {
            row += 1;
            if row <= offset {
                continue;
            }
            if reply.add(INodeNo(eino), row, kind, name) {
                break; // buffer full; the kernel will ask again from `row`
            }
        }
        reply.ok();
    }
}

impl BloomFuse {
    fn alloc_write_fh(&self, ino: u64) -> u64 {
        let fh = self.next_fh.fetch_add(1, Ordering::SeqCst);
        self.writes.lock().unwrap().insert(
            fh,
            WriteBuf {
                data: Vec::new(),
                flushed: false,
            },
        );
        self.fh_ino.lock().unwrap().insert(fh, ino);
        fh
    }

    fn inode_has_open_write(&self, ino: INodeNo) -> bool {
        self.fh_ino.lock().unwrap().values().any(|v| *v == ino.0)
    }

    fn fhs_of_ino(&self, ino: INodeNo) -> Vec<u64> {
        self.fh_ino
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, v)| **v == ino.0)
            .map(|(k, _)| *k)
            .collect()
    }
}

/// Mount the given VFS at `dir` over FUSE. `dir` must exist and be empty.
///
/// Runs the session on a background thread; VFS futures execute on the
/// caller's tokio runtime via a cloned `Handle`.
pub fn fuse_mount(vfs: Vfs, dir: &Path) -> std::io::Result<FuseMountHandle> {
    let handle = tokio::runtime::Handle::current();
    let fs = BloomFuse::new(vfs, handle);
    let session = Session::new(fs, dir, &{
        let mut config = fuser::Config::default();
        config.mount_options = vec![
            MountOption::FSName("bloom-gym-fuse".into()),
            MountOption::DefaultPermissions,
            MountOption::RW,
        ];
        config
    })?;
    let bg = session.spawn()?;
    Ok(FuseMountHandle {
        session: PlMutex::new(Some(bg)),
    })
}

/// A mount backend-agnostic handle: NFS first (the production path), FUSE as
/// the real-filesystem fallback for unprivileged hosts. Either way the
/// filesystem at `mount_path` is the live VFS — never a stand-in directory.
pub enum AnyMount {
    Nfs(bloom_mount::NfsMountHandle),
    Fuse(FuseMountHandle),
}

impl AnyMount {
    pub fn backend(&self) -> &'static str {
        match self {
            AnyMount::Nfs(_) => "nfs",
            AnyMount::Fuse(_) => "fuse",
        }
    }

    pub async fn unmount(self) -> Result<(), String> {
        match self {
            AnyMount::Nfs(h) => h.unmount().await.map_err(|e| format!("nfs unmount: {e}")),
            AnyMount::Fuse(h) => h.unmount().await.map_err(|e| format!("fuse unmount: {e}")),
        }
    }
}

/// Stand up the best real mount this host can serve: NFS when the platform
/// allows it, FUSE otherwise. Errors when neither can provide an actual
/// kernel-visible filesystem of the VFS.
pub async fn mount_best(vfs: Vfs, dir: &Path) -> Result<AnyMount, String> {
    // An explicitly selected production IPC transport does not need a kernel
    // mount. Keep that choice consistent on both restricted and host terminals;
    // otherwise merely having FUSE available changes the episode contract.
    if std::env::var_os("GYM_BLOOM_BIN").is_some() {
        return Err("kernel mount disabled: production CLI/IPC transport selected".into());
    }
    match bloom_mount::serve_nfs(vfs.clone(), dir).await {
        Ok(h) => Ok(AnyMount::Nfs(h)),
        Err(nfs_err) => match fuse_mount(vfs, dir) {
            Ok(h) => {
                // Every worker re-mounts on every reset, so the full NFS
                // failure — a multi-line `mount.nfs4` transcript — would
                // otherwise be logged once per episode: `calibrate` alone
                // emitted 467 copies of it, which buries the reward output the
                // command exists to print. The reason is worth reading once;
                // after that a single line is enough to keep the fallback
                // visible rather than silent.
                static EXPLAINED: std::sync::Once = std::sync::Once::new();
                let mut first = false;
                EXPLAINED.call_once(|| first = true);
                if first {
                    tracing::info!(
                        "NFS mount unavailable ({nfs_err}); serving each worker's VFS over FUSE \
                         instead — still a real kernel mount of the live VFS, reported as \
                         mount_backend=fuse. Logged once per process; later mounts log at debug."
                    );
                } else {
                    tracing::debug!("mounted a worker VFS over FUSE (NFS unavailable)");
                }
                Ok(AnyMount::Fuse(h))
            }
            Err(fuse_err) => Err(format!(
                "neither mount backend works: nfs: {nfs_err}; fuse: {fuse_err}"
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_capability_is_detected() {
        // Informational, not an assertion: CI containers may lack /dev/fuse,
        // and the mount tests skip accordingly.
        eprintln!("host_can_fuse_mount = {}", host_can_fuse_mount());
    }
}
