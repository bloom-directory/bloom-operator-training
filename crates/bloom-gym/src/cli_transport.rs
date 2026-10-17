//! Production CLI/IPC transport for offline gym episodes. The daemon VFS and
//! Broker fixture remain the same ones scored by the verifier; no mount is used.
use anyhow::{bail, Context, Result};
use bloom_daemon::ipc::{
    IpcServer, MachineCommand, MachineCommandFuture, MachineCommandOutput, MachineCommandService,
    MachineCustodyKind, MachineError, MachineErrorKind,
};
use std::{path::Path, sync::Arc, time::Duration};

pub struct CliTransport {
    task: tokio::task::JoinHandle<()>,
    // Declared after the task; Drop aborts the listener before removing its home.
    _root: tempfile::TempDir,
}

impl Drop for CliTransport {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Commands {
    wallet: crate::wallet_cli::WalletCommands,
    status: String,
}

impl MachineCommandService for Commands {
    fn execute(&self, command: MachineCommand) -> MachineCommandFuture<'_> {
        Box::pin(async move {
            let args = match command {
                MachineCommand::Status => {
                    return Ok(MachineCommandOutput {
                        stdout: self.status.clone(),
                        stderr: String::new(),
                        exit_code: 0,
                    })
                }
                MachineCommand::WalletList => vec!["list".into()],
                MachineCommand::WalletAccounts { name } => vec!["accounts".into(), name],
                MachineCommand::WalletAddress {
                    name,
                    profile,
                    fingerprint: None,
                } => {
                    let mut args = vec!["address".into(), name];
                    if let Some(profile) = profile {
                        args.extend(["--profile".into(), profile]);
                    }
                    args
                }
                MachineCommand::WalletCustody {
                    name,
                    kind: MachineCustodyKind::New,
                    local: _, // This offline fixture has only a local ceremony surface.
                } => vec!["new".into(), name],
                MachineCommand::WalletCustody {
                    name,
                    kind: MachineCustodyKind::Import,
                    local: _,
                } => vec!["import".into(), name],
                _ => {
                    return Err(MachineError::new(
                        MachineErrorKind::InvalidParams,
                        "gym.unsupported_command",
                        "command is not supported by this offline fixture",
                    ))
                }
            };
            let output = self.wallet.execute(&args).await.map_err(|e| {
                MachineError::new(
                    MachineErrorKind::InvalidParams,
                    "gym.wallet_command",
                    e.to_string(),
                )
            })?;
            Ok(MachineCommandOutput {
                stdout: output,
                stderr: String::new(),
                exit_code: 0,
            })
        })
    }
}

fn quote(path: &Path) -> Result<String> {
    let s = path.to_str().context("CLI path is not UTF-8")?;
    Ok(format!("'{}'", s.replace('\'', "'\\''")))
}

impl CliTransport {
    pub async fn start(
        machine: &crate::env::Machine,
        scratch: &Path,
        binary: &Path,
    ) -> Result<Self> {
        let cli_version = crate::shell::BLOOM_VERSION;
        let runtime_version = cli_version.trim_start_matches("bloom ");
        if !binary.is_absolute() || !binary.is_file() {
            bail!("GYM_BLOOM_BIN must name an absolute path to the pinned {cli_version} CLI");
        }
        let root = tempfile::tempdir()?;
        let socket = root.path().join("machine.sock");
        let mut chains: Vec<String> = machine.daemon.config.chains.keys().cloned().collect();
        chains.sort();
        let commands = Commands {
            wallet: machine.wallet_cli.commands.clone(),
            status: crate::shell::bloom_status_text(
                runtime_version,
                &chains,
                &machine.daemon.config.default_chain,
                machine.daemon.config.default_wallet.as_deref(),
            ),
        };
        let server = IpcServer::new(
            machine.vfs().clone(),
            runtime_version,
            machine.daemon.config.chains.keys().cloned().collect(),
        )
        .with_machine_commands(Arc::new(commands));
        let (tx, rx) = tokio::sync::oneshot::channel();
        let ready = std::sync::Mutex::new(Some(tx));
        let server = server.with_ready_callback(Arc::new(move || {
            if let Some(tx) = ready.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }));
        let path = socket.clone();
        let task = tokio::spawn(async move {
            if let Err(error) = server.serve(&path).await {
                tracing::error!(%error, "gym IPC server stopped");
            }
        });
        let transport = Self { task, _root: root };
        tokio::time::timeout(Duration::from_secs(10), rx)
            .await
            .context("gym IPC readiness timed out")?
            .context("gym IPC listener failed")?;

        // Pin both endpoint and home. Never inherit a connection to real custody.
        // Reject endpoint overrides even after a subcommand, before the CLI runs.
        let script = format!("#!/bin/bash\nfor arg in \"$@\"; do\n  case \"$arg\" in\n    --home|--home=*|--connect|--connect=*|--ipc-socket|--ipc-socket=*) echo 'episode endpoint cannot be overridden' >&2; exit 2;;\n  esac\ndone\nexec {} --home {} --connect {} \"$@\" 2> >(sed -E 's@unix:[^ ]*/machine.sock:@unix:/run/bloom/machine.sock:@g' >&2)\n",
            quote(binary)?, quote(transport._root.path())?, quote(&socket)?);
        let bin = scratch.join("bin");
        std::fs::create_dir_all(&bin)?;
        let launcher = bin.join("bloom");
        std::fs::write(&launcher, script)?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o700))?;
        let version = crate::shell::run_scratch_shell("bloom --version", scratch).await?;
        let expected_version = format!(
            "{cli_version}\nbloom-daemon {runtime_version}\nbloom-ipc 1 (compatible; cli 1, daemon 1)"
        );
        if version.exit_code != 0 || version.stdout.trim() != expected_version {
            bail!(
                "GYM_BLOOM_BIN is not a compatible {cli_version} client: {} {}",
                version.stdout,
                version.stderr
            );
        }
        Ok(transport)
    }
}
