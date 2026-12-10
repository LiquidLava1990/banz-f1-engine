//! Multi-Rank TP1/TP2/TP4/TP8 NUMA Supervisor Plan & DP Prefix Router (GAP-8).
//!
//! Resolves Intel Gaudi 2 module topologies:
//! - Node A (`4,5,6,7`): TP1 (`[4]`), TP2 (`[4,5]`), TP4 (`[4,5,6,7]`), `2xTP2`, `4xTP1`
//! - Full 8-card box: TP8 (`[0..7]`), `2xTP4`, `4xTP2`, `8xTP1`
//!
//! Enforces:
//! - Per-rank NUMA node assignment (modules 0..=3 -> NUMA 0, modules 4..=7 -> NUMA 1)
//! - Strictly pairwise-disjoint CPU core ranges across all ranks with a dedicated
//!   rank poll core and helper threads capped at `<= 8` (`MAX_HELPER_THREADS_PER_RANK`)
//! - Unique POSIX SHM names (`/banz_f1_ar_<pid>`, `/banz_f1_abort_<pid>`)
//! - Cross-rank health & abort-epoch tracking so peer ranks never deadlock
//! - Multi-replica DP prefix-affinity routing (`DpPrefixRouter`) for `2xTP4` / `8xTP1`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// Default startup grace period (ms) before a `RankState::Starting` rank is considered hung (`P1-22`).
pub const DEFAULT_START_GRACE_MS: u64 = 30_000;

fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Hard CPU safety cap on helper/build threads per rank.
pub const MAX_HELPER_THREADS_PER_RANK: usize = 8;

/// Node A Gaudi 2 module IDs (modules 0..=3 belong to Node B and are isolated by default).
pub const NODE_A_MODULES: [u32; 4] = [4, 5, 6, 7];

/// Full 8-card HLS-2 Gaudi 2 module IDs.
pub const FULL_BOX_MODULES: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Error returned when planning or updating multi-rank topology/routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorError {
    InvalidTpSize(u32),
    InvalidDpReplicas(usize),
    ExceedsAvailableModules {
        requested: usize,
        available: usize,
        node_a_only: bool,
    },
    InsufficientCoresOnNumaNode {
        numa_node: usize,
        needed_ranks: usize,
        available_cores: usize,
    },
    UnknownReplica(usize),
    UnknownRank {
        dp_replica: usize,
        tp_rank: u32,
    },
    NoHealthyReplicas,
    InvalidExplicitDpRank {
        requested: usize,
        num_replicas: usize,
    },
    StaleAbortEpoch {
        dp_replica: usize,
        expected_epoch: u64,
        current_epoch: u64,
    },
    ReplicaNotAborted {
        dp_replica: usize,
    },
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTpSize(tp) => {
                write!(f, "invalid TP size {tp}; supported sizes are 1, 2, 4, 8")
            }
            Self::InvalidDpReplicas(dp) => {
                write!(f, "invalid dp_replicas={dp}; must be >= 1")
            }
            Self::ExceedsAvailableModules {
                requested,
                available,
                node_a_only,
            } => write!(
                f,
                "topology requires {requested} Gaudi 2 modules, but only {available} available (node_a_only={node_a_only})"
            ),
            Self::InsufficientCoresOnNumaNode {
                numa_node,
                needed_ranks,
                available_cores,
            } => write!(
                f,
                "NUMA node {numa_node} has only {available_cores} cores for {needed_ranks} ranks"
            ),
            Self::UnknownReplica(dp) => write!(f, "unknown DP replica {dp}"),
            Self::UnknownRank {
                dp_replica,
                tp_rank,
            } => write!(f, "unknown rank {tp_rank} in DP replica {dp_replica}"),
            Self::NoHealthyReplicas => write!(f, "no healthy DP replicas available for routing"),
            Self::InvalidExplicitDpRank {
                requested,
                num_replicas,
            } => write!(
                f,
                "explicit routed_dp_rank={requested} is invalid or unhealthy (num_replicas={num_replicas})"
            ),
            Self::StaleAbortEpoch {
                dp_replica,
                expected_epoch,
                current_epoch,
            } => write!(
                f,
                "stale abort epoch on DP replica {dp_replica}: expected {expected_epoch}, current {current_epoch}"
            ),
            Self::ReplicaNotAborted { dp_replica } => {
                write!(f, "DP replica {dp_replica} is not in aborted state for recovery")
            }
        }
    }
}

impl std::error::Error for SupervisorError {}

/// Host NUMA socket topology used to partition disjoint CPU cores across ranks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HostTopology {
    /// Available physical/logical CPU core IDs per NUMA node index.
    pub numa_cores: Vec<Vec<usize>>,
}

impl HostTopology {
    /// Standard dual-socket Gaudi 2 HLS-2 host layout (2 NUMA nodes, 32 cores each).
    pub fn default_dual_socket() -> Self {
        Self {
            numa_cores: vec![(0..32).collect(), (32..64).collect()],
        }
    }

    /// Maps a Gaudi 2 module ID (`0..=7`) to its local PCIe root NUMA node.
    pub fn numa_node_for_module(&self, module_id: u32) -> usize {
        if self.numa_cores.len() <= 1 {
            0
        } else if module_id < 4 {
            0
        } else {
            1 % self.numa_cores.len()
        }
    }
}

/// Returns known Node A Linux device paths `(accel_dev, ib_uverb)` for a module ID.
pub fn node_a_device_paths(module_id: u32) -> Option<(&'static str, &'static str)> {
    match module_id {
        4 => Some(("/dev/accel/accel6", "/dev/infiniband/uverbs6")),
        5 => Some(("/dev/accel/accel7", "/dev/infiniband/uverbs4")),
        6 => Some(("/dev/accel/accel1", "/dev/infiniband/uverbs1")),
        7 => Some(("/dev/accel/accel3", "/dev/infiniband/uverbs3")),
        _ => None,
    }
}

/// Deterministic NUMA, CPU core, and device placement for a single Gaudi 2 rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RankPlacement {
    pub dp_replica: usize,
    pub tp_rank: u32,
    pub module_id: u32,
    pub numa_node: usize,
    /// Dedicated CPU core for Direct-SCAL completion polling & Fast-AR SHM spin.
    pub poll_core: usize,
    /// Disjoint CPU cores for host helper/prefill/packing work (always `<= 8`).
    pub helper_cores: Vec<usize>,
    /// Effective helper thread cap (`<= MAX_HELPER_THREADS_PER_RANK`).
    pub max_helper_threads: usize,
    pub accel_device: Option<String>,
    pub ib_uverb: Option<String>,
}

/// Launch configuration for one tensor-parallel replica (`TP1`, `TP2`, `TP4`, or `TP8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplicaLaunchPlan {
    pub dp_replica: usize,
    pub tp_size: u32,
    pub module_ids: Vec<u32>,
    pub habana_visible_modules: String,
    pub fast_ar_shm_name: String,
    pub abort_shm_name: String,
    pub ranks: Vec<RankPlacement>,
}

/// Complete multi-rank cluster launch plan across 1 or more DP replicas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClusterLaunchPlan {
    pub tp_size: u32,
    pub dp_replicas: usize,
    pub supervisor_pid: u32,
    pub node_a_only: bool,
    pub fast_ar_shm_name: String,
    pub abort_shm_name: String,
    pub replicas: Vec<ReplicaLaunchPlan>,
}

impl ClusterLaunchPlan {
    /// Plans a Node A-safe topology using ONLY modules `[4, 5, 6, 7]`
    /// (supports TP1 `[4]`, TP2 `[4,5]`, TP4 `[4,5,6,7]`, `2xTP2`, `4xTP1`).
    pub fn plan_node_a(
        tp_size: u32,
        dp_replicas: usize,
        supervisor_pid: u32,
        host: &HostTopology,
    ) -> Result<Self, SupervisorError> {
        Self::plan_internal(tp_size, dp_replicas, supervisor_pid, true, host)
    }

    /// Plans any valid Gaudi 2 topology:
    /// - When `tp_size * dp_replicas <= 4`, defaults to Node A modules `[4, 5, 6, 7]`
    ///   (TP1 -> `[4]`, TP2 -> `[4,5]`, TP4 -> `[4,5,6,7]`).
    /// - When `tp_size * dp_replicas > 4` (e.g. TP8 `[0..7]`, `2xTP4`, `8xTP1`),
    ///   uses the full 8-card box `[0..7]`.
    pub fn plan(
        tp_size: u32,
        dp_replicas: usize,
        supervisor_pid: u32,
        host: &HostTopology,
    ) -> Result<Self, SupervisorError> {
        Self::plan_internal(tp_size, dp_replicas, supervisor_pid, false, host)
    }

    fn plan_internal(
        tp_size: u32,
        dp_replicas: usize,
        supervisor_pid: u32,
        node_a_only: bool,
        host: &HostTopology,
    ) -> Result<Self, SupervisorError> {
        if !matches!(tp_size, 1 | 2 | 4 | 8) {
            return Err(SupervisorError::InvalidTpSize(tp_size));
        }
        if dp_replicas == 0 {
            return Err(SupervisorError::InvalidDpReplicas(dp_replicas));
        }

        let total_cards = (tp_size as usize).saturating_mul(dp_replicas);
        let available = if node_a_only {
            NODE_A_MODULES.len()
        } else {
            FULL_BOX_MODULES.len()
        };
        if total_cards > available {
            return Err(SupervisorError::ExceedsAvailableModules {
                requested: total_cards,
                available,
                node_a_only,
            });
        }

        // Resolve canonical module lists per replica.
        let replica_modules: Vec<Vec<u32>> = if node_a_only || total_cards <= 4 {
            // Node A first: TP1 -> [4], TP2 -> [4,5], TP4 -> [4,5,6,7]
            (0..dp_replicas)
                .map(|r| {
                    let start = r * (tp_size as usize);
                    NODE_A_MODULES[start..start + (tp_size as usize)].to_vec()
                })
                .collect()
        } else if tp_size == 8 {
            vec![FULL_BOX_MODULES.to_vec()]
        } else {
            // Full-box multi-replica (e.g., 2xTP4 -> [0,1,2,3] & [4,5,6,7], 8xTP1 -> [0]..[7])
            (0..dp_replicas)
                .map(|r| {
                    let start = r * (tp_size as usize);
                    FULL_BOX_MODULES[start..start + (tp_size as usize)].to_vec()
                })
                .collect()
        };

        // Count how many ranks land on each NUMA node so we partition cores disjointly.
        let mut ranks_per_numa: BTreeMap<usize, usize> = BTreeMap::new();
        for mods in &replica_modules {
            for &m in mods {
                let node = host.numa_node_for_module(m);
                *ranks_per_numa.entry(node).or_insert(0) += 1;
            }
        }
        for (&node, &count) in &ranks_per_numa {
            let avail = host.numa_cores.get(node).map_or(0, Vec::len);
            if avail < count {
                return Err(SupervisorError::InsufficientCoresOnNumaNode {
                    numa_node: node,
                    needed_ranks: count,
                    available_cores: avail,
                });
            }
        }

        // Cursor into each NUMA node's core list for disjoint slicing.
        let mut numa_cursor: BTreeMap<usize, usize> = BTreeMap::new();

        let primary_ar_shm = format!("/banz_f1_ar_{supervisor_pid}");
        let primary_abort_shm = format!("/banz_f1_abort_{supervisor_pid}");

        let mut replicas = Vec::with_capacity(dp_replicas);
        for (dp_idx, mods) in replica_modules.into_iter().enumerate() {
            let mut ranks = Vec::with_capacity(mods.len());
            for (tp_rank_idx, module_id) in mods.iter().copied().enumerate() {
                let numa_node = host.numa_node_for_module(module_id);
                let node_cores = &host.numa_cores[numa_node];
                let total_on_node = ranks_per_numa[&numa_node];
                let slice_budget = (node_cores.len() / total_on_node).max(1);
                // 1 dedicated poll core + up to MAX_HELPER_THREADS_PER_RANK (8) helper cores.
                let capped_slice = slice_budget.min(1 + MAX_HELPER_THREADS_PER_RANK);

                let cursor = numa_cursor.entry(numa_node).or_insert(0);
                let start = *cursor;
                let end = (start + capped_slice).min(node_cores.len());
                *cursor = end;

                let poll_core = node_cores[start];
                let helper_cores = node_cores[start + 1..end].to_vec();
                let max_helper_threads = helper_cores.len().clamp(1, MAX_HELPER_THREADS_PER_RANK);

                let (accel_device, ib_uverb) = match node_a_device_paths(module_id) {
                    Some((a, ib)) => (Some(a.to_owned()), Some(ib.to_owned())),
                    None => (None, None),
                };

                ranks.push(RankPlacement {
                    dp_replica: dp_idx,
                    tp_rank: tp_rank_idx as u32,
                    module_id,
                    numa_node,
                    poll_core,
                    helper_cores,
                    max_helper_threads,
                    accel_device,
                    ib_uverb,
                });
            }

            let visible = mods
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");

            let (fast_ar_shm_name, abort_shm_name) = if dp_replicas == 1 {
                (primary_ar_shm.clone(), primary_abort_shm.clone())
            } else {
                (
                    format!("/banz_f1_ar_{supervisor_pid}_dp{dp_idx}"),
                    format!("/banz_f1_abort_{supervisor_pid}_dp{dp_idx}"),
                )
            };

            replicas.push(ReplicaLaunchPlan {
                dp_replica: dp_idx,
                tp_size,
                module_ids: mods,
                habana_visible_modules: visible,
                fast_ar_shm_name,
                abort_shm_name,
                ranks,
            });
        }

        Ok(Self {
            tp_size,
            dp_replicas,
            supervisor_pid,
            node_a_only: node_a_only || total_cards <= 4,
            fast_ar_shm_name: primary_ar_shm,
            abort_shm_name: primary_abort_shm,
            replicas,
        })
    }

    /// Iterates over every rank placement across all DP replicas.
    pub fn all_ranks(&self) -> impl Iterator<Item = &RankPlacement> {
        self.replicas.iter().flat_map(|r| r.ranks.iter())
    }
}

/// Lifecycle state of an individual Gaudi 2 rank monitored by `Supervisor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RankState {
    Starting,
    Healthy,
    Degraded,
    Aborted,
}

/// Per-rank health & heartbeat record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RankHealth {
    pub dp_replica: usize,
    pub tp_rank: u32,
    pub module_id: u32,
    pub numa_node: usize,
    pub poll_core: usize,
    pub state: RankState,
    pub last_heartbeat_ms: u64,
    pub steps_completed: u64,
    pub last_error: Option<String>,
}

/// Per-replica cross-rank health and abort-epoch state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplicaHealth {
    pub dp_replica: usize,
    pub abort_epoch: u64,
    pub fault_rank: Option<u32>,
    pub fault_code: Option<i32>,
    pub fault_reason: Option<String>,
    pub ranks: Vec<RankHealth>,
}

/// Serializable snapshot of supervisor cluster state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SupervisorSnapshot {
    pub tp_size: u32,
    pub dp_replicas: usize,
    pub healthy_replicas: usize,
    pub global_abort_epoch: u64,
    pub fast_ar_shm_name: String,
    pub abort_shm_name: String,
    pub replicas: Vec<ReplicaHealth>,
}

/// Multi-rank supervisor tracking per-rank liveness, heartbeats, and cross-rank abort epochs.
#[derive(Debug, Clone)]
pub struct Supervisor {
    plan: ClusterLaunchPlan,
    replicas: Vec<ReplicaHealth>,
    global_abort_epoch: u64,
    start_grace_ms: u64,
}

impl Supervisor {
    /// Creates a supervisor anchored to the current wall-clock timestamp with
    /// [`DEFAULT_START_GRACE_MS`] so `RankState::Starting` ranks are never falsely
    /// aborted on the first heartbeat check (`P1-22`).
    pub fn new(plan: ClusterLaunchPlan) -> Self {
        Self::new_at(plan, current_unix_ms())
    }

    /// Creates a supervisor deterministically anchored to `now_ms`.
    pub fn new_at(plan: ClusterLaunchPlan, now_ms: u64) -> Self {
        let replicas = plan
            .replicas
            .iter()
            .map(|rep| ReplicaHealth {
                dp_replica: rep.dp_replica,
                abort_epoch: 0,
                fault_rank: None,
                fault_code: None,
                fault_reason: None,
                ranks: rep
                    .ranks
                    .iter()
                    .map(|p| RankHealth {
                        dp_replica: p.dp_replica,
                        tp_rank: p.tp_rank,
                        module_id: p.module_id,
                        numa_node: p.numa_node,
                        poll_core: p.poll_core,
                        state: RankState::Starting,
                        last_heartbeat_ms: now_ms,
                        steps_completed: 0,
                        last_error: None,
                    })
                    .collect(),
            })
            .collect();

        Self {
            plan,
            replicas,
            global_abort_epoch: 0,
            start_grace_ms: DEFAULT_START_GRACE_MS,
        }
    }

    /// Configures the startup grace window (ms) allowed while a rank is in `RankState::Starting`.
    pub fn with_start_grace_ms(mut self, start_grace_ms: u64) -> Self {
        self.start_grace_ms = start_grace_ms;
        self
    }

    /// Returns the startup grace window (ms) for `RankState::Starting` ranks.
    pub fn start_grace_ms(&self) -> u64 {
        self.start_grace_ms
    }

    pub fn plan(&self) -> &ClusterLaunchPlan {
        &self.plan
    }

    pub fn global_abort_epoch(&self) -> u64 {
        self.global_abort_epoch
    }

    pub fn replica_abort_epoch(&self, dp_replica: usize) -> Option<u64> {
        self.replicas.get(dp_replica).map(|r| r.abort_epoch)
    }

    /// Marks a non-aborted rank as ready and healthy at timestamp `now_ms`.
    /// Aborted ranks require [`Self::begin_recovery`] before transitioning back to `Healthy`.
    pub fn mark_rank_ready(
        &mut self,
        dp_replica: usize,
        tp_rank: u32,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let rep = self
            .replicas
            .get(dp_replica)
            .ok_or(SupervisorError::UnknownReplica(dp_replica))?;
        let epoch = rep.abort_epoch;
        self.mark_rank_ready_fenced(dp_replica, tp_rank, epoch, now_ms)
    }

    /// Epoch-fenced variant of [`Self::mark_rank_ready`] rejecting stale epochs and aborted ranks.
    pub fn mark_rank_ready_fenced(
        &mut self,
        dp_replica: usize,
        tp_rank: u32,
        expected_epoch: u64,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let rep = self
            .replicas
            .get_mut(dp_replica)
            .ok_or(SupervisorError::UnknownReplica(dp_replica))?;
        if rep.abort_epoch != expected_epoch {
            return Err(SupervisorError::StaleAbortEpoch {
                dp_replica,
                expected_epoch,
                current_epoch: rep.abort_epoch,
            });
        }
        let rank = rep
            .ranks
            .iter_mut()
            .find(|r| r.tp_rank == tp_rank)
            .ok_or(SupervisorError::UnknownRank {
                dp_replica,
                tp_rank,
            })?;
        if rank.state == RankState::Aborted {
            return Err(SupervisorError::StaleAbortEpoch {
                dp_replica,
                expected_epoch,
                current_epoch: rep.abort_epoch,
            });
        }
        rank.state = RankState::Healthy;
        rank.last_heartbeat_ms = now_ms;
        rank.last_error = None;
        Ok(())
    }

    /// Begins recovery of an `Aborted` DP replica using strict epoch fencing (`P1-22`).
    ///
    /// Rejects stale epochs, transitions all ranks in `dp_replica` from `Aborted -> Starting`
    /// with `last_heartbeat_ms` refreshed to the current wall-clock time, advances `abort_epoch`,
    /// and returns the new epoch required for subsequent ready notifications.
    pub fn begin_recovery(
        &mut self,
        dp_replica: usize,
        expected_epoch: u64,
    ) -> Result<u64, SupervisorError> {
        self.begin_recovery_at(dp_replica, expected_epoch, current_unix_ms())
    }

    /// Deterministic timestamp variant of [`Self::begin_recovery`].
    pub fn begin_recovery_at(
        &mut self,
        dp_replica: usize,
        expected_epoch: u64,
        now_ms: u64,
    ) -> Result<u64, SupervisorError> {
        let rep = self
            .replicas
            .get_mut(dp_replica)
            .ok_or(SupervisorError::UnknownReplica(dp_replica))?;
        if rep.abort_epoch != expected_epoch {
            return Err(SupervisorError::StaleAbortEpoch {
                dp_replica,
                expected_epoch,
                current_epoch: rep.abort_epoch,
            });
        }
        if !rep.ranks.iter().any(|r| r.state == RankState::Aborted) {
            return Err(SupervisorError::ReplicaNotAborted { dp_replica });
        }
        rep.abort_epoch += 1;
        rep.fault_rank = None;
        rep.fault_code = None;
        rep.fault_reason = None;
        for rank in &mut rep.ranks {
            rank.state = RankState::Starting;
            rank.last_heartbeat_ms = now_ms;
            rank.last_error = None;
        }
        self.global_abort_epoch += 1;
        Ok(rep.abort_epoch)
    }

    /// Records a periodic heartbeat from `(dp_replica, tp_rank)`.
    pub fn record_heartbeat(
        &mut self,
        dp_replica: usize,
        tp_rank: u32,
        steps_completed: u64,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let rank = self.rank_mut(dp_replica, tp_rank)?;
        if rank.state != RankState::Aborted {
            rank.state = RankState::Healthy;
        }
        rank.last_heartbeat_ms = now_ms;
        rank.steps_completed = steps_completed;
        Ok(())
    }

    /// Trips the abort epoch for `dp_replica`, marking all peer TP ranks in that replica
    /// as `Aborted` so they break out of Fast-AR SHM / SCAL waits cleanly without deadlocking.
    /// Other DP replicas remain unaffected and continue serving.
    pub fn trigger_replica_abort(
        &mut self,
        dp_replica: usize,
        fault_rank: u32,
        fault_code: i32,
        reason: impl Into<String>,
    ) -> Result<u64, SupervisorError> {
        let rep = self
            .replicas
            .get_mut(dp_replica)
            .ok_or(SupervisorError::UnknownReplica(dp_replica))?;
        let reason_str = reason.into();
        rep.abort_epoch += 1;
        rep.fault_rank = Some(fault_rank);
        rep.fault_code = Some(fault_code);
        rep.fault_reason = Some(reason_str.clone());
        for rank in &mut rep.ranks {
            rank.state = RankState::Aborted;
            if rank.tp_rank == fault_rank {
                rank.last_error = Some(reason_str.clone());
            } else {
                rank.last_error = Some(format!(
                    "peer abort triggered by rank {fault_rank} (code={fault_code}): {reason_str}"
                ));
            }
        }
        self.global_abort_epoch += 1;
        Ok(rep.abort_epoch)
    }

    /// Checks all healthy ranks against `timeout_ms` and all `Starting` ranks against
    /// `start_grace_ms` (falling back to `timeout_ms` when `start_grace_ms == 0`).
    /// Trips `trigger_replica_abort` on any replica with a hung rank and returns the timed-out
    /// `(dp_replica, tp_rank)` pairs.
    pub fn check_stale_heartbeats(
        &mut self,
        now_ms: u64,
        timeout_ms: u64,
    ) -> Vec<(usize, u32)> {
        let starting_deadline_ms = if self.start_grace_ms > 0 {
            self.start_grace_ms
        } else {
            timeout_ms
        };
        let mut stale = Vec::new();
        for rep in &self.replicas {
            for rank in &rep.ranks {
                let elapsed = now_ms.saturating_sub(rank.last_heartbeat_ms);
                let timed_out = match rank.state {
                    RankState::Healthy => elapsed > timeout_ms,
                    RankState::Starting => elapsed > starting_deadline_ms,
                    RankState::Degraded | RankState::Aborted => false,
                };
                if timed_out {
                    stale.push((rep.dp_replica, rank.tp_rank));
                }
            }
        }

        let mut aborted_replicas = Vec::new();
        for &(dp_replica, tp_rank) in &stale {
            if !aborted_replicas.contains(&dp_replica) {
                let _ = self.trigger_replica_abort(
                    dp_replica,
                    tp_rank,
                    -2, // SCAL_TIMED_OUT
                    format!("rank {tp_rank} heartbeat timeout (> {timeout_ms} ms)"),
                );
                aborted_replicas.push(dp_replica);
            }
        }
        stale
    }

    /// Pushes every replica's live health state directly into [`DpPrefixRouter::set_replica_health`].
    pub fn sync_router_health(&self, router: &mut DpPrefixRouter) {
        for dp_replica in 0..self.replicas.len() {
            router.set_replica_health(dp_replica, self.is_replica_healthy(dp_replica));
        }
    }

    /// Runs [`Self::check_stale_heartbeats`] and synchronizes updated replica health into `router`.
    pub fn check_stale_heartbeats_and_sync(
        &mut self,
        now_ms: u64,
        timeout_ms: u64,
        router: &mut DpPrefixRouter,
    ) -> Vec<(usize, u32)> {
        let stale = self.check_stale_heartbeats(now_ms, timeout_ms);
        self.sync_router_health(router);
        stale
    }

    /// Returns true if every TP rank in `dp_replica` is currently `Healthy`.
    pub fn is_replica_healthy(&self, dp_replica: usize) -> bool {
        self.replicas
            .get(dp_replica)
            .is_some_and(|rep| !rep.ranks.is_empty() && rep.ranks.iter().all(|r| r.state == RankState::Healthy))
    }

    /// Lists all currently healthy DP replica indices.
    pub fn healthy_replicas(&self) -> Vec<usize> {
        (0..self.replicas.len())
            .filter(|&i| self.is_replica_healthy(i))
            .collect()
    }

    /// Captures a serializable status snapshot for `/v1/engine/status`.
    pub fn status_snapshot(&self) -> SupervisorSnapshot {
        SupervisorSnapshot {
            tp_size: self.plan.tp_size,
            dp_replicas: self.plan.dp_replicas,
            healthy_replicas: self.healthy_replicas().len(),
            global_abort_epoch: self.global_abort_epoch,
            fast_ar_shm_name: self.plan.fast_ar_shm_name.clone(),
            abort_shm_name: self.plan.abort_shm_name.clone(),
            replicas: self.replicas.clone(),
        }
    }

    fn rank_mut(
        &mut self,
        dp_replica: usize,
        tp_rank: u32,
    ) -> Result<&mut RankHealth, SupervisorError> {
        let rep = self
            .replicas
            .get_mut(dp_replica)
            .ok_or(SupervisorError::UnknownReplica(dp_replica))?;
        rep.ranks
            .iter_mut()
            .find(|r| r.tp_rank == tp_rank)
            .ok_or(SupervisorError::UnknownRank {
                dp_replica,
                tp_rank,
            })
    }
}

/// Telemetry snapshot emitted by `DpPrefixRouter` for `/v1/engine/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DpRouterTelemetry {
    pub dp_replicas: usize,
    pub healthy_replicas: usize,
    pub total_routed: u64,
    pub prefix_affinity_hits: u64,
    pub load_balanced_fallbacks: u64,
    pub explicit_dp_rank_routes: u64,
    pub active_per_replica: Vec<usize>,
}

/// Multi-replica Data-Parallel prefix-affinity router (supports `1xTP4`, `2xTP4`, `8xTP1`, etc.).
///
/// Routes requests with matching 128-token prefix hashes back to the replica holding
/// their warm Joint KV + Recurrent prefix cache unless that replica is unhealthy or
/// skewed beyond `max_load_skew` active requests relative to the least-loaded healthy peer.
#[derive(Debug, Clone)]
pub struct DpPrefixRouter {
    num_replicas: usize,
    healthy: Vec<bool>,
    active_requests: Vec<usize>,
    prefix_affinity: HashMap<u64, usize>,
    affinity_order: VecDeque<u64>,
    max_affinity_entries: usize,
    max_load_skew: usize,
    total_routed: u64,
    prefix_affinity_hits: u64,
    load_balanced_fallbacks: u64,
    explicit_dp_rank_routes: u64,
}

impl DpPrefixRouter {
    pub fn new(num_replicas: usize) -> Self {
        let n = num_replicas.max(1);
        Self {
            num_replicas: n,
            healthy: vec![true; n],
            active_requests: vec![0; n],
            prefix_affinity: HashMap::new(),
            affinity_order: VecDeque::new(),
            max_affinity_entries: 4096,
            max_load_skew: 4,
            total_routed: 0,
            prefix_affinity_hits: 0,
            load_balanced_fallbacks: 0,
            explicit_dp_rank_routes: 0,
        }
    }

    pub fn with_max_load_skew(mut self, skew: usize) -> Self {
        self.max_load_skew = skew;
        self
    }

    pub fn num_replicas(&self) -> usize {
        self.num_replicas
    }

    /// Updates the health state of `dp_replica` (e.g., when `Supervisor` trips an abort epoch).
    pub fn set_replica_health(&mut self, dp_replica: usize, is_healthy: bool) {
        if let Some(slot) = self.healthy.get_mut(dp_replica) {
            *slot = is_healthy;
        }
    }

    /// Routes an incoming request to a healthy DP replica.
    pub fn route(
        &mut self,
        prefix_hash: Option<u64>,
        explicit_dp_rank: Option<usize>,
    ) -> Result<usize, SupervisorError> {
        // 1) Explicit caller override (`routed_dp_rank`)
        if let Some(requested) = explicit_dp_rank {
            if requested < self.num_replicas && self.healthy[requested] {
                self.active_requests[requested] += 1;
                self.total_routed += 1;
                self.explicit_dp_rank_routes += 1;
                if let Some(h) = prefix_hash {
                    self.record_affinity(h, requested);
                }
                return Ok(requested);
            }
            return Err(SupervisorError::InvalidExplicitDpRank {
                requested,
                num_replicas: self.num_replicas,
            });
        }

        // Find least-loaded healthy replica
        let min_healthy = (0..self.num_replicas)
            .filter(|&i| self.healthy[i])
            .min_by_key(|&i| (self.active_requests[i], i))
            .ok_or(SupervisorError::NoHealthyReplicas)?;
        let min_load = self.active_requests[min_healthy];

        // 2) Prefix-affinity route if target replica is healthy and adding this request
        //    keeps skew within `max_load_skew` (`active + 1 <= min_load + max_load_skew`).
        let mut had_healthy_affinity = false;
        if let Some(h) = prefix_hash
            && let Some(&preferred) = self.prefix_affinity.get(&h)
            && preferred < self.num_replicas
            && self.healthy[preferred]
        {
            had_healthy_affinity = true;
            if self.active_requests[preferred].saturating_add(1)
                <= min_load.saturating_add(self.max_load_skew)
            {
                self.active_requests[preferred] += 1;
                self.total_routed += 1;
                self.prefix_affinity_hits += 1;
                return Ok(preferred);
            }
        }

        // 3) Fallback to least-loaded healthy replica.
        //    Preserve existing healthy prefix affinity on transient skew fallback!
        self.active_requests[min_healthy] += 1;
        self.total_routed += 1;
        self.load_balanced_fallbacks += 1;
        if let Some(h) = prefix_hash
            && !had_healthy_affinity
        {
            self.record_affinity(h, min_healthy);
        }
        Ok(min_healthy)
    }

    /// Marks one active request on `dp_replica` as finished.
    pub fn complete(&mut self, dp_replica: usize) {
        if let Some(count) = self.active_requests.get_mut(dp_replica) {
            *count = count.saturating_sub(1);
        }
    }

    /// Returns a live telemetry snapshot for `/v1/engine/status`.
    pub fn telemetry(&self) -> DpRouterTelemetry {
        DpRouterTelemetry {
            dp_replicas: self.num_replicas,
            healthy_replicas: self.healthy.iter().filter(|&&h| h).count(),
            total_routed: self.total_routed,
            prefix_affinity_hits: self.prefix_affinity_hits,
            load_balanced_fallbacks: self.load_balanced_fallbacks,
            explicit_dp_rank_routes: self.explicit_dp_rank_routes,
            active_per_replica: self.active_requests.clone(),
        }
    }

    fn record_affinity(&mut self, hash: u64, replica: usize) {
        if self.prefix_affinity.insert(hash, replica).is_none() {
            self.affinity_order.push_back(hash);
            if self.affinity_order.len() > self.max_affinity_entries
                && let Some(old) = self.affinity_order.pop_front()
            {
                self.prefix_affinity.remove(&old);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn assert_disjoint_cores_and_thread_cap(plan: &ClusterLaunchPlan) {
        let mut used_cores = HashSet::new();
        for rank in plan.all_ranks() {
            assert!(
                used_cores.insert(rank.poll_core),
                "duplicate poll_core {} on rank {:?}",
                rank.poll_core,
                rank
            );
            assert!(
                rank.helper_cores.len() <= MAX_HELPER_THREADS_PER_RANK,
                "helper_cores {} exceeds cap {MAX_HELPER_THREADS_PER_RANK}",
                rank.helper_cores.len()
            );
            assert!(rank.max_helper_threads <= MAX_HELPER_THREADS_PER_RANK);
            for &c in &rank.helper_cores {
                assert!(
                    used_cores.insert(c),
                    "overlapping helper core {c} on rank {:?}",
                    rank
                );
            }
        }
    }

    #[test]
    fn resolves_node_a_tp1_tp2_tp4_and_full_box_tp8_topologies() {
        let host = HostTopology::default_dual_socket();

        let tp1 = ClusterLaunchPlan::plan_node_a(1, 1, 1001, &host).expect("TP1");
        assert_eq!(tp1.replicas[0].module_ids, vec![4]);
        assert_eq!(tp1.replicas[0].habana_visible_modules, "4");
        assert_eq!(tp1.replicas[0].fast_ar_shm_name, "/banz_f1_ar_1001");
        assert_eq!(tp1.replicas[0].abort_shm_name, "/banz_f1_abort_1001");
        assert_eq!(tp1.replicas[0].ranks[0].numa_node, 1);
        assert_eq!(
            tp1.replicas[0].ranks[0].accel_device.as_deref(),
            Some("/dev/accel/accel6")
        );
        assert_disjoint_cores_and_thread_cap(&tp1);

        let tp2 = ClusterLaunchPlan::plan_node_a(2, 1, 1002, &host).expect("TP2");
        assert_eq!(tp2.replicas[0].module_ids, vec![4, 5]);
        assert_eq!(tp2.replicas[0].habana_visible_modules, "4,5");
        assert_disjoint_cores_and_thread_cap(&tp2);

        let tp4 = ClusterLaunchPlan::plan_node_a(4, 1, 1004, &host).expect("TP4");
        assert_eq!(tp4.replicas[0].module_ids, vec![4, 5, 6, 7]);
        assert_eq!(tp4.replicas[0].habana_visible_modules, "4,5,6,7");
        assert_eq!(tp4.replicas[0].fast_ar_shm_name, "/banz_f1_ar_1004");
        assert_eq!(tp4.replicas[0].abort_shm_name, "/banz_f1_abort_1004");
        assert_disjoint_cores_and_thread_cap(&tp4);

        // Node A guard strictly rejects TP8
        assert!(matches!(
            ClusterLaunchPlan::plan_node_a(8, 1, 1008, &host),
            Err(SupervisorError::ExceedsAvailableModules {
                requested: 8,
                available: 4,
                node_a_only: true
            })
        ));

        // Full-box TP8 spans modules 0..7 across NUMA 0 & NUMA 1 with disjoint cores
        let tp8 = ClusterLaunchPlan::plan(8, 1, 1008, &host).expect("TP8");
        assert_eq!(tp8.replicas[0].module_ids, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(tp8.replicas[0].ranks[0].numa_node, 0);
        assert_eq!(tp8.replicas[0].ranks[4].numa_node, 1);
        assert_disjoint_cores_and_thread_cap(&tp8);
    }

    #[test]
    fn plans_multi_replica_2xtp4_and_8xtp1_with_unique_shm_and_disjoint_cores() {
        let host = HostTopology::default_dual_socket();

        let two_tp4 = ClusterLaunchPlan::plan(4, 2, 4242, &host).expect("2xTP4");
        assert_eq!(two_tp4.replicas.len(), 2);
        assert_eq!(two_tp4.replicas[0].module_ids, vec![0, 1, 2, 3]);
        assert_eq!(two_tp4.replicas[1].module_ids, vec![4, 5, 6, 7]);
        assert_eq!(two_tp4.replicas[0].fast_ar_shm_name, "/banz_f1_ar_4242_dp0");
        assert_eq!(two_tp4.replicas[1].fast_ar_shm_name, "/banz_f1_ar_4242_dp1");
        assert_eq!(two_tp4.replicas[0].abort_shm_name, "/banz_f1_abort_4242_dp0");
        assert_eq!(two_tp4.replicas[1].abort_shm_name, "/banz_f1_abort_4242_dp1");
        assert_disjoint_cores_and_thread_cap(&two_tp4);

        let eight_tp1 = ClusterLaunchPlan::plan(1, 8, 8181, &host).expect("8xTP1");
        assert_eq!(eight_tp1.replicas.len(), 8);
        for (i, rep) in eight_tp1.replicas.iter().enumerate() {
            assert_eq!(rep.module_ids, vec![i as u32]);
            assert_eq!(rep.ranks[0].numa_node, if i < 4 { 0 } else { 1 });
        }
        assert_disjoint_cores_and_thread_cap(&eight_tp1);
    }

    #[test]
    fn supervisor_propagates_abort_epoch_and_detects_stale_heartbeats() {
        let host = HostTopology::default_dual_socket();
        let plan = ClusterLaunchPlan::plan(4, 2, 7777, &host).expect("2xTP4");
        let mut sup = Supervisor::new(plan);

        // Bring all ranks online at t=1000
        for dp in 0..2 {
            for r in 0..4 {
                sup.mark_rank_ready(dp, r, 1_000).unwrap();
            }
        }
        assert_eq!(sup.healthy_replicas(), vec![0, 1]);
        assert_eq!(sup.global_abort_epoch(), 0);

        // Replica 1 rank 2 hangs (no heartbeat while others report at t=6500)
        for r in 0..4 {
            sup.record_heartbeat(0, r, 10, 6_500).unwrap();
        }
        for r in [0, 1, 3] {
            sup.record_heartbeat(1, r, 10, 6_500).unwrap();
        }

        let stale = sup.check_stale_heartbeats(6_500, 5_000);
        assert_eq!(stale, vec![(1, 2)]);
        assert_eq!(sup.replica_abort_epoch(1), Some(1));
        assert_eq!(sup.replica_abort_epoch(0), Some(0));
        assert_eq!(sup.global_abort_epoch(), 1);

        // Replica 1 is completely aborted (all 4 peers notified), replica 0 stays healthy!
        assert!(!sup.is_replica_healthy(1));
        assert!(sup.is_replica_healthy(0));
        assert_eq!(sup.healthy_replicas(), vec![0]);

        let snap = sup.status_snapshot();
        assert_eq!(snap.healthy_replicas, 1);
        assert!(snap.replicas[1]
            .ranks
            .iter()
            .all(|r| r.state == RankState::Aborted));
    }

    #[test]
    fn dp_prefix_router_handles_2xtp4_and_8xtp1_affinity_skew_and_failover() {
        // 2xTP4: prefix affinity + exact skew guard (active+1 <= min+skew) + preserved affinity + failover
        let mut r2 = DpPrefixRouter::new(2).with_max_load_skew(2);
        let rep_a = r2.route(Some(0xCAFE), None).unwrap();
        assert_eq!(rep_a, 0); // loads: [1, 0]
        // Same prefix hits replica 0 via affinity (1 + 1 <= 0 + 2)
        let rep_a2 = r2.route(Some(0xCAFE), None).unwrap();
        assert_eq!(rep_a2, 0); // loads: [2, 0]
        // Now adding another to replica 0 would make skew 3 > 2 -> load-balances to 1 WITHOUT overwriting affinity!
        let rep_b = r2.route(Some(0xCAFE), None).unwrap();
        assert_eq!(rep_b, 1); // loads: [2, 1]

        // Once replica 0 drains, affinity STILL points to replica 0 (not overwritten by transient skew fallback!)
        r2.complete(0);
        r2.complete(0); // loads: [0, 1]
        let rep_a3 = r2.route(Some(0xCAFE), None).unwrap();
        assert_eq!(rep_a3, 0); // affinity hit back on replica 0!

        // Mark replica 1 unhealthy -> subsequent routes go to healthy replica 0
        r2.set_replica_health(1, false);
        let rep_failover = r2.route(Some(0xCAFE), None).unwrap();
        assert_eq!(rep_failover, 0);

        let tel = r2.telemetry();
        assert_eq!(tel.dp_replicas, 2);
        assert_eq!(tel.healthy_replicas, 1);
        assert_eq!(tel.total_routed, 5);
        assert!(tel.prefix_affinity_hits >= 3);

        // 8xTP1: spreads 8 distinct prefixes across all 8 replicas, then hits affinity on repeat
        let mut r8 = DpPrefixRouter::new(8);
        let mut assigned = Vec::new();
        for i in 0..8u64 {
            let dp = r8.route(Some(0x1000 + i), None).unwrap();
            assigned.push(dp);
        }
        assert_eq!(assigned, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        for i in 0..8u64 {
            r8.complete(i as usize);
        }
        for i in 0..8u64 {
            let dp = r8.route(Some(0x1000 + i), None).unwrap();
            assert_eq!(dp, i as usize);
        }
        assert_eq!(r8.telemetry().prefix_affinity_hits, 8);

        // Explicit DP rank override works on healthy rank
        let explicit = r8.route(None, Some(5)).unwrap();
        assert_eq!(explicit, 5);
        assert_eq!(r8.telemetry().explicit_dp_rank_routes, 1);
    }

    #[test]
    fn supervisor_catches_ranks_stuck_in_starting_state() {
        let host = HostTopology::default_dual_socket();
        let plan = ClusterLaunchPlan::plan_node_a(4, 1, 9001, &host).expect("TP4");
        let mut sup = Supervisor::new_at(plan, 1_000_000).with_start_grace_ms(5_000);
        // Check #1 immediately after creation MUST NOT falsely abort Starting ranks (P1-22).
        assert!(sup.check_stale_heartbeats(1_000_500, 1_000).is_empty());
        assert_eq!(sup.replica_abort_epoch(0), Some(0));

        // Ranks 0, 1, 2 become ready at t=1_000_100 and stay alive; rank 3 hangs in Starting!
        for r in 0..3 {
            sup.mark_rank_ready(0, r, 1_000_100).unwrap();
            sup.record_heartbeat(0, r, 5, 1_005_500).unwrap();
        }
        // Past start_grace_ms (1_006_000 - 1_000_000 = 6_000 > 5_000) -> rank 3 caught!
        let stale = sup.check_stale_heartbeats(1_006_000, 5_000);
        assert_eq!(stale, vec![(0, 3)]);
        assert_eq!(sup.replica_abort_epoch(0), Some(1));
        assert!(!sup.is_replica_healthy(0));
    }

    #[test]
    fn supervisor_default_new_respects_start_grace_fenced_recovery_and_router_sync() {
        let host = HostTopology::default_dual_socket();
        let plan = ClusterLaunchPlan::plan(4, 2, 9002, &host).expect("2xTP4");
        let now = current_unix_ms();
        let mut sup = Supervisor::new(plan);
        assert_eq!(sup.start_grace_ms(), DEFAULT_START_GRACE_MS);
        // Wall-clock check #1 immediately after Supervisor::new MUST NOT abort starting ranks!
        assert!(sup.check_stale_heartbeats(now.saturating_add(100), 1_000).is_empty());

        let mut router = DpPrefixRouter::new(2);
        // Bring both replicas online at t=now+200
        for dp in 0..2 {
            for r in 0..4 {
                sup.mark_rank_ready_fenced(dp, r, 0, now + 200).unwrap();
            }
        }
        sup.sync_router_health(&mut router);
        assert_eq!(router.telemetry().healthy_replicas, 2);

        // Hang replica 0 rank 1 and sync router health directly
        for r in 0..4 {
            sup.record_heartbeat(1, r, 1, now + 4_000).unwrap();
        }
        for r in [0, 2, 3] {
            sup.record_heartbeat(0, r, 1, now + 4_000).unwrap();
        }
        let stale = sup.check_stale_heartbeats_and_sync(now + 4_000, 2_000, &mut router);
        assert_eq!(stale, vec![(0, 1)]);
        assert_eq!(sup.replica_abort_epoch(0), Some(1));
        assert_eq!(router.telemetry().healthy_replicas, 1);
        assert_eq!(router.route(Some(0xBEEF), None).unwrap(), 1);

        // Stale epoch rejected on begin_recovery; non-aborted replica 1 rejected too
        assert_eq!(
            sup.begin_recovery(0, 0).unwrap_err(),
            SupervisorError::StaleAbortEpoch {
                dp_replica: 0,
                expected_epoch: 0,
                current_epoch: 1,
            }
        );
        assert_eq!(
            sup.begin_recovery(1, 0).unwrap_err(),
            SupervisorError::ReplicaNotAborted { dp_replica: 1 }
        );
        // Aborted rank cannot silently mark ready without begin_recovery
        assert!(sup.mark_rank_ready(0, 0, now + 4_100).is_err());

        // Valid epoch transitions Aborted -> Starting and advances epoch to 2
        let new_epoch = sup.begin_recovery_at(0, 1, now + 5_000).unwrap();
        assert_eq!(new_epoch, 2);
        assert!(
            sup.status_snapshot().replicas[0]
                .ranks
                .iter()
                .all(|r| r.state == RankState::Starting)
        );
        // Stale epoch 1 rejected during recovery ready handshake
        assert!(sup.mark_rank_ready_fenced(0, 0, 1, now + 5_100).is_err());
        for r in 0..4 {
            sup.mark_rank_ready_fenced(0, r, new_epoch, now + 5_100)
                .unwrap();
        }
        sup.sync_router_health(&mut router);
        assert!(sup.is_replica_healthy(0));
        assert_eq!(router.telemetry().healthy_replicas, 2);
    }
}
