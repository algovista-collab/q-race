"""Noise regimes A–E for the simulation dataset (deliverable D1.5; Project Guide §8).

Why regimes: a noise model built from a backend's calibration (depolarizing + thermal
relaxation + readout) contains no coherent errors and no crosstalk, which are exactly the
errors that dynamical decoupling (DD) and Pauli twirling target. With default noise alone,
the simulator would wrongly report that suppression is useless. So every simulated row is
produced under one of five deliberately different regimes, each built on the calibration
snapshot stored in a Heron fake backend:

======  =====================  ===========================================================  ==================
Regime  Name                   Construction                                                 Rewards
======  =====================  ===========================================================  ==================
A       calibration-faithful   gate depolarizing + thermal relaxation + readout errors     layout, TREX
B       coherent               A + systematic CZ over-rotation + static ZZ crosstalk       twirling, DD
C       readout-dominated      A with every readout error x 3 (capped at 0.5)               TREX
D       idle-dominated         A with T1, T2 x 0.5 + coherent idle Z drift                  DD
E       heterogeneous          A with log-normal per-qubit/per-coupler error "hot spots"    noise-aware layout
======  =====================  ===========================================================  ==================

Each regime has a *drift* variant (``drift=True``): every error rate and T1/T2 is
multiplied by an independent factor ~ U(0.8, 1.2), as a proxy for day-to-day calibration
change. Five regimes x {base, drift} = the 10 noise variants of the full dataset.

Design rules
------------
* **The calibration the transpiler sees is the regime's calibration.** Error-rate changes
  (regimes C, D, E and drift) are applied to the full backend's ``Target`` *before*
  transpilation, so the noise-aware layout (L-na) can react to hot spots, exactly as it
  would react to a real device's calibration. Coherent terms (regimes B, D) are *not*
  visible in the calibration, as on real hardware.
* **Idle noise is modelled identically for every arm.** The client-side Estimator only
  inserts explicit delays when DD is on, and Aer only applies idle (delay) noise to
  circuits that contain delays. Without care, DD arms would be charged for idling and
  non-DD arms would idle for free. :class:`RegimeSimulator` therefore schedules every
  circuit that has no delays (ALAP, the Estimator's DD default) and pads its idle windows
  with delays before simulation, so all 24 arms see the same idle noise.
* **Width limit.** Noisy simulation uses Aer's statevector method (quantum trajectories)
  and is limited to :data:`MAX_STATEVECTOR_QUBITS` *active* qubits after transpilation
  (circuit qubits plus routing ancillas). Wider circuits are hardware-only. Note: a
  stabilizer simulation of wide *Clifford* benchmarks is not possible after transpilation,
  because optimisation level 3 re-synthesises two-qubit blocks into ``cz`` plus
  non-Clifford single-qubit rotations (checked on FakeMarrakesh, 28 Nov 2026), so the
  transpiled circuit is no longer Clifford gate by gate. :func:`pauli_twirl` and the
  ``pauli=True`` option of :func:`build_noise_model` are kept for Clifford-only studies.

All randomness (hot spots, drift, idle-drift signs) is derived from a seed with
:func:`qrace.bench.derive_rng`, so a regime is reproducible from ``(regime, drift, seed)``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Delay
from qiskit.circuit.library import RZGate, RZZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.providers import BackendV2, QubitProperties
from qiskit.quantum_info import PTM, Pauli
from qiskit.transpiler import InstructionProperties, PassManager, Target
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, TimeUnitConversion
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    QuantumError,
    ReadoutError,
    coherent_unitary_error,
    pauli_error,
    thermal_relaxation_error,
)

from qrace.bench.core import derive_rng

__all__ = [
    "MAX_STATEVECTOR_QUBITS",
    "REGIMES",
    "REGIME_SPECS",
    "RegimeSimulator",
    "RegimeSpec",
    "SimulationTooLarge",
    "build_noise_model",
    "noise_variants",
    "pauli_twirl",
    "regime_backend",
    "regime_simulator",
    "variant_name",
]

#: Above this many active qubits, rows use the stabilizer method with Pauli-twirled noise.
MAX_STATEVECTOR_QUBITS = 16

REGIMES = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class RegimeSpec:
    """Parameters of one noise regime (all relative to the stored calibration)."""

    name: str
    title: str
    readout_scale: float = 1.0  # multiplies every readout error
    coherence_scale: float = 1.0  # multiplies T1 and T2
    cz_overrotation: float = 0.0  # systematic extra ZZ angle per CZ, in radians
    zz_crosstalk_hz: float = 0.0  # static ZZ coupling between coupled neighbours, in Hz
    idle_z_drift_hz: float = 0.0  # coherent Z detuning of idle qubits, in Hz (magnitude scale)
    hotspot_sigma: float = 0.0  # sigma of log-normal per-qubit / per-coupler error multipliers
    rewards: tuple[str, ...] = field(default_factory=tuple)


REGIME_SPECS: dict[str, RegimeSpec] = {
    "A": RegimeSpec("A", "calibration-faithful", rewards=("layout", "TREX")),
    "B": RegimeSpec(
        "B",
        "coherent",
        cz_overrotation=0.05,  # ~3 degrees of extra conditional phase per CZ
        zz_crosstalk_hz=20e3,  # 20 kHz static ZZ (2.5 % of a 2 pi rad turn per microsecond)
        rewards=("twirling", "DD"),
    ),
    "C": RegimeSpec("C", "readout-dominated", readout_scale=3.0, rewards=("TREX",)),
    "D": RegimeSpec("D", "idle-dominated", coherence_scale=0.5, idle_z_drift_hz=10e3, rewards=("DD",)),
    "E": RegimeSpec("E", "heterogeneous", hotspot_sigma=0.5, rewards=("noise-aware layout",)),
}

DRIFT_RANGE = (0.8, 1.2)
_MAX_ERROR = 0.5  # cap for scaled gate and readout errors (a probability of error > 0.5 is meaningless)
_ONE_QUBIT_GATES = ("sx", "x", "id")


def variant_name(regime: str, drift: bool) -> str:
    """Dataset name of a noise variant, e.g. ``"A"`` or ``"A-drift"``."""
    _check_regime(regime)
    return f"{regime}-drift" if drift else regime


def noise_variants() -> list[tuple[str, bool]]:
    """The 10 noise variants of the full dataset: (regime, drift) for A–E x {base, drift}."""
    return [(r, d) for r in REGIMES for d in (False, True)]


def _check_regime(regime: str) -> None:
    if regime not in REGIME_SPECS:
        raise ValueError(f"unknown regime {regime!r}; choose one of {REGIMES}")


# --------------------------------------------------------------------------- calibration changes


def _scale(error: float | None, factor: float) -> float | None:
    if error is None:
        return None
    return float(min(_MAX_ERROR, error * factor))


def regime_backend(base: BackendV2, regime: str, drift: bool = False, seed: int = 2026) -> BackendV2:
    """Copy of ``base`` whose calibration (``Target``) carries the regime's error changes.

    Use the returned backend both to transpile (so L-na sees the regime's calibration) and
    as the parent of :func:`qrace.run.compact`. Regimes A and B leave the calibration
    unchanged (B's coherent terms are added only in the simulator).
    """
    _check_regime(regime)
    spec = REGIME_SPECS[regime]
    if spec.readout_scale == 1 and spec.coherence_scale == 1 and spec.hotspot_sigma == 0 and not drift:
        return base

    backend = copy.deepcopy(base)
    target: Target = backend.target
    rng_hot = derive_rng(seed, "hotspots", regime)
    rng_drift = derive_rng(seed, "drift", regime)
    n = target.num_qubits

    def draw(rng: np.random.Generator, sigma: float, size: int) -> np.ndarray:
        return rng.lognormal(0.0, sigma, size) if sigma > 0 else np.ones(size)

    qubit_hot = draw(rng_hot, spec.hotspot_sigma, n)
    qubit_drift = rng_drift.uniform(*DRIFT_RANGE, size=n) if drift else np.ones(n)

    # Single-qubit gates and readout: per-qubit factors.
    for name in (*_ONE_QUBIT_GATES, "measure"):
        if name not in target.operation_names:
            continue
        for qargs, props in list(target[name].items()):
            if props is None or qargs is None:
                continue
            (q,) = qargs
            factor = qubit_hot[q] * qubit_drift[q] * (spec.readout_scale if name == "measure" else 1.0)
            target.update_instruction_properties(
                name, qargs, InstructionProperties(duration=props.duration, error=_scale(props.error, factor))
            )

    # Two-qubit gates: per-coupler factors (both directions share one factor).
    for name in target.operation_names:
        if target.operation_from_name(name).num_qubits != 2 or name not in ("cz", "ecr", "cx"):
            continue
        for qargs, props in sorted(target[name].items(), key=lambda kv: kv[0] or ()):
            if props is None or qargs is None:
                continue
            key = tuple(sorted(qargs))
            hot = draw(derive_rng(seed, "hot-coupler", regime, *key), spec.hotspot_sigma, 1)[0]
            drf = derive_rng(seed, "drift-coupler", regime, *key).uniform(*DRIFT_RANGE) if drift else 1.0
            target.update_instruction_properties(
                name, qargs, InstructionProperties(duration=props.duration, error=_scale(props.error, hot * drf))
            )

    # Coherence: T1 and T2 shrink where errors grow.
    new_props = []
    for q, qp in enumerate(target.qubit_properties or []):
        if qp is None:
            new_props.append(None)
            continue
        factor = spec.coherence_scale / (qubit_hot[q] * qubit_drift[q])
        t1 = None if qp.t1 is None else qp.t1 * factor
        t2 = None if qp.t2 is None else qp.t2 * factor
        if t1 is not None and t2 is not None:
            t2 = min(t2, 2 * t1)  # physical bound T2 <= 2 T1
        new_props.append(QubitProperties(t1=t1, t2=t2, frequency=qp.frequency))
    if new_props:
        target.qubit_properties = new_props
    return backend


# --------------------------------------------------------------------------- Pauli twirl


def pauli_twirl(error: QuantumError) -> QuantumError:
    """Exact Pauli twirl of a 1- or 2-qubit channel: the Pauli channel with the same
    Pauli-transfer-matrix diagonal (same process fidelity). Used for stabilizer simulation."""
    n = error.num_qubits
    labels = _ptm_order(n)
    ptm = PTM(error.to_quantumchannel())
    lam = np.real(np.diag(ptm.data))  # PTM diagonal in the I, X, Y, Z (little-endian) basis
    basis = [Pauli(lbl) for lbl in _ptm_order(n)]
    probs = []
    for lbl in labels:
        p = Pauli(lbl)
        sign = np.array([1.0 if p.commutes(q) else -1.0 for q in basis])
        probs.append(float(np.dot(sign, lam)) / 4**n)
    probs = np.clip(np.array(probs), 0.0, None)
    probs /= probs.sum()
    return pauli_error([(lbl, pr) for lbl, pr in zip(labels, probs, strict=True) if pr > 1e-15])


def _ptm_order(n: int) -> list[str]:
    """Pauli labels in the order qiskit's PTM uses (qubit 0 varies fastest)."""
    one = ["I", "X", "Y", "Z"]
    out = [""]
    for _ in range(n):
        out = [p + s for p in one for s in out]
    return out


# --------------------------------------------------------------------------- idle noise


@dataclass(frozen=True)
class _IdleParams:
    t1: tuple[float, ...]
    t2: tuple[float, ...]
    z_drift: tuple[float, ...]  # rad/s per qubit
    zz: float  # rad/s between coupled neighbours
    neighbours: tuple[tuple[int, ...], ...]
    pauli: bool  # True: insert Pauli-twirled channels (stabilizer method)


class IdleNoisePass(TransformationPass):
    """Insert idle noise after every ``delay``: thermal relaxation, coherent Z drift and
    static ZZ crosstalk with coupled neighbours (half strength per side, so a window in
    which both neighbours idle accumulates the full ZZ phase)."""

    def __init__(self, params: _IdleParams, dt: float | None):
        super().__init__()
        self.p = params
        self.dt = dt

    def _seconds(self, op: Delay) -> float:
        if op.unit == "dt":
            return float(op.duration) * (self.dt or 0.0)
        scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}[op.unit]
        return float(op.duration) * scale

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        if not dag.op_nodes(Delay):
            return dag
        circuit = dag_to_circuit(dag)
        out = circuit.copy_empty_like()
        for ins in circuit.data:
            out.append(ins)
            if not isinstance(ins.operation, Delay):
                continue
            t = self._seconds(ins.operation)
            if t <= 0:
                continue
            qubit = ins.qubits[0]
            q = circuit.find_bit(qubit).index
            relax = thermal_relaxation_error(self.p.t1[q], self.p.t2[q], t)
            out.append(pauli_twirl(relax) if self.p.pauli else relax, [qubit])
            phi = self.p.z_drift[q] * t
            if phi:
                out.append(_z_rotation(phi, self.p.pauli), [qubit])
            theta = 0.5 * self.p.zz * t
            if theta:
                for nb in self.p.neighbours[q]:
                    if nb < circuit.num_qubits:
                        out.append(_zz_rotation(theta, self.p.pauli), [qubit, circuit.qubits[nb]])
        return circuit_to_dag(out)


def _z_rotation(phi: float, pauli: bool):
    if not pauli:
        return coherent_unitary_error(RZGate(phi).to_matrix())
    p = math.sin(phi / 2) ** 2
    return pauli_error([("Z", p), ("I", 1 - p)])


def _zz_rotation(theta: float, pauli: bool):
    if not pauli:
        return coherent_unitary_error(RZZGate(theta).to_matrix())
    p = math.sin(theta / 2) ** 2
    return pauli_error([("ZZ", p), ("II", 1 - p)])


# --------------------------------------------------------------------------- noise model


def _qubit_rates(backend: BackendV2, qubit_seed: int, spec: RegimeSpec):
    target = backend.target
    n = target.num_qubits
    t1 = tuple(float(qp.t1) if qp is not None and qp.t1 else math.inf for qp in target.qubit_properties)
    t2 = tuple(
        float(min(qp.t2, 2 * qp.t1)) if qp is not None and qp.t2 and qp.t1 else math.inf
        for qp in target.qubit_properties
    )
    rng = derive_rng(qubit_seed, "idle-z-drift", spec.name)
    drift = tuple(
        float(2 * math.pi * spec.idle_z_drift_hz * rng.uniform(0.5, 1.5) * rng.choice([-1.0, 1.0])) for _ in range(n)
    )
    neighbours = [set() for _ in range(n)]
    if backend.coupling_map is not None:
        for a, b in backend.coupling_map.get_edges():
            neighbours[a].add(b)
            neighbours[b].add(a)
    return t1, t2, drift, tuple(tuple(sorted(s)) for s in neighbours)


def build_noise_model(backend: BackendV2, regime: str, *, pauli: bool = False, seed: int = 2026) -> NoiseModel:
    """Aer noise model for ``regime`` on ``backend`` (normally a compacted SubsetBackend whose
    calibration already carries the regime's error changes, see :func:`regime_backend`).

    Args:
        backend: backend whose ``Target`` gives errors, durations and T1/T2.
        regime: one of ``"A"``–``"E"``.
        pauli: replace every channel by its Pauli twirl (for the stabilizer method).
        seed: seed for the idle Z-drift signs (regime D).
    """
    _check_regime(regime)
    spec = REGIME_SPECS[regime]
    base = NoiseModel.from_backend(backend, thermal_relaxation=True)
    base._custom_noise_passes = []  # idle noise is added by IdleNoisePass instead (all arms alike)

    nm = NoiseModel(basis_gates=list(base.basis_gates))
    for name, by_qubits in base._local_quantum_errors.items():
        for qubits, error in by_qubits.items():
            nm.add_quantum_error(pauli_twirl(error) if pauli else error, name, qubits, warnings=False)
    for qubits, error in base._local_readout_errors.items():
        nm.add_readout_error(ReadoutError(error.probabilities), qubits, warnings=False)

    if spec.cz_overrotation and "cz" in backend.target.operation_names:
        extra = _coherent_zz_error(spec.cz_overrotation, pauli)
        for qargs in backend.target["cz"]:
            if qargs is not None:
                nm.add_quantum_error(extra, "cz", qargs, warnings=False)

    t1, t2, drift, neighbours = _qubit_rates(backend, seed, spec)
    params = _IdleParams(
        t1=t1,
        t2=t2,
        z_drift=drift if spec.idle_z_drift_hz else tuple(0.0 for _ in t1),
        zz=2 * math.pi * spec.zz_crosstalk_hz,
        neighbours=neighbours,
        pauli=pauli,
    )
    nm._custom_noise_passes = [IdleNoisePass(params, backend.target.dt)]
    return nm


def _coherent_zz_error(epsilon: float, pauli: bool) -> QuantumError:
    if pauli:
        p = math.sin(epsilon / 2) ** 2
        return pauli_error([("ZZ", p), ("II", 1 - p)])
    return coherent_unitary_error(RZZGate(epsilon).to_matrix())


# --------------------------------------------------------------------------- simulator


class RegimeSimulator(AerSimulator):
    """AerSimulator that pads idle windows with delays before every run (see module docstring).

    Circuits that already contain delays (the Estimator's DD arms) are left as they are;
    all others are scheduled ALAP and padded, so every arm sees the same idle noise.
    """

    def run(self, circuits, parameter_binds=None, **run_options):  # noqa: D102
        single = isinstance(circuits, QuantumCircuit)
        batch = [circuits] if single else list(circuits)
        padded = [_pad_idle(c, self.target) for c in batch]
        return super().run(padded[0] if single else padded, parameter_binds=parameter_binds, **run_options)


def _pad_idle(circuit: QuantumCircuit, target: Target) -> QuantumCircuit:
    if any(isinstance(ins.operation, Delay) for ins in circuit.data):
        return circuit
    passes = [ALAPScheduleAnalysis(target=target), PadDelay(target=target)]
    if target.dt is not None:
        passes.insert(0, TimeUnitConversion(target=target))
    return PassManager(passes).run(circuit)


class SimulationTooLarge(ValueError):
    """Raised when a transpiled circuit uses more active qubits than can be simulated."""


def regime_simulator(
    backend: BackendV2, regime: str, *, method: str = "statevector", seed: int = 2026, threads: int = 0
) -> RegimeSimulator:
    """Simulator for one regime, to be passed as ``Estimator(mode=...)``.

    Args:
        backend: compacted backend (SubsetBackend) built from :func:`regime_backend`.
        regime: ``"A"``–``"E"``.
        method: ``"statevector"`` (default; fastest in our timings), ``"density_matrix"``
            or ``"stabilizer"`` (Clifford circuits only; uses Pauli-twirled noise).
        seed: seed for the idle-drift signs.
        threads: Aer threads (0 = all cores). Use 1 for HPC job arrays (one core per task).

    Raises:
        SimulationTooLarge: for statevector or density-matrix simulation above
            :data:`MAX_STATEVECTOR_QUBITS` qubits.
    """
    if method not in ("statevector", "stabilizer", "density_matrix"):
        raise ValueError(f"unsupported method {method!r}")
    if method != "stabilizer" and backend.num_qubits > MAX_STATEVECTOR_QUBITS:
        raise SimulationTooLarge(
            f"{backend.num_qubits} active qubits > {MAX_STATEVECTOR_QUBITS}: hardware-only circuit"
        )
    nm = build_noise_model(backend, regime, pauli=(method == "stabilizer"), seed=seed)
    sim = RegimeSimulator.from_backend(backend, noise_model=nm, method=method, max_parallel_threads=threads)
    # Do NOT enable Aer's shot branching: with this noise model it returned biased and
    # occasionally wrong expectation values in our checks against the exact density-matrix
    # method (qiskit-aer 0.18.4, 28 Nov 2026; see tests/test_noise.py).
    sim.set_options(shot_branching_enable=False, shot_branching_sampling_enable=False)
    return sim
