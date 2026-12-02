"""ISA-twin probes: observables and exact ideal values for hardware twins (D1.3/D1.6).

:func:`qrace.run.isa_twin` turns a transpiled circuit into its Clifford twin (only ``rz``
angles snapped; Project Guide §4, steps 1–2). This module adds step 3: the observables
the twin is measured on and their exact ideal values.

* The **source observables** (Pauli labels on the circuit's virtual qubits) are kept and
  mapped through the layout, exactly as for the source circuit.
* **Signal observables** are recomputed for the twin itself: ``U Z_q U†`` for the active
  physical qubits giving the lowest weight, each with ideal value ±1. Snapping often drives
  the source observables to 0, which carries no information about error reduction.
* Ideal values come from a stabilizer simulation of the compacted twin (active qubits only),
  so they are exact at any width.

Signal observables live on *physical* qubits, so a probe stores every observable both as a
label on the compacted qubits (for simulation) and as a ``SparsePauliOp`` on the whole chip
(for hardware).
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.providers import BackendV2
from qiskit.quantum_info import SparsePauliOp

from qrace.bench.ideal import stabilizer_expectations
from qrace.bench.twins import signal_observables
from qrace.run import active_qubits, compact, isa_twin

__all__ = ["IsaTwinProbe", "make_isa_probe"]


@dataclass(frozen=True)
class IsaTwinProbe:
    """Everything needed to run an ISA twin and score it."""

    source_id: str
    twin: QuantumCircuit  # ISA twin on the full chip (same layout as the source)
    compact_twin: QuantumCircuit  # the same twin on its active qubits only (for simulation)
    physical_qubits: tuple[int, ...]  # compact index i <-> chip qubit physical_qubits[i]
    compact_labels: tuple[str, ...]  # every observable, as a label on the compact qubits
    kinds: tuple[str, ...]  # "source" or "signal" for each observable
    ideal: tuple[float, ...]  # exact ideal value of each observable

    def chip_observables(self, num_qubits: int) -> list[SparsePauliOp]:
        """Observables on the whole chip (``num_qubits`` = backend size), for hardware runs."""
        return [
            SparsePauliOp(label).apply_layout(list(self.physical_qubits), num_qubits=num_qubits)
            for label in self.compact_labels
        ]

    def compact_observables(self) -> list[SparsePauliOp]:
        """Observables on the compact twin, for simulation."""
        return [SparsePauliOp(label) for label in self.compact_labels]


def make_isa_probe(
    isa: QuantumCircuit, labels: list[str], backend: BackendV2, source_id: str = "", n_signal: int = 4
) -> IsaTwinProbe:
    """Build the ISA-twin probe of a transpiled circuit.

    Args:
        isa: the source circuit transpiled for ``backend`` (by :func:`qrace.run.transpile_for_arm`).
        labels: the source observables on the circuit's virtual qubits.
        backend: the backend ``isa`` was transpiled for.
        source_id: ``circuit_id`` of the source, stored for provenance.
        n_signal: number of signal observables to add (up to; duplicates are dropped).
    """
    twin = isa_twin(isa)
    small_twin, src_ops, sub = compact(twin, labels, backend)
    physical = tuple(active_qubits(twin))
    src_labels = [op.paulis[0].to_label() for op in src_ops]
    sig_labels = [lab for lab in signal_observables(small_twin, k=n_signal) if lab not in src_labels]
    all_labels = src_labels + sig_labels
    ideal = stabilizer_expectations(small_twin, all_labels)
    return IsaTwinProbe(
        source_id=source_id,
        twin=twin,
        compact_twin=small_twin,
        physical_qubits=physical,
        compact_labels=tuple(all_labels),
        kinds=tuple(["source"] * len(src_labels) + ["signal"] * len(sig_labels)),
        ideal=tuple(float(v) for v in ideal),
    )
