"""PDBInput: wraps a (possibly multi-model) Biopython Structure as the main
data structure carried through the DeepRank-GNN-esm prediction pipeline."""

import logging
import shutil
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBIO, Model, PDBParser, Structure
from Bio.PDB.Chain import Chain
from Bio.PDB.Polypeptide import is_aa

from deeprank_gnn.sequence import MultiFasta, Sequence

log = logging.getLogger(__name__)

# Modified amino acids converted to their parent residue, only those whose chemistry
# is conserved: {name: (parent, {atom: parent atom})}. Others (e.g. the phosphorylated
# SEP, TPO, PTR) are kept: they are "X" for ESM-2 and left out of the graph.
MODIFIED_TO_PARENT = {
    "MSE": ("MET", {"SE": "SD"}),
    "SEC": ("CYS", {"SE": "SG"}),
    **{name: ("HIS", {}) for name in ("HSD", "HSE", "HSP", "HID", "HIE", "HIP")},
    "CYX": ("CYS", {}),
    **{name: ("LYS", {}) for name in ("MLY", "M3L", "MLZ")},
    "HYP": ("PRO", {}),
}

# Heavy atoms of the parent residues; other heavy atoms of a converted residue
# (e.g. the methyl groups of MLY) are dropped
PARENT_HEAVY_ATOMS = {
    "MET": {"N", "CA", "C", "O", "OXT", "CB", "CG", "SD", "CE"},
    "CYS": {"N", "CA", "C", "O", "OXT", "CB", "SG"},
    "HIS": {"N", "CA", "C", "O", "OXT", "CB", "CG", "ND1", "CD2", "CE1", "NE2"},
    "LYS": {"N", "CA", "C", "O", "OXT", "CB", "CG", "CD", "CE", "NZ"},
    "PRO": {"N", "CA", "C", "O", "OXT", "CB", "CG", "CD"},
}


def to_parent_residue(residue) -> None:
    """Convert a residue of MODIFIED_TO_PARENT to its parent residue, in place."""
    parent, renamed = MODIFIED_TO_PARENT[residue.get_resname()]
    for atom in list(residue):
        name = renamed.get(atom.get_id(), atom.get_id())
        if atom.element != "H" and name not in PARENT_HEAVY_ATOMS[parent]:
            residue.detach_child(atom.get_id())
        elif name != atom.get_id():
            residue.detach_child(atom.get_id())
            atom.id = atom.name = name
            atom.fullname = f" {name:<3}"
            atom.element = name[0]
            residue.add(atom)
    residue.resname = parent


class PDBInput:
    """A possibly multi-model PDB structure carried through renumbering,
    FASTA/embedding generation, and per-model materialization for graph
    generation."""

    def __init__(
        self,
        structure: Structure.Structure,
        name: str,
        remark_names: dict[int, str] | None = None,
    ):
        self.structure = structure
        self.name = name
        # MODEL serial number -> name from its REMARK ... MODEL <n> FROM <name> line
        self.remark_names = remark_names or {}
        self._multi_fasta = MultiFasta()  # set by to_multi_fasta()

    @classmethod
    def from_file(cls, pdb_file_path: Path) -> "PDBInput":
        """Parse a PDB file into a PDBInput."""
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_file_path.stem, pdb_file_path)
        return cls(
            structure=structure,
            name=pdb_file_path.stem,
            remark_names=cls._read_remark_names(pdb_file_path),
        )

    @staticmethod
    def _read_remark_names(pdb_file_path: Path) -> dict[int, str]:
        """Model names of the REMARK lines of an ensemble, e.g. HADDOCK's
        "REMARK     MODEL 1 FROM cluster_1_model_1.pdb" or CAPRI's
        "REMARK  4      MODEL     9 FROM Target331/<name>.pdb"."""
        names = {}
        with open(pdb_file_path) as f:
            for line in f:
                if line.startswith("REMARK") and "MODEL" in line and "FROM" in line:
                    parts = line.split()
                    try:
                        serial = int(parts[parts.index("MODEL") + 1])
                    except (IndexError, ValueError):
                        continue
                    name = parts[-1].split("/")[-1].replace(".pdb", "")
                    if name:
                        names[serial] = name
        return names

    @property
    def models(self) -> list:
        return list(self.structure)

    @property
    def is_ensemble(self) -> bool:
        return len(self.models) > 1

    def model_name(self, model) -> str:
        """Root name used for a given model's FASTA/embedding/PDB entries: the
        name of its REMARK line if any, else <file>_model<i> for an ensemble."""
        if model.serial_num in self.remark_names:
            return self.remark_names[model.serial_num]
        return f"{self.name}_model{model.id}" if self.is_ensemble else self.name

    def renumber(self) -> "PDBInput":
        """Renumber residues in each chain of each model starting from 1
        with no gaps, mutating this instance's structure in place.

        Only amino acids are kept: waters, ions and ligands would otherwise
        end up as "X" in the chain sequence and change the ESM embeddings.
        A residue counts as an amino acid when its name is a known (modified)
        amino acid or it has the N, CA and C backbone atoms. Modified amino
        acids of MODIFIED_TO_PARENT become their parent residue; the others
        are kept as "X" and left out of the graph. Chains left without amino
        acids are dropped."""
        log.info(f"Renumbering structure {self.name}.")

        new_structure = Structure.Structure("renumbered_structure")
        removed_residues = 0
        removed_chains = set()
        converted = Counter()

        for model in self.structure:
            new_model = Model.Model(model.id, model.serial_num)

            for chain in model:
                new_chain = Chain(chain.id)

                residue_number = 1
                for res in chain:
                    if not self._is_amino_acid(res):
                        removed_residues += 1
                        continue
                    res = res.copy()
                    h, num, ins = res.id
                    name = res.get_resname()
                    if name in MODIFIED_TO_PARENT:
                        to_parent_residue(res)
                        converted[f"{name}->{res.get_resname()}"] += 1
                        h = " "
                    res.id = (h, residue_number, ins)
                    new_chain.add(res)
                    residue_number += 1

                if len(new_chain) == 0:
                    removed_chains.add(chain.id)
                    continue
                new_model.add(new_chain)

            new_structure.add(new_model)

        if removed_residues:
            log.warning(
                f"Removed {removed_residues} non-amino-acid residue(s) (waters, "
                f"ions, ligands) from structure {self.name}."
            )
        if converted:
            log.info(
                f"Converted modified amino acid(s) to their parent residue in "
                f"structure {self.name}: "
                + ", ".join(f"{name} ({n})" for name, n in sorted(converted.items()))
                + "."
            )
        if removed_chains:
            log.warning(
                f"Removed chain(s) {', '.join(sorted(removed_chains))} without "
                f"amino acids from structure {self.name}."
            )

        self.structure = new_structure
        return self

    @staticmethod
    def _is_amino_acid(residue) -> bool:
        """True for standard and modified amino acids, also those with a
        residue name Biopython does not know, recognised by their backbone."""
        return is_aa(residue, standard=False) or all(
            atom in residue for atom in ("N", "CA", "C")
        )

    @staticmethod
    def _chain_to_seq(chain: Chain) -> str:
        sequence = ""

        for residue in chain:
            resname = residue.get_resname()
            if resname in protein_letters_3to1:
                sequence += protein_letters_3to1[resname]
            else:
                sequence += "X"  # Unknown/modified residue

        return sequence

    def to_multi_fasta(self) -> MultiFasta:
        """Build one Sequence per model/chain of this structure and dedup
        them by content into self._multi_fasta.

        Identical sequences (e.g. repeated across ensemble models, or
        homodimer chains) are kept once. self._multi_fasta.label_map maps
        every "{root}.{chain_id}" label to the label actually embedded for
        its sequence.
        """
        log.info(f"Reading sequence of structure {self.name}")

        self._multi_fasta = MultiFasta()

        for model in self.models:
            root = self.model_name(model)

            for chain in model:
                label = f"{root}.{chain.id}"
                seq_obj = Sequence(label=label, sequence=self._chain_to_seq(chain))

                if seq_obj.modified_residue_count > 0:
                    log.warning(
                        f"Unrecognized residues found in chain {chain.id} "
                        f"of {root}. Use DeepRank-GNN-esm with caution: non-standard residues are not officially supported."
                    )

                self._multi_fasta.add(seq_obj)

        return self._multi_fasta

    def gen_embeddings(self) -> list[tuple[str, torch.Tensor]]:
        """Generate ESM embeddings for every unique sequence in this structure.

        Builds the deduplicated MultiFasta (via to_multi_fasta) and delegates
        the ESM run to it - one ESM call per unique sequence, not per
        chain/model.
        """
        self.to_multi_fasta()
        return self._multi_fasta.gen_embeddings()

    def write_embeddings(
        self, embeddings: list[tuple[str, torch.Tensor]], output_dir: Path
    ) -> list[Path]:
        """Persist gen_embeddings() output as one {root}.{chain_id}.pt file per
        model/chain label - including labels whose sequence was deduplicated
        away - matching the naming GraphGenMP._add_embedding expects on disk."""
        return self._multi_fasta.write_embeddings(embeddings, output_dir)

    def chain_pairs(self, model) -> list[tuple[str, str]]:
        """All unordered chain-id pairs for a given model. The GNN predicts
        fnat for a single two-chain interface, so a >2-chain model is scored
        one pair at a time."""
        chain_ids = sorted(chain.id for chain in model)
        return list(combinations(chain_ids, 2))

    def pair_name(self, model, chain_a: str, chain_b: str) -> str:
        """Root name used for a given model/chain-pair's PDB/embedding/graph
        entries."""
        return f"{self.model_name(model)}_{chain_a}-{chain_b}"

    def write_chain_pairs(
        self, pdb_dir: Path, embedding_dir: Path
    ) -> dict[str, tuple[str, str, str]]:
        """Write one 2-chain PDB file per chain pair of each model to pdb_dir,
        and copy that pair's per-chain embedding files (already written by
        write_embeddings to embedding_dir) under matching pair-root names.

        Needed because downstream graph generation (GraphHDF5/pdb2sql) scores
        one two-chain interface per PDB file on disk, and GraphGenMP looks up
        embeddings as "{pdb file stem}.{chain_id}.pt". Each written pair is
        also relabeled to chain ids A/B, since pdb2sql.interface's contact
        search defaults to (and only supports) chain1='A', chain2='B' -
        original chain ids are kept only in the returned mapping, for
        reporting.

        Returns {pair_root: (pdb_id, chain_a, chain_b)} (original chain ids)
        for every pair written.
        """
        pdb_dir.mkdir(parents=True, exist_ok=True)

        io = PDBIO()
        pair_info: dict[str, tuple[str, str, str]] = {}

        for model in self.models:
            model_root = self.model_name(model)

            for chain_a, chain_b in self.chain_pairs(model):
                root = self.pair_name(model, chain_a, chain_b)

                pair_structure = Structure.Structure(root)
                pair_model = Model.Model(model.id)
                for chain in model:
                    if chain.id == chain_a:
                        relabeled = chain.copy()
                        relabeled.id = "A"
                        pair_model.add(relabeled)
                    elif chain.id == chain_b:
                        relabeled = chain.copy()
                        relabeled.id = "B"
                        pair_model.add(relabeled)
                pair_structure.add(pair_model)

                io.set_structure(pair_structure)
                io.save(str(pdb_dir / f"{root}.pdb"))

                for chain_id, relabeled_id in ((chain_a, "A"), (chain_b, "B")):
                    shutil.copyfile(
                        embedding_dir / f"{model_root}.{chain_id}.pt",
                        embedding_dir / f"{root}.{relabeled_id}.pt",
                    )

                pair_info[root] = (model_root, chain_a, chain_b)

        log.info(
            f"Wrote {len(pair_info)} chain-pair PDB(s) of structure {self.name} to {pdb_dir}"
        )
        return pair_info
