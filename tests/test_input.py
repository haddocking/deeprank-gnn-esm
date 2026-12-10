import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from Bio.Data.PDBData import protein_letters_1to3
from Bio.PDB import PDBIO, Atom, Chain, Model, Residue, Structure

from deeprank_gnn.input import PDBInput


def _make_chain(chain_id: str, seq: str) -> Chain.Chain:
    chain = Chain.Chain(chain_id)
    for i, aa in enumerate(seq, start=1):
        resname = protein_letters_1to3[aa].upper()
        residue = Residue.Residue((" ", i, " "), resname, "")
        atom = Atom.Atom(
            "CA", np.array([float(i), 0.0, 0.0]), 20.0, 1.0, " ", "CA", i, "C"
        )
        residue.add(atom)
        chain.add(residue)
    return chain


def _make_structure(models: list) -> Structure.Structure:
    """models: list of {chain_id: sequence} dicts, one per model."""
    structure = Structure.Structure("synthetic")
    for model_id, chains in enumerate(models):
        model = Model.Model(model_id)
        for chain_id, seq in chains.items():
            model.add(_make_chain(chain_id, seq))
        structure.add(model)
    return structure


class TestPDBInputSingleModel(unittest.TestCase):
    def setUp(self):
        self.structure = _make_structure([{"A": "MKTAYI", "B": "GGCLVK"}])
        self.pdb_input = PDBInput(self.structure, name="synth")

    def test_is_ensemble_false_for_single_model(self):
        self.assertFalse(self.pdb_input.is_ensemble)

    def test_model_name_has_no_model_suffix(self):
        model = self.pdb_input.models[0]
        self.assertEqual(self.pdb_input.model_name(model), "synth")

    def test_chain_pairs_two_chains(self):
        model = self.pdb_input.models[0]
        self.assertEqual(self.pdb_input.chain_pairs(model), [("A", "B")])

    def test_pair_name(self):
        model = self.pdb_input.models[0]
        self.assertEqual(self.pdb_input.pair_name(model, "A", "B"), "synth_A-B")


class TestPDBInputEnsemble(unittest.TestCase):
    def setUp(self):
        self.structure = _make_structure(
            [{"A": "MKTAYI", "B": "GGCLVK"}, {"A": "MKTAYI", "B": "GGCLVK"}]
        )
        self.pdb_input = PDBInput(self.structure, name="synth")

    def test_is_ensemble_true_for_multiple_models(self):
        self.assertTrue(self.pdb_input.is_ensemble)

    def test_model_name_has_model_suffix(self):
        model0, model1 = self.pdb_input.models
        self.assertEqual(self.pdb_input.model_name(model0), "synth_model0")
        self.assertEqual(self.pdb_input.model_name(model1), "synth_model1")


def _write_ensemble(path: Path, remarks: bool) -> Path:
    lines = []
    for n in (1, 2):
        if remarks:
            lines.append(f"REMARK     MODEL {n} FROM cluster_{n}_model_1.pdb\n")
        lines.append(f"MODEL {n:8d}\n")
        for chain in "AB":
            lines.append(
                f"ATOM      1  CA  ALA {chain}   1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}"
                f"  1.00  0.00           C\n"
            )
        lines.append("ENDMDL\n")
    path.write_text("".join(lines))
    return path


class TestModelNames(unittest.TestCase):
    def test_model_names_from_remark_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            for remarks, names in (
                (True, ["cluster_1_model_1", "cluster_2_model_1"]),
                (False, ["ens_model0", "ens_model1"]),
            ):
                pdb_file = _write_ensemble(Path(tmp) / "ens.pdb", remarks)
                pdb_input = PDBInput.from_file(pdb_file).renumber()
                self.assertEqual(
                    [pdb_input.model_name(m) for m in pdb_input.models], names
                )

    def test_duplicate_model_names_are_refused(self):
        from deeprank_gnn.main import deeprank_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            files = [_write_ensemble(Path(tmp) / f"{n}.pdb", True) for n in "ab"]
            workspace = Path(tmp) / "ws"
            workspace.mkdir()
            with self.assertRaisesRegex(ValueError, "unique names"):
                deeprank_pipeline(files, 1, workspace)


class TestRenumber(unittest.TestCase):
    def test_renumber_closes_gaps(self):
        structure = _make_structure([{"A": "MKTAYI"}])
        # Introduce gaps/non-sequential numbering in the original residue ids
        chain = list(structure[0])[0]
        for offset, residue in enumerate(list(chain)):
            h, _, ins = residue.id
            residue.id = (h, 100 + offset * 5, ins)

        pdb_input = PDBInput(structure, name="synth").renumber()

        chain = list(pdb_input.models[0])[0]
        residue_numbers = [res.id[1] for res in chain]
        self.assertEqual(residue_numbers, list(range(1, len(residue_numbers) + 1)))

    def test_renumber_removes_waters_and_ligands(self):
        structure = _make_structure([{"A": "MKTAYI", "B": "GGCLVK"}])
        chain = structure[0]["A"]
        for i, resname in enumerate(("HOH", "ZN", "HEM"), start=1):
            residue = Residue.Residue((f"H_{resname}", 100 + i, " "), resname, "")
            chain.add(residue)
        # a modified amino acid is kept
        mse = Residue.Residue(("H_MSE", 200, " "), "MSE", "")
        structure[0]["B"].add(mse)

        pdb_input = PDBInput(structure, name="synth").renumber()

        model = pdb_input.models[0]
        self.assertEqual(
            [res.get_resname() for res in model["A"]],
            ["MET", "LYS", "THR", "ALA", "TYR", "ILE"],
        )
        self.assertEqual(len(model["B"]), 7)
        self.assertEqual(
            pdb_input.to_multi_fasta().sequences["synth.A"].sequence, "MKTAYI"
        )

    def test_renumber_keeps_unknown_modified_amino_acids(self):
        structure = _make_structure([{"A": "MKTAYI", "B": "GGCLVK"}])
        chain = structure[0]["A"]
        # an unknown modified amino acid, recognised by its backbone atoms,
        # between the 3rd and 4th residues
        xyz = Residue.Residue(("H_XYZ", 3, "A"), "XYZ", "")
        for name in ("N", "CA", "C", "O"):
            xyz.add(Atom.Atom(name, np.zeros(3), 20.0, 1.0, " ", name, 1, name[0]))
        residues = list(chain)
        for res in residues[3:]:
            chain.detach_child(res.id)
        chain.add(xyz)
        for res in residues[3:]:
            chain.add(res)

        pdb_input = PDBInput(structure, name="synth").renumber()

        model = pdb_input.models[0]
        self.assertEqual(
            [(res.id[1], res.get_resname()) for res in model["A"]][2:5],
            [(3, "THR"), (4, "XYZ"), (5, "ALA")],
        )
        self.assertEqual(
            pdb_input.to_multi_fasta().sequences["synth.A"].sequence, "MKTXAYI"
        )

    def test_renumber_converts_modified_amino_acids_to_their_parent(self):
        structure = _make_structure([{"B": "GGCLVK"}])
        chain = Chain.Chain("A")
        atoms = {
            "MSE": ("N", "CA", "C", "O", "CB", "CG", "SE", "CE"),
            "HYP": ("N", "CA", "C", "O", "CB", "CG", "CD", "OD1"),
            "SEP": ("N", "CA", "C", "O", "CB", "OG", "P"),
        }
        for i, (resname, names) in enumerate(atoms.items(), start=1):
            res = Residue.Residue((f"H_{resname}", i, " "), resname, "")
            for name in names:
                element = "SE" if name == "SE" else name[0]
                res.add(Atom.Atom(name, np.zeros(3), 20.0, 1.0, " ", name, 1, element))
            chain.add(res)
        structure[0].add(chain)

        pdb_input = PDBInput(structure, name="synth").renumber()

        mse, hyp, sep = pdb_input.models[0]["A"]
        self.assertEqual((mse.id[0], mse.get_resname()), (" ", "MET"))
        self.assertEqual([a.get_id() for a in mse if a.element == "S"], ["SD"])
        self.assertEqual(hyp.get_resname(), "PRO")
        self.assertNotIn("OD1", hyp)
        self.assertEqual((sep.id[0], sep.get_resname()), ("H_SEP", "SEP"))
        self.assertEqual(
            pdb_input.to_multi_fasta().sequences["synth.A"].sequence, "MPX"
        )

    def test_renumber_drops_chains_without_amino_acids(self):
        structure = _make_structure([{"A": "MKTAYI", "B": "GGCLVK"}])
        water_chain = Chain.Chain("W")
        for i in range(1, 4):
            water_chain.add(Residue.Residue(("W", i, " "), "HOH", ""))
        structure[0].add(water_chain)

        pdb_input = PDBInput(structure, name="synth").renumber()

        model = pdb_input.models[0]
        self.assertEqual([chain.id for chain in model], ["A", "B"])
        self.assertEqual(pdb_input.chain_pairs(model), [("A", "B")])


class TestToMultiFasta(unittest.TestCase):
    def test_identical_sequences_are_deduped(self):
        # Homodimer: chains A and B share the same sequence
        structure = _make_structure([{"A": "MKTAYI", "B": "MKTAYI"}])
        pdb_input = PDBInput(structure, name="synth")

        multi_fasta = pdb_input.to_multi_fasta()

        self.assertEqual(len(multi_fasta.sequences), 1)
        self.assertEqual(
            multi_fasta.label_map["synth.A"], multi_fasta.label_map["synth.B"]
        )

    def test_distinct_sequences_are_kept_separate(self):
        structure = _make_structure([{"A": "MKTAYI", "B": "GGCLVK"}])
        pdb_input = PDBInput(structure, name="synth")

        multi_fasta = pdb_input.to_multi_fasta()

        self.assertEqual(len(multi_fasta.sequences), 2)
        self.assertNotEqual(
            multi_fasta.label_map["synth.A"], multi_fasta.label_map["synth.B"]
        )


class TestWriteChainPairs(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.tmp_path = Path(self.tmpdir.name)

        self.structure = _make_structure(
            [{"A": "MKTAYI", "B": "GGCLVK", "C": "PPQRST"}]
        )
        self.pdb_input = PDBInput(self.structure, name="synth")

        # Fake per-chain embeddings, standing in for write_embeddings() output
        self.embedding_dir = self.tmp_path / "embeddings"
        self.embedding_dir.mkdir()
        self.chain_tensors = {}
        for chain_id in ("A", "B", "C"):
            tensor = torch.rand(6, 4)
            self.chain_tensors[chain_id] = tensor
            torch.save(
                {"label": f"synth.{chain_id}", "representations": {33: tensor}},
                self.embedding_dir / f"synth.{chain_id}.pt",
            )

        self.pdb_dir = self.tmp_path / "structures"
        self.pair_info = self.pdb_input.write_chain_pairs(
            self.pdb_dir, self.embedding_dir
        )

    def test_one_pdb_file_per_chain_pair(self):
        expected_roots = {"synth_A-B", "synth_A-C", "synth_B-C"}
        written = {p.stem for p in self.pdb_dir.glob("*.pdb")}
        self.assertEqual(written, expected_roots)

    def test_pair_info_keeps_original_chain_ids(self):
        self.assertEqual(self.pair_info["synth_A-B"], ("synth", "A", "B"))
        self.assertEqual(self.pair_info["synth_A-C"], ("synth", "A", "C"))
        self.assertEqual(self.pair_info["synth_B-C"], ("synth", "B", "C"))

    def test_written_pdb_chains_are_relabeled_to_A_and_B(self):
        from Bio.PDB import PDBParser

        parser = PDBParser(QUIET=True)
        for root in ("synth_A-B", "synth_A-C", "synth_B-C"):
            structure = parser.get_structure(root, self.pdb_dir / f"{root}.pdb")
            chain_ids = {chain.id for chain in structure[0]}
            self.assertEqual(chain_ids, {"A", "B"})

    def test_embedding_files_copied_under_relabeled_names(self):
        # synth_A-C pairs original chain A (-> A) with original chain C (-> B)
        pt_a = torch.load(self.embedding_dir / "synth_A-C.A.pt")
        pt_b = torch.load(self.embedding_dir / "synth_A-C.B.pt")
        self.assertTrue(
            torch.equal(pt_a["representations"][33], self.chain_tensors["A"])
        )
        self.assertTrue(
            torch.equal(pt_b["representations"][33], self.chain_tensors["C"])
        )


class TestPDBInputFromFile(unittest.TestCase):
    def test_from_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            structure = _make_structure([{"A": "MKTAYI", "B": "GGCLVK"}])

            pdb_file = tmp_path / "synth.pdb"
            io = PDBIO()
            io.set_structure(structure)
            io.save(str(pdb_file))

            pdb_input = PDBInput.from_file(pdb_file)

            self.assertEqual(pdb_input.name, "synth")
            self.assertEqual(len(pdb_input.models), 1)
            chain_ids = {chain.id for chain in pdb_input.models[0]}
            self.assertEqual(chain_ids, {"A", "B"})


if __name__ == "__main__":
    unittest.main()
