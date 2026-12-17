import os
import sys
import glob
import h5py
import copy
from tqdm import tqdm
import time
import multiprocessing as mp
from functools import partial
import pickle
import torch
import warnings
from Bio.PDB.PDBParser import PDBParser
from Bio import BiopythonWarning

from .ResidueGraph import ResidueGraph
from .Graph import Graph

warnings.filterwarnings("ignore", category=BiopythonWarning)


class GraphHDF5(object):
    def __init__(
        self,
        pdb_path,
        ref_path=None,
        graph_type="residue",
        pssm_path=None,
        embedding_path=None,
        select=None,
        outfile="graph.hdf5",
        nproc=1,
        use_tqdm=True,
        tmpdir="./",
        limit=None,
        batch_size=500,
        biopython=False,
    ):
        """Master class from which graphs are computed
        Args:
            pdb_path (str): path to the docking models
            ref_path (str, optional): path to the reference model. Defaults to None.
            graph_type (str, optional): Defaults to 'residue'.
            pssm_path ([type], optional): path to the pssm file. Defaults to None.
            embedding_path ([type], optional): path to the esm embedding file. Defaults to None.
            select (str, optional): filter files that starts with 'input'. Defaults to None.
            outfile (str, optional): Defaults to 'graph.hdf5'.
            nproc (int, optional): number of processors. Default to 1.
            use_tqdm (bool, optional): Default to True.
            tmpdir (str, optional): Default to `./`.
            limit (int, optional): Default to None.
            batch_size (int, optional): number of model graphs generated and merged
                into the HDF5 before their pickles are deleted, bounding peak disk.
                Default to 500; 0 or None keeps the old all-at-once behaviour.


            >>> pdb_path = './data/pdb/1ATN/'
            >>> embedding_path = './data/embedding/1ATN/'

            >>> GraphHDF5(pdb_path=pdb_path, embedding_path=embedding_path,
                          graph_type='residue', outfile='1AK4_residue.hdf5')
        """
        # get the list of PDB names
        pdbs = list(filter(lambda x: x.endswith(".pdb"), os.listdir(pdb_path)))
        if select is not None:
            pdbs = list(filter(lambda x: x.startswith(select), pdbs))

        # get the full path of the pdbs
        pdbs = [os.path.join(pdb_path, name) for name in pdbs]
        if limit is not None:
            if isinstance(limit, list):
                pdbs = pdbs[limit[0] : limit[1]]
            else:
                pdbs = pdbs[:limit]

        # fail early (as deeprank-ab does) when there is nothing to do, rather
        # than later with a confusing range()/missing-HDF5 error
        if len(pdbs) == 0:
            raise FileNotFoundError(f"no .pdb files found under {pdb_path}")

        # get the pssm data
        pssm = {}
        for p in pdbs:
            base = os.path.basename(p)
            mol_name = os.path.splitext(base)[0]
            base_name = mol_name.split("_")[0]
            if pssm_path is not None:
                pssm[p] = self._get_pssm(pssm_path, mol_name, base_name)
            else:
                pssm[p] = None

        # get the ref path
        if ref_path is None:
            ref = None
        else:
            ref = os.path.join(ref_path, base_name + ".pdb")

        if embedding_path is None:
            raise ValueError("Please provide path to the embeddings")
        else:
            self.embedding_path = embedding_path

        # compute all the graphs on 1 core and directly
        # store the graphs the HDF5 file
        if nproc == 1:
            graphs = self.get_all_graphs(pdbs, pssm, ref, outfile, use_tqdm, biopython)

        else:
            if not os.path.isdir(tmpdir):
                os.mkdir(tmpdir)

            # Start workers with "spawn": the parent imports torch, and forking a
            # process whose BLAS/OpenMP thread pools are live can deadlock the
            # children. spawn also matches deeprank-ab and is the method Python is
            # moving to by default.
            ctx = mp.get_context("spawn")

            part_process = partial(
                self._pickle_one_graph,
                pssm=pssm,
                ref=ref,
                tmpdir=tmpdir,
                biopython=biopython,
            )

            # Generate graphs and merge them into the HDF5 one batch at a time,
            # so at most `batch_size` pickles exist on disk at once. Peak disk is
            # then bounded instead of growing with the number of models, which
            # otherwise exhausts the filesystem on large ensembles (issue #59).
            step = batch_size if batch_size and batch_size > 0 else len(pdbs)
            pool = ctx.Pool(nproc)
            try:
                for start in range(0, len(pdbs), step):
                    batch = pdbs[start : start + step]
                    chunksize = max(1, len(batch) // (nproc * 8))
                    for _ in pool.imap_unordered(
                        part_process, batch, chunksize=chunksize
                    ):
                        pass
                    # merge this batch's pickles and delete them before the next
                    # batch is generated; the first batch truncates the file,
                    # later batches append to it.
                    self._merge_pickles(
                        outfile, tmpdir, "w" if start == 0 else "a", select
                    )
            finally:
                pool.close()
                pool.join()

        # clean up
        rmfiles = glob.glob("*.izone") + glob.glob("*.lzone") + glob.glob("*.refpairs")
        for f in rmfiles:
            os.remove(f)

        # add embedding to the hdf5 file
        self._add_embedding(outfile=outfile, pdbs=pdbs, embedding_path=embedding_path)

    @staticmethod
    def _merge_pickles(outfile, tmpdir, mode, select=None):
        """Merge the graph pickles currently in tmpdir into the HDF5, then
        delete them. `mode` is "w" to truncate the file (first batch) or "a"
        to append to it (later batches)."""
        names = glob.glob(os.path.join(tmpdir, "*.pkl"))
        if select is not None:
            names = [n for n in names if os.path.basename(n).startswith(select)]
        with h5py.File(outfile, mode) as f5:
            for name in names:
                with open(name, "rb") as f:
                    g = pickle.load(f)
                try:
                    g.nx2h5(f5)
                except Exception as e:
                    print("Issue encountered while computing graph ", name)
                    print(e)
                    GraphHDF5._remove_partial_graph(f5, g)
                os.remove(name)

    def get_all_graphs(self, pdbs, pssm, ref, outfile, use_tqdm=True, biopython=False):

        graphs = []
        if use_tqdm:
            desc = "{:25s}".format("   Create HDF5")
            lst = tqdm(pdbs, desc=desc, file=sys.stdout)
        else:
            lst = pdbs

        for name in lst:
            try:
                graphs.append(self._get_one_graph(name, pssm, ref, biopython))
            except Exception as e:
                print("Issue encountered while computing graph ", name)
                print(e)

        with h5py.File(outfile, "w") as f5:
            for g in graphs:
                try:
                    g.nx2h5(f5)
                except Exception as e:
                    print("Issue encountered while storing graph ", g.pdb)
                    print(e)
                    GraphHDF5._remove_partial_graph(f5, g)

    @staticmethod
    def _remove_partial_graph(f5, g):
        """Remove the group left behind when storing a graph failed (e.g. a
        chain pair without interface edges), so it is not read later on."""
        if g.name in f5:
            del f5[g.name]

    @staticmethod
    def _pickle_one_graph(name, pssm, ref, tmpdir="./", biopython=False):

        # get the graph
        try:
            g = ResidueGraph(pdb=name, pssm=pssm[name], biopython=biopython)

            if ref is not None:
                g.get_score(ref)

            # pickle it
            mol_name = os.path.basename(name)
            mol_name = os.path.splitext(mol_name)[0]
            fname = os.path.join(tmpdir, mol_name + ".pkl")

            f = open(fname, "wb")
            pickle.dump(g, f)
            f.close()

        except Exception as e:
            print("Issue encountered while storing graph ", name)
            print(e)

    @staticmethod
    def _get_one_graph(name, pssm, ref, biopython):

        # get the graph
        g = ResidueGraph(pdb=name, pssm=pssm[name], biopython=biopython)
        if ref is not None:
            g.get_score(ref)
        return g

    @staticmethod
    def _get_pssm(pssm_path, mol_name, base_name):

        if pssm_path is None:
            return None

        pssmA = os.path.join(pssm_path, base_name + ".A.pssm")
        pssmB = os.path.join(pssm_path, base_name + ".B.pssm")

        # check if the pssms exists
        if os.path.isfile(pssmA) and os.path.isfile(pssmB):
            pssm = {"A": pssmA, "B": pssmB}
        else:
            pssmA = os.path.join(pssm_path, base_name + ".A.pdb.pssm")
            pssmB = os.path.join(pssm_path, base_name + ".B.pdb.pssm")
            if os.path.isfile(pssmA) and os.path.isfile(pssmB):
                pssm = {"A": pssmA, "B": pssmB}
            else:
                pssmA = os.path.join(pssm_path, mol_name + ".A.pdb.pssm")
                pssmB = os.path.join(pssm_path, mol_name + ".B.pdb.pssm")
                if os.path.isfile(pssmA) and os.path.isfile(pssmB):
                    pssm = {"A": pssmA, "B": pssmB}
                else:
                    raise FileNotFoundError("PSSM file for " + mol_name + " not found")
        return pssm

    @staticmethod
    def _add_embedding(outfile, pdbs, embedding_path):
        f = h5py.File(outfile, "r+")
        mols = f.keys()
        for mol in mols:
            residues = f[mol]["nodes"][()]
            embedding_tersor = torch.empty(len(residues), 1280)
            pdb_file = [i for i in pdbs if mol in i][0]
            for i in range(len(residues)):
                chainID = residues[i][0].decode()
                resID = residues[i][1].decode()
                pt_name = mol + "." + chainID + ".pt"
                pt_path = os.path.join(embedding_path, pt_name)
                # res_number = int(resID) - GraphHDF5._get_starting_res(pdb_file, chainID)
                res_number = int(resID)
                try:
                    embedding = torch.load(pt_path)["representations"][33][
                        res_number - 1
                    ]
                    embedding_tersor[i] = embedding
                except:
                    embedding_tersor[i] = torch.zeros(1280)
            # assert not torch.all(torch.eq(embedding_tersor, 0))
            f.create_dataset(f"/{mol}/node_data/embedding", data=embedding_tersor)
        print(f"Embedding added to the {outfile} file")
        f.close()

    '''
    @staticmethod
    def _get_starting_res(pdb_file, chainID):
        """Get the starting residue in a chain"""
        parser = PDBParser()
        structure = parser.get_structure("protein", pdb_file)
        chain = structure[0][chainID]
        start_res = next(chain.get_residues()).get_id()[1]
        return start_res'''
