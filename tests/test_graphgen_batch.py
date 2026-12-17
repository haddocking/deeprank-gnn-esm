"""Batched graph merge in GraphGenMP (issue #59).

The parallel path generates and merges graph pickles one batch at a time,
deleting each batch's pickles before the next batch is produced, so peak disk
is bounded by batch_size instead of the full model count. `_merge_pickles` is
the per-batch step: merge every *.pkl in tmpdir into the HDF5 and remove them;
the first batch truncates the file ("w"), later batches append ("a").
"""

import pickle

import h5py
import networkx as nx
import pytest

from deeprank_gnn.Graph import Graph
from deeprank_gnn.GraphGenMP import GraphHDF5


def _write_pickled_graph(tmpdir, name):
    g = Graph()
    g.name = name
    G = nx.Graph()
    G.add_node(("A", "1"), x=1.0)
    G.add_node(("B", "1"), x=2.0)
    G.add_edge(("A", "1"), ("B", "1"), type=b"interface", dist=5.0)
    g.nx = G
    with open(tmpdir / f"{name}.pkl", "wb") as f:
        pickle.dump(g, f)


def test_merge_pickles_consumes_each_batch_and_appends(tmp_path):
    outfile = tmp_path / "graphs.hdf5"

    # first batch: "w" creates the file and stores both graphs
    for name in ("m1", "m2"):
        _write_pickled_graph(tmp_path, name)
    GraphHDF5._merge_pickles(str(outfile), str(tmp_path), "w")

    # the batch's pickles are deleted -- this is what bounds peak disk
    assert list(tmp_path.glob("*.pkl")) == []
    with h5py.File(outfile, "r") as f5:
        assert set(f5.keys()) == {"m1", "m2"}

    # second batch: "a" appends without dropping the first batch's graphs
    _write_pickled_graph(tmp_path, "m3")
    GraphHDF5._merge_pickles(str(outfile), str(tmp_path), "a")

    assert list(tmp_path.glob("*.pkl")) == []
    with h5py.File(outfile, "r") as f5:
        assert set(f5.keys()) == {"m1", "m2", "m3"}


def test_empty_input_raises(tmp_path):
    """No models (empty dir / everything filtered out) fails fast with a clear
    error, as in deeprank-ab, instead of a confusing range() / missing-HDF5
    error from the batched path."""
    pdb_dir = tmp_path / "pdb"
    pdb_dir.mkdir()
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        GraphHDF5(
            pdb_path=str(pdb_dir),
            embedding_path=str(emb_dir),
            outfile=str(tmp_path / "graphs.hdf5"),
            nproc=1,
        )
