.. _howto_add_database_reader:

Add a reader for your own database
==================================

Goal
----

To train with data of your own, which is not one of the databases that
the package reads.  The reader of this page reads a toy database: for
each record one file with the signal and one file with its annotation.

What a reader is
----------------

A reader is a class derived from
:class:`~torch_ecg.databases.base._DataBase` that lists the records of
a database and loads their signals and annotations.  A dataset, a
training script, or a notebook of yours uses it through five members:

- ``_ls_rec`` lists the records,
- ``load_data`` reads the signal of one record,
- ``load_ann`` reads the annotation of one record,
- ``database_info`` describes the database,
- ``url`` says where it is downloaded from.

Three conventions of the package go with them.  ``load_data`` returns
an array of the shape ``(n_leads, n_samples)``, lead first, as in
:ref:`concepts/representations`.  ``fs`` and ``all_leads`` say what the
signals are.  And ``_ls_rec`` fills two attributes that the base class
reads: the names of the records in ``_all_records``, and a table in
``_df_records`` whose column ``path`` holds the path of each record
without its suffix, indexed by name; ``get_absolute_path`` adds the
suffix.

For a database hosted on PhysioNet in the WFDB format, derive the
reader from :class:`~torch_ecg.databases.PhysioNetDataBase` instead,
which adds the listing and the downloading of that format.

The toy database
----------------

Six records of two leads and ten seconds, each with a diagnosis:

.. code-block:: python

    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from torch_ecg.databases.base import DataBaseInfo, _DataBase


    def make_toy_database(db_dir: Path, n_records: int = 6) -> None:
        """Write a toy database: for each record a signal file and an annotation file."""
        rng = np.random.default_rng(0)
        db_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(n_records):
            record = f"rec-{idx:03d}"
            signal = rng.normal(size=(2, 5000)).astype("float32")  # 2 leads, 10 s at 500 Hz
            np.save(db_dir / f"{record}.npy", signal)
            annotation = {"label": "AF" if idx % 2 else "Normal", "age": 60 + idx}
            (db_dir / f"{record}.json").write_text(json.dumps(annotation))


The reader
----------

.. code-block:: python

    import os
    from typing import Any, Optional, Union

    _MY_DATABASE_INFO = DataBaseInfo(
        title="My database",
        about=["ECGs of 2 leads, with one diagnosis per record."],
        usage=["classification of a whole record"],
        references=[],
    )


    class MyDatabase(_DataBase):
        __name__ = "MyDatabase"

        def __init__(
            self,
            db_dir: Optional[Union[str, bytes, os.PathLike]] = None,
            working_dir: Optional[Union[str, bytes, os.PathLike]] = None,
            verbose: int = 1,
            **kwargs: Any,
        ) -> None:
            super().__init__(db_name="my-database", db_dir=db_dir, working_dir=working_dir, verbose=verbose, **kwargs)
            self.data_ext = "npy"
            self.ann_ext = "json"
            self.fs = 500
            self.all_leads = ["I", "II"]
            self._all_records = None
            self._ls_rec()  # list the records now, as the built-in readers do

        def _ls_rec(self) -> None:
            self._df_records = pd.DataFrame()
            self._df_records["path"] = sorted(self.db_dir.glob(f"*.{self.data_ext}"))
            self._df_records["path"] = self._df_records["path"].apply(lambda x: x.with_suffix(""))
            self._df_records["record"] = self._df_records["path"].apply(lambda x: x.name)
            self._df_records = self._df_records.set_index("record")
            self._all_records = self._df_records.index.values.tolist()

        def load_data(self, rec: Union[str, int], leads=None, data_format: str = "channel_first", **kwargs: Any) -> np.ndarray:
            if isinstance(rec, int):
                rec = self[rec]
            signal = np.load(self.get_absolute_path(rec, extension=self.data_ext))
            indices = [self.all_leads.index(lead) for lead in self._normalize_leads(leads)]
            signal = signal[indices]
            if data_format == "channel_last":
                signal = signal.T
            return signal

        def load_ann(self, rec: Union[str, int], **kwargs: Any) -> dict:
            if isinstance(rec, int):
                rec = self[rec]
            return json.loads(self.get_absolute_path(rec, extension=self.ann_ext).read_text())

        @property
        def database_info(self) -> DataBaseInfo:
            return _MY_DATABASE_INFO

        @property
        def url(self) -> str:
            return ""  # the records are not downloaded from anywhere


    import tempfile

    work_dir = Path(tempfile.mkdtemp(prefix="my-database-"))
    db_dir = work_dir / "records"
    make_toy_database(db_dir)
    reader = MyDatabase(db_dir, working_dir=work_dir / "working")

    len(reader)   # 6
    reader[0]     # 'rec-000'
    reader.all_records   # ['rec-000', 'rec-001', 'rec-002', 'rec-003', 'rec-004', 'rec-005']
    signal = reader.load_data(0)
    signal.shape, signal.dtype   # ((2, 5000), dtype('float32'))
    reader.load_ann(0)   # {'label': 'Normal', 'age': 60}
    reader.load_data("rec-001", leads="II").shape   # (1, 5000)
    reader.load_data(0, data_format="channel_last").shape   # (5000, 2)
    reader.fs, reader.all_leads   # (500, ['I', 'II'])

A record is addressed by its name or by its index in ``all_records``.

One choice in ``__init__`` is worth knowing.  The call of ``_ls_rec``
lists the records when the reader is created, as the built-in readers
do; without it, ``len`` and ``all_records`` would list them at their
first call.  And ``working_dir`` is where the reader keeps its
intermediate files, in a folder named after the database; without it
the folder lies under ``DEFAULTS.working_dir``, in the cache of the
package, so the toy database keeps everything in its temporary
directory.

Use it in a dataset
-------------------

A dataset turns the records into the tensors a model is trained on.
For the toy database a plain ``torch.utils.data.Dataset`` is enough:

.. code-block:: python

    import torch
    from torch.utils.data import DataLoader, Dataset

    CLASSES = ["Normal", "AF"]


    class MyDataset(Dataset):
        def __init__(self, reader: MyDatabase, classes: list) -> None:
            self.reader = reader
            self.classes = classes

        def __len__(self) -> int:
            return len(self.reader)

        def __getitem__(self, index: int) -> tuple:
            signal = torch.as_tensor(self.reader.load_data(index))
            label = torch.zeros(len(self.classes))
            label[self.classes.index(self.reader.load_ann(index)["label"])] = 1.0
            return signal, label


    loader = DataLoader(MyDataset(reader, CLASSES), batch_size=4, shuffle=False)
    signals, labels = next(iter(loader))
    tuple(signals.shape), tuple(labels.shape)   # ((4, 2, 5000), (4, 2))
    labels[0].tolist()   # [1.0, 0.0]

The datasets that ship with the package cut their records into
segments, select the leads, and preprocess the signals, as
the page :ref:`ug_data` shows; the dataset example of the :ref:`gallery
<examples>` walks through one of them.

Test
----

The test writes the toy database into the temporary directory of
pytest, and checks the listing, one signal, and one annotation:

.. code-block:: python

    def test_my_database(tmp_path):
        make_toy_database(tmp_path / "records")
        reader = MyDatabase(tmp_path / "records", working_dir=tmp_path / "working")
        assert len(reader) == 6
        assert reader[0] == "rec-000"
        assert reader.load_data(0).shape == (2, 5000)
        assert reader.load_data(0, leads="II").shape == (1, 5000)
        assert reader.load_ann(0) == {"label": "Normal", "age": 60}

In a test module, the function follows the definition of the reader,
with the import of ``Path`` and ``make_toy_database``.

Add it to the package
---------------------

A reader of yours works from anywhere; nothing has to be registered.
To ship it with the package, put it next to the readers of the same
kind under ``torch_ecg/databases/``, import it in the ``__init__`` of
that package and add it to its ``__all__``, which is what
:func:`~torch_ecg.databases.list_databases` reads, and add a module
for it to ``test/test_databases/``.
