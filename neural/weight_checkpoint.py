"""Atomic, locked, weight-only persistence for the bounded online learner."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

import numpy as np


def array_hash(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


class WeightCheckpoint:
    """One writer; validate completely before touching W. Never rebase bounds."""
    def __init__(self, learner, path, context, read_only=False):
        self.read_only = bool(read_only)
        self.save_count = 0
        self.last_save_utc = None
        self.learner = learner
        self.path = Path(path).expanduser().resolve()
        initial = learner.net.W.copy()
        initial[learner.pre, learner.post] = learner.base
        self.metadata = dict(version=1, n=int(learner.net.n),
                             initial_matrix_sha256=array_hash(initial),
                             edge_index_sha256=array_hash(np.stack((learner.pre, learner.post))),
                             context=context)
        self._lock = None
        self._saved_hash = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = open(str(self.path) + '.lock', 'a')
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self.close()
            raise RuntimeError(f'Weight checkpoint already in use: {self.path}') from e

    def _validate(self, weights):
        a = self.learner
        if weights.shape != a.base.shape or weights.dtype != a.base.dtype:
            raise ValueError('Checkpoint weight shape/dtype mismatch')
        if not np.isfinite(weights).all():
            raise ValueError('Checkpoint contains non-finite weights')
        if np.any(weights < .95 * a.base) or np.any(weights > 1.05 * a.base):
            raise ValueError('Checkpoint exceeds original weight bounds (+/-5%)')

    def load(self):
        if not self.path.exists():
            return False
        try:
            with np.load(self.path, allow_pickle=False) as data:
                if set(data.files) != {'metadata', 'weights'}:
                    raise ValueError('Unexpected checkpoint fields')
                metadata = json.loads(str(data['metadata'].item()))
                weights = data['weights'].copy()
            if metadata != self.metadata:
                raise ValueError('Checkpoint network/configuration mismatch')
            self._validate(weights)
        except Exception as e:
            raise ValueError(f'Cannot load weight checkpoint {self.path}: {e}') from e
        # Construct CSR before committing any network change.
        a = self.learner
        csr = None
        if hasattr(a.net, '_csr'):
            from scipy.sparse import csr_matrix
            matrix = a.net.W.copy()
            matrix[a.pre, a.post] = weights
            csr = csr_matrix(matrix.T)
        a.net.W[a.pre, a.post] = weights
        if csr is not None:
            a.net._csr = csr
        a.clear()  # Never carry a previous trajectory's delayed credit across restart.
        self._saved_hash = array_hash(weights)
        return True

    def save(self):
        if self.read_only:
            raise RuntimeError('Evaluation checkpoint is read-only')
        if self._lock is None:
            raise RuntimeError('Checkpoint is closed')
        a = self.learner
        weights = a.net.W[a.pre, a.post].copy()
        self._validate(weights)
        current_hash = array_hash(weights)
        if current_hash == self._saved_hash and self.path.exists():
            return False
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=self.path.name+'.', suffix='.tmp', delete=False) as handle:
                temporary = handle.name
                np.savez(handle, metadata=np.array(json.dumps(self.metadata, sort_keys=True)), weights=weights)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            temporary = None
            directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self._saved_hash = current_hash
            self.save_count += 1
            self.last_save_utc = datetime.now(timezone.utc).isoformat()
            return True
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)

    def close(self):
        if self._lock is not None:
            self._lock.close()
            self._lock = None
