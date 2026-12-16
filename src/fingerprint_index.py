"""Read compact candidate fingerprints with NumPy; no extraction or installation.

FingerprintIndex(directory).get(rows, view='public') returns packed uint8
fingerprints, S64 molecular formulas and uint8 status (0 valid, 1 invalid).
Row numbers are scoped to the named collection in INDEX.json.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np


class FingerprintIndex:
    def __init__(self, directory, collection='pubchem', cache_parts=4):
        self.root = Path(directory).resolve()
        self.index = json.loads((self.root / 'INDEX.json').read_text())
        if self.index.get('format') != 'candidate-fingerprint-index-v1':
            raise ValueError('Unsupported fingerprint index')
        self.spec = self.index['collections'][collection]
        self.parts = self.spec['parts']
        self.starts = np.asarray([p['start'] for p in self.parts], dtype=np.int64)
        end = 0
        for p in self.parts:
            if p['start'] != end or p['rows'] <= 0:
                raise ValueError('Noncontiguous fingerprint coverage')
            end += p['rows']
        if end != self.spec['rows']:
            raise ValueError('Incomplete fingerprint coverage')
        self.cache_parts = max(1, int(cache_parts))
        self.cache = OrderedDict()

    def _path(self, name):
        p = Path(name)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError('Index path must be relative')
        p = (self.root / p).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError('Index path escapes directory')
        return p

    def _array(self, rec):
        path = self._path(rec['file'])
        dtype = np.dtype(rec['dtype'])
        if dtype.hasobject or any(int(n) < 0 for n in rec['shape']):
            raise ValueError('Invalid array layout')
        count = 1
        for n in rec['shape']:
            count *= int(n)
        length = count * dtype.itemsize
        offset = int(rec['offset'])
        if offset < 0 or offset + length > path.stat().st_size:
            raise ValueError('Array range exceeds container')
        if not length:
            a = np.empty(rec['shape'], dtype=dtype)
            a.flags.writeable = False
            return a
        return np.memmap(path, mode='r', dtype=dtype, shape=tuple(rec['shape']),
                         offset=offset, order=rec.get('order', 'C'))

    def _part(self, i):
        if i not in self.cache:
            p = self.parts[i]
            a = {k: self._array(v) for k, v in p['arrays'].items()}
            n, unit = p['rows'], self.spec['unit_bytes']
            nw = (self.spec['packed_bytes'] + unit - 1) // unit
            if a['word_mask'].shape != (n, (nw + 7) // 8):
                raise ValueError('Fingerprint mask shape differs')
            if a['word_off'].shape != (n + 1,) or int(a['word_off'][0]) != 0:
                raise ValueError('Fingerprint offset shape differs')
            if int(a['word_off'][-1]) != len(a['words']):
                raise ValueError('Fingerprint offset endpoint differs')
            if a['formula_ids'].shape != (n,) or a['status'].shape != (n,):
                raise ValueError('Fingerprint annotation shape differs')
            self.cache[i] = a
            while len(self.cache) > self.cache_parts:
                self.cache.popitem(last=False)
        self.cache.move_to_end(i)
        return self.cache[i]

    def get(self, rows, view='public'):
        raw = np.asarray(rows)
        if raw.size and raw.dtype.kind not in 'iu':
            raise TypeError('Fingerprint rows must be integers')
        if raw.ndim != 1 or np.any(raw < 0) or np.any(raw >= self.spec['rows']):
            raise IndexError('Fingerprint row outside collection')
        ix = raw.astype(np.int64)
        fp = np.zeros((len(ix), self.spec['packed_bytes']), np.uint8)
        formula = np.empty(len(ix), 'S64')
        status = np.empty(len(ix), np.uint8)
        dictionary = self._array(self.spec['formula_dictionary'])
        part_ids = np.searchsorted(self.starts, ix, side='right') - 1
        unit = self.spec['unit_bytes']
        nw = (self.spec['packed_bytes'] + unit - 1) // unit
        for i in np.unique(part_ids):
            output = np.flatnonzero(part_ids == i)
            local = ix[output] - self.starts[i]
            a = self._part(int(i))
            present = np.unpackbits(a['word_mask'][local], axis=1, count=nw,
                                    bitorder='little').astype(bool)
            recovered = np.zeros((len(local), nw), dtype=f'<u{unit}')
            for j, row in enumerate(local):
                lo, hi = int(a['word_off'][row]), int(a['word_off'][row + 1])
                if hi < lo or hi > len(a['words']) or hi - lo != int(present[j].sum()):
                    raise ValueError('Fingerprint word count differs')
                recovered[j, present[j]] = a['words'][lo:hi]
            fp[output] = recovered.view(np.uint8)[:, :self.spec['packed_bytes']]
            formula[output] = dictionary[a['formula_ids'][local]]
            status[output] = a['status'][local]
        if np.any(status > 1):
            raise ValueError('Unsupported source fingerprint status')
        if view == 'native':
            return fp, formula, status
        spec = self.spec['views'][view]
        selected = self._array(spec['native_positions']).astype(np.int64)
        if np.any(selected < 0) or np.any(selected >= self.spec['bits']):
            raise ValueError('Fingerprint projection outside native bit space')
        bits = np.unpackbits(fp, axis=1, count=self.spec['bits'],
                             bitorder=self.spec['bitorder'])[:, selected]
        return np.packbits(bits, axis=1, bitorder=spec['bitorder']), formula, status

    def verify(self):
        """Explicit full container SHA-256 validation; call once when desired."""
        for name, rec in self.index['containers'].items():
            path = self._path(name)
            if path.stat().st_size != rec['bytes']:
                raise ValueError('Container size differs: ' + name)
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(8 << 20), b''):
                    h.update(block)
            if h.hexdigest() != rec['sha256']:
                raise ValueError('Container SHA-256 differs: ' + name)
        return True


class CandidateView:
    """Mass-sorted windows over unchanged base, delta and growth files.

    Source row IDs remain local to ORIGINS. Requested annotations are NumPy
    masked arrays: a missing source field stays masked, never an observed zero.
    Only the selected mass window is combined and sorted in memory.
    """
    ORIGINS = ('base', 'delta', 'growth')

    def __init__(self, directory):
        self.root = Path(directory)
        self.sources = []
        self.cache = {}
        for origin, prefix in enumerate(('pc_', 'delta_pc_', 'growth_pc_')):
            mass_path = (self.root / 'casmi26-pubchem-tier' / 'pc_mass.npy'
                         if origin == 0 else self.root / (prefix + 'mass.npy'))
            mass = np.load(mass_path, mmap_mode='r', allow_pickle=False)
            if mass.ndim != 1 or mass.dtype.kind != 'f':
                raise ValueError('Expected one-dimensional floating masses')
            self.sources.append((prefix, mass_path.parent, mass))

    def _field(self, origin, field):
        if not field or not all(c.isalnum() or c == '_' for c in field):
            raise ValueError('Invalid annotation name')
        key = (origin, field)
        if key not in self.cache:
            prefix, _, mass = self.sources[origin]
            path = self.root / (prefix + field + '.npy')
            if not path.is_file():
                self.cache[key] = None
            else:
                a = np.load(path, mmap_mode='r', allow_pickle=False)
                if a.ndim != 1 or len(a) != len(mass):
                    raise ValueError('Annotation row alignment differs: ' + path.name)
                self.cache[key] = a
        return self.cache[key]

    def window(self, mass, ppm=10, fields=('lsid', 'lpmid'), smiles=False):
        """Inclusive neutral-mass window; ties use base, delta, growth order.

        Returns mass, origin (uint8), source_row (int64), annotations and,
        optionally, decoded SMILES. Base source_row indexes FingerprintIndex's
        pubchem collection. Supplement row IDs must never index that collection.
        Formula-isomer counts retain their original source snapshot semantics.
        """
        mass, ppm = float(mass), float(ppm)
        if not np.isfinite(mass) or mass <= 0 or not np.isfinite(ppm) or ppm < 0:
            raise ValueError('Expected positive finite mass and nonnegative ppm')
        fields = tuple(fields)
        if len(set(fields)) != len(fields) or set(fields) & {'mass','origin','source_row','smiles'}:
            raise ValueError('Duplicate or reserved annotation name')
        radius = mass * ppm * 1e-6
        rows, masses, origins = [], [], []
        for origin, (_, _, a) in enumerate(self.sources):
            lo = int(np.searchsorted(a, mass - radius, side='left'))
            hi = int(np.searchsorted(a, mass + radius, side='right'))
            selected = a[lo:hi]
            if np.any(~np.isfinite(selected)) or np.any(selected[1:] < selected[:-1]):
                raise ValueError('Source window is not finite and mass-sorted')
            rows.append(np.arange(lo, hi, dtype=np.int64))
            masses.append(selected)
            origins.append(np.full(hi-lo, origin, np.uint8))
        combined_mass = np.concatenate(masses)
        order = np.argsort(combined_mass, kind='stable')
        result = {'mass':combined_mass[order],
                  'origin':np.concatenate(origins)[order],
                  'source_row':np.concatenate(rows)[order]}
        for field in fields:
            arrays = [self._field(i, field) for i in range(3)]
            present = [a for a in arrays if a is not None]
            if not present:
                raise KeyError('No source provides annotation: ' + field)
            dtype = np.result_type(*(a.dtype for a in present))
            parts = [np.ma.masked_all(len(r), dtype=dtype) if a is None
                     else np.ma.array(a[r], mask=False)
                     for a, r in zip(arrays, rows)]
            result[field] = np.ma.concatenate(parts)[order]
        if smiles:
            strings = []
            for origin, (prefix, folder, a) in enumerate(self.sources):
                off = np.load(folder / (prefix+'off.npy'), mmap_mode='r', allow_pickle=False)
                data = np.load(folder / (prefix+'smiles.npy'), mmap_mode='r', allow_pickle=False)
                if off.ndim != 1 or len(off) != len(a)+1 or data.ndim != 1 or data.dtype != np.uint8:
                    raise ValueError('SMILES layout differs')
                for row in rows[origin]:
                    lo, hi = int(off[row]), int(off[row+1])
                    if not 0 <= lo <= hi <= len(data):
                        raise ValueError('SMILES offset outside buffer')
                    strings.append(data[lo:hi].tobytes().decode('ascii'))
            result['smiles'] = np.asarray(strings, dtype=object)[order]
        return result
