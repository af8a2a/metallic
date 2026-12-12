"""Read the position and topology fields of v9 meshstreams for offline diagnostics."""

import hashlib
import math
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_range(offset, count, stride, end, label, start=0):
    if offset < start or offset > end or not 0 <= count <= (end - offset) // stride:
        raise ValueError(f"{label} exceeds its enclosing byte range")


@dataclass(frozen=True)
class RawPage:
    data: bytes
    header: tuple
    stride: int
    clusters: tuple
    stored_bytes: int
    discarded_position_bits: int | None


class PositionSource:
    """View of an immutable file. Validate all ranges before exposing any arrays."""

    def __init__(self, data, *, cooker=None, asset=None, work=None):
        self.cooker = cooker
        self.asset = asset
        self.work = work
        self.data = data
        require(len(data) >= 216 and data[:8] == b'MTLMSTRM', 'missing meshstream header')
        require(self.u32(8) == 9 and self.u32(12) == 0x01020304, 'expected little-endian v9')
        require(self.u64(16) == len(data), 'invalid file length')
        self.header_digest = hashlib.sha256(data[:216]).hexdigest()
        self.max_page_bytes = self.u32(92)
        require(self.u32(100) == 128 and self.u32(108) == 128, 'unsupported cluster limits')
        self.sections = []
        self.primitive_count, self.primitive_offset = self.table(56, 120, 84, 'primitive')
        self.instance_count, self.instance_offset = self.table(60, 128, 80, 'instance')
        self.group_count, self.group_offset = self.table(76, 152, 44, 'group')
        self.page_count, self.page_offset = self.table(88, 176, 104, 'page')
        _, self.payload_offsets = self.table(88, 184, 8, 'payload offsets')
        # Include instance transforms and the directory used to select pages.
        # A fixed-grid sample cannot attest to unrelated payloads.
        metadata = hashlib.sha256()
        for start, end in self.sections:
            metadata.update(memoryview(data)[start:end])
        self.directory_digest = metadata.hexdigest()
        self.references = set()
        for i in range(self.instance_count):
            ref = self.u32(self.instance_offset + 80 * i + 4)
            require(ref < self.primitive_count, f'instance {i} has invalid primitive')
            self.references.add(ref)
        require(bool(self.references), 'no referenced primitive')
        for primitive in self.references:
            first, count = struct.unpack_from('<II', data, self.primitive_offset + 84 * primitive + 16)
            check_range(first, count, 1, self.page_count, f'primitive {primitive} pages')

    def u32(self, offset):
        return struct.unpack_from('<I', self.data, offset)[0]

    def u64(self, offset):
        return struct.unpack_from('<Q', self.data, offset)[0]

    def table(self, count_field, offset_field, stride, label):
        count, offset = self.u32(count_field), self.u64(offset_field)
        check_range(offset, count, stride, len(self.data), label, 216)
        end = offset + count * stride
        if count:
            self.check_metadata_overlap(offset, end, label)
            self.sections.append((offset, end))
        return count, offset

    def check_metadata_overlap(self, start, end, label):
        for a, b in self.sections:
            require(end <= a or start >= b, f'{label} overlaps meshstream directory data')

    def roots(self):
        pages = set()
        for i in range(self.group_count):
            offset = self.group_offset + i * 44
            primitive, page = struct.unpack_from('<II', self.data, offset)
            require(primitive < self.primitive_count and page < self.page_count, f'invalid group {i}')
            if primitive in self.references and self.u32(offset + 40) & 1:
                pages.add(page)
        return sorted(pages)

    def complete_primitives(self, count):
        candidates = []
        for primitive in self.references:
            offset = self.primitive_offset + 84 * primitive
            levels, first, pages = struct.unpack_from('<III', self.data, offset + 12)
            if levels > 1 and 2 <= pages <= 128:
                candidates.append((pages, primitive, first))
        require(bool(candidates), 'no complete multi-LOD primitives with 2 to 128 pages')
        candidates.sort()
        n = min(count, len(candidates))
        chosen = [candidates[round(i * (len(candidates) - 1) / max(n - 1, 1))] for i in range(n)]
        selected = []
        for pages, primitive, first in chosen:
            for page in range(first, first + pages):
                require(self.u32(self.page_offset + page * 104 + 24) == primitive,
                        f'page {page} is outside primitive {primitive}')
                selected.append(page)
        return sorted(selected), sorted(p for _, p, _ in chosen)

    def page_mode(self, index):
        require(type(index) is int and 0 <= index < self.page_count, f'invalid page index {index}')
        return self.u32(self.page_offset + index * 104 + 56)

    def pages(self, indices):
        """Decode selected Reference pages together, before any position analysis."""
        references = [i for i in indices if self.page_mode(i) == 3]
        if not references:
            for index in indices:
                yield index, self.page(index)
            return
        require(self.cooker is not None and self.asset is not None,
                'Reference compression requires --cooker <MetallicMeshletCook>')
        # The decoder must be chosen explicitly by the caller. No executable
        # name is taken from the asset or an earlier measurement report.
        with tempfile.TemporaryDirectory(dir=self.work) as scratch:
            path = Path(scratch) / 'Reference.bin'
            request = ''.join(f'{i}\n' for i in references).encode('ascii')
            process = subprocess.run([str(self.cooker.resolve()), '--decode-reference-pages',
                                      str(self.asset.resolve()), str(path)], input=request,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            require(process.returncode == 0,
                    f"Reference decoder failed ({process.returncode}): {process.stderr.decode(errors='replace')}")
            with path.open('rb') as decoded:
                yield from self.decoded_pages(indices, references, decoded)

    def decoded_pages(self, indices, references, stream):
        require(stream.read(12) == struct.pack('<8sI', b'POS8REF1', len(references)),
                'invalid Reference response header or page count')
        for index in indices:
            if self.page_mode(index) == 3:
                size = self.u64(self.page_offset + index * 104 + 16)
                require(112 <= size <= min(self.max_page_bytes, 0xffffffff), 'invalid decoded page size')
                require(stream.read(8) == struct.pack('<II', index, size),
                        f'unexpected Reference record for page {index}')
                yield index, self.page(index, stream.read(size))
            else:
                yield index, self.page(index)
        require(not stream.read(1), 'trailing Reference response data')

    def page(self, index, decoded=None):
        mode = self.page_mode(index)
        offset = self.page_offset + 104 * index
        start, stored, raw = struct.unpack_from('<QQQ', self.data, offset)
        require((mode == 0 and stored == raw and decoded is None) or (mode == 3 and decoded is not None),
                f'page {index} must be a raw v4 payload or a decoded Reference page')
        require(start % 16 == 0 and self.u64(self.payload_offsets + index * 8) == start
                and stored >= 112 and 112 <= raw <= self.max_page_bytes, f'page {index} offset or byte size mismatch')
        check_range(start, stored, 1, len(self.data), f'page {index}', 216)
        self.check_metadata_overlap(start, start + stored, f'page {index}')
        h = struct.unpack_from('<28I', self.data, start)
        primitive, lod, group, clusters, vertices, indices, material, attributes = struct.unpack_from(
            '<8I', self.data, offset + 24)
        require(h[:2] == (0x4d535047, 4) and h[12:16] == (stored, raw, attributes, mode),
                f'page {index} has an incompatible header')
        discarded = None
        if mode == 3:
            require(stored >= 144 and struct.unpack_from('<II', self.data, start + 112) == (0x5246534d, 1),
                    f'page {index} has an incompatible Reference envelope')
            discarded = self.u32(start + 136)
            require(discarded <= 23, f'page {index} has invalid Reference position precision')
            h = h[:12] + (raw, raw, attributes, 0) + h[16:]
            require(len(decoded) == raw and struct.unpack_from('<28I', decoded) == h,
                    f'page {index} decoded header or length mismatch')
            data = decoded
        else:
            data = self.data[start:start+stored]
        require(h[2:9] == (clusters, vertices, indices, primitive, material, lod, group)
                and primitive in self.references and group < self.group_count,
                f'page {index} and directory disagree')
        require(clusters and vertices and indices and indices % 3 == 0 and h[20] in (2, 4)
                and attributes & 1, f'page {index} has invalid position or topology data')
        stride = 12 if h[20] == 4 else 16
        require(self.u32(offset + 60) == (1 if stride == 12 else 0),
                f'page {index} flags disagree with the disk position format')
        require(struct.unpack_from('<4I', self.data, self.group_offset + 44 * group)
                == (primitive, index, lod, clusters), f'page {index} group mismatch')
        first_page, page_count = struct.unpack_from('<II', self.data, self.primitive_offset + 84 * primitive + 16)
        require(first_page <= index < first_page + page_count, f'page {index} outside its primitive')
        require(h[9] % 16 == h[10] % 16 == h[11] % 4 == 0, f'page {index} misaligned sections')
        check_range(h[9], clusters, 96, raw, 'clusters', 112)
        check_range(h[10], vertices, stride, raw, 'positions', h[9] + clusters * 96)
        check_range(h[11], indices, 1, raw, 'indices', h[10] + vertices * stride)
        # v4 raw disk sections are distinct. Device-only attributes are
        # invalid here even when the position and index arrays fit.
        require(not attributes & ~31, f'page {index} has unknown attributes')
        require(not attributes & 8 or h[19] == clusters, f'page {index} material count mismatch')
        spans = [(h[9], h[9] + clusters * 96), (h[10], h[10] + vertices * stride),
                 (h[11], h[11] + indices)]
        for flag, addr, fmt, expected, elements, size, name in (
                (2, h[16], h[21], 2, vertices, 16, 'normals'),
                (4, h[17], h[22], 1, vertices, 8, 'texture coordinates'),
                (8, h[18], h[23], 3, h[19], 4, 'materials'),
                (16, h[24], h[25], 2, vertices, 16, 'tangents')):
            if attributes & flag:
                require(fmt == expected and addr % size == 0, f'page {index} invalid {name} format or alignment')
                check_range(addr, elements, size, raw, name, 112)
                spans.append((addr, addr + elements * size))
        spans.sort()
        require(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])),
                f'page {index} has overlapping payload sections')
        records = []
        next_vertex = next_index = 0
        for i in range(clusters):
            record = struct.unpack_from('<8I', data, h[9] + 96 * i)
            vertex, count, first, faces = record[:4]
            require(record[4:] == (primitive, material, lod, group),
                    f'page {index} cluster {i} identity mismatch')
            require(0 < count <= 128 and 0 < faces <= 128, f'invalid cluster {i} on page {index}')
            # The exporter accounts for every position and triangle exactly once.
            require((vertex, first) == (next_vertex, next_index),
                    f'page {index} cluster {i} is not contiguous')
            check_range(vertex, count, 1, vertices, 'cluster positions')
            check_range(first, faces, 3, indices, 'cluster triangles')
            triangle_bytes = data[h[11]+first:h[11]+first+3*faces]
            require(max(triangle_bytes) < count, f'page {index} cluster {i} index out of range')
            for v in range(vertex, vertex+count):
                xyz = struct.unpack_from('<3f', data, h[10] + v * stride)
                require(all(map(math.isfinite, xyz)), f'non-finite position in page {index}')
            records.append((vertex, count, first, faces))
            next_vertex += count
            next_index += 3 * faces
        require((next_vertex, next_index) == (vertices, indices), f'page {index} has unclaimed data')
        return RawPage(data, h, stride, tuple(records), stored, discarded)
