import gzip
import json
import shutil
import tempfile
import time
import warnings
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from learnMSA.align.align_inserts import AlignedInsertions
from learnMSA.align.alignment_metadata import AlignmentMetaData
from learnMSA.backend import get_backend, is_backend_set, set_backend
from learnMSA.config import Configuration
from learnMSA.align.align_hits import HitAlignmentMode, hit_alignment
from learnMSA.model.select import SelectionCriterion, select_model
from learnMSA.model.model import LearnMSAModel
from learnMSA.model.checkpoint import (checkpoint_format, load_model,
                                       save_model)
from learnMSA.util.aligned_dataset import AlignedDataset, SequenceDataset
from learnMSA.util.dataset import Dataset

_NEWLINE_BYTE = ord("\n")


class AlignmentModel():
    """
    Decodes alignments from a number of models, stores them in a memory
    friendly representation and generates table-form (memory unfriendly)
    alignments on demand (batch-wise mode possible).
    """

    data: tuple[SequenceDataset, *tuple[Dataset, ...]]
    """The dataset of sequences."""

    model: LearnMSAModel
    """A learnMSA model instance for decoding and scoring."""

    indices: np.ndarray
    """Array of sequence indices specifying which sequences from data are
    included."""

    gap_symbol: str
    """Character used to denote missing match positions."""

    gap_symbol_insertions: str
    """Character used to denote insertions in other sequences."""

    metadata: dict[int, AlignmentMetaData]
    """Alignment metadata for each model."""

    best_head: int
    """Index of the head that best fits the training data."""

    hit_alignment_mode: HitAlignmentMode
    """Mode for aligning the domain hits."""

    output_seqs: np.ndarray | None
    """Indices into data[0].unfiltered() of the sequences that are written,
    in output order. Each must be decoded itself or have its representative
    decoded. If None, all sequences whose representative is decoded are
    written in input order."""

    class DecodingMode(Enum):
        VITERBI = "viterbi"
        MEA = "mea"

        @staticmethod
        def from_str(label: str) -> 'AlignmentModel.DecodingMode':
            if label.lower() == 'viterbi':
                return AlignmentModel.DecodingMode.VITERBI
            elif label.lower() == 'mea':
                return AlignmentModel.DecodingMode.MEA
            else:
                raise ValueError(f"Unsupported decoding mode: {label}")


    def __init__(
        self,
        data: SequenceDataset | tuple[SequenceDataset, *tuple[Dataset, ...]],
        model: LearnMSAModel,
        indices: np.ndarray|None = None,
        gap_symbol: str = '-',
        gap_symbol_insertions: str = '.',
        best_head: int = -1,
        hit_alignment_mode: HitAlignmentMode = HitAlignmentMode.GREEDY_SCORES,
    ) -> None:
        """
        Args:
            data: The dataset of sequences. Can be a SequenceDataset or a tuple
                of datasets where the first entry is a SequenceDataset.
            model: A learnMSA model instance for decoding and scoring.
            indices: An optional array of sequence indices specifying which
                sequences from data are included in the alignment. If None,
                all sequences are included.
            gap_symbol: Character used to denote missing match positions.
            gap_symbol_insertions: Character used to denote insertions in other
                sequences.
            best_head: Index of the head that best fits the training data.
                Defaults to -1 (no model selected).
            hit_alignment_mode: Mode for aligning the domain hits.
        """
        if isinstance(data, SequenceDataset):
            data = (data,)
        self.data = data
        self.model = model
        if indices is None:
            self.indices = np.arange(data[0].num_seq)
        else:
            self.indices = indices
        self.gap_symbol = gap_symbol
        self.gap_symbol_insertions = gap_symbol_insertions
        self.best_head = best_head
        self.hit_alignment_mode = hit_alignment_mode
        self.metadata = {}
        self.output_seqs = None

    def get_output_alphabet(self, a2m: bool = True) -> np.ndarray:
        """ Returns the output alphabet used for string representation of
            alignments.

        Args:
            a2m (bool): Whether to use the a2m format for strings
                (with lowercase letters for inserted amino acids and dots for
                gaps in insertions).
        """
        # The output alphabet holds the original residues followed by the gap
        # as its last symbol; residues are everything but that trailing gap.
        residues = list(self.data[0].output_alphabet[:-1])
        if a2m:
            output_alphabet = np.array((
                residues +
                [self.gap_symbol] +
                [r.lower() for r in residues] +
                [self.gap_symbol_insertions, "$"]
            ))
        else:
            output_alphabet = np.array((
                residues +
                [self.gap_symbol] +
                residues +
                [self.gap_symbol, "$"]
            ))
        return output_alphabet

    def select_best(self) -> None:
        criterion = SelectionCriterion(
            self.model.context.config.training.model_criterion
        )
        self.best_head = select_model(
            self.model,
            self.data,
            criterion,
            sequence_indices=self.indices,
            verbose=self.model.context.config.input_output.verbose,
        )

    def to_string(
        self,
        model_index: int,
        add_block_sep: bool = True,
        aligned_insertions: AlignedInsertions = AlignedInsertions(),
        a2m: bool = True,
        only_matches: bool = False,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
    ) -> list[str]:
        """ Select one model and decode an alignment that is returned as a
            list of strings.
            Note that this method is not suitable if memory is limited and
            alignment depths and width are large.

        Args:
            model_index: Specifies the model for decoding. Use a suitable
                criterion like loglik to decide for a model.
            add_block_sep: If true, columns containing a special character are
                added to the alignment indicating domain boundaries.
            aligned_insertions: Can be used to override insertion metadata if
                insertions are aligned after the main procedure.
            a2m: Whether to use the a2m format for strings
                (with lowercase letters for inserted amino acids and dots for
                gaps in insertions).
            only_matches: If true, omit all insertions and write only those
                amino acids that are assigned to match states.
            decoding_mode: The mode used for decoding the alignment.
        """
        output_alphabet = self.get_output_alphabet(a2m)
        rows, _ = self._output_rows()
        batch_alignment = self._get_rows_alignment(
            model_index=model_index,
            rows=rows,
            add_block_sep=add_block_sep,
            aligned_insertions=aligned_insertions,
            only_matches=only_matches,
            decoding_mode=decoding_mode,
        )
        alignment_strings = self.batch_to_string(
            batch_alignment, output_alphabet=output_alphabet
        )
        return alignment_strings

    def to_file(
        self,
        filepath: str | Path,
        model_index: int,
        batch_size: int = 10000,
        add_block_sep: bool = False,
        aligned_insertions : AlignedInsertions = AlignedInsertions(),
        format: str = "fasta",
        fasta_line_limit: int = 80,
        only_matches: bool = False,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
        compress: bool = False,
        compress_threshold_mb: float = 0.0,
    ) -> Path:
        """ Select one model and decode an alignment that is written in fasta
            or a2m file format.
            The file is written batch wise. The memory required for this
            operation must be large enough to hold decode and store a single
            batch of aligned sequences but not the whole alignment.
        Args:
            model_index: Specifies the model for decoding. Use a suitable
                criterion like loglik to decide for a model.
            batch_size: Defines how many sequences are decoded into table form
                and written to file at a time.
            add_block_sep: If true, columns containing a special character are
                added to the alignment indicating domain boundaries.
            aligned_insertions: Can be used to override insertion metadata if
                insertions are aligned after the main procedure.
            format: Output format. Important for large data: learnMSA is only
                able to stream fasta files.
                Other formats require a conversion, i.e. the whole alignment is
                stored in memory.
            fasta_line_limit: Maximum number of characters per line in the
                fasta file (only applies to sequences).
            only_matches: If true, omit all insertions and write only those
                amino acids that are assigned to match states.
            decoding_mode: The mode used for decoding the alignment.
            compress: If true, fasta and a2m output is streamed batch-wise
                into a gzip file and ".gz" is appended to filepath unless
                already present. The uncompressed text never touches the
                disk. Ignored for other formats.
            compress_threshold_mb: Only compress if the estimated size of the
                uncompressed output exceeds this many megabytes. 0 always
                compresses.

        Returns:
            The path of the written file.
        """
        filepath = Path(filepath)
        if format == "fasta" or format == "a2m":
            use_gzip = compress and (
                compress_threshold_mb <= 0
                or self.estimate_fasta_size(
                    model_index,
                    add_block_sep=add_block_sep,
                    aligned_insertions=aligned_insertions,
                    fasta_line_limit=fasta_line_limit,
                    only_matches=only_matches,
                    decoding_mode=decoding_mode,
                ) > compress_threshold_mb * 1024 * 1024
            )
            if use_gzip and filepath.suffix != ".gz":
                filepath = filepath.with_name(filepath.name + ".gz")
            # Stream batches to file
            output_alphabet = self.get_output_alphabet(format == "a2m")
            lut = np.array(
                [ord(c) for c in output_alphabet.tolist()], dtype=np.uint8
            )
            rows, seqs = self._output_rows()
            full_data = self.data[0].unfiltered()
            # Use a large write buffer only when the output is large enough to
            # benefit from it. Total residues is a lower bound on output size.
            total_residues = int(np.sum(full_data.seq_lens[seqs]))
            write_buffer = 8 * 1024 * 1024 if total_residues > 1_000_000 else -1
            _GZIP_LEVEL = 6
            if use_gzip:
                # Each batch is compressed as it is written.
                output_file = gzip.open(
                    filepath, "wb", compresslevel=_GZIP_LEVEL
                )
            else:
                output_file = open(filepath, "wb", buffering=write_buffer)
            with output_file:
                n = rows.size
                i = 0
                while i < n:
                    batch_indices = np.arange(i, min(n, i+batch_size))
                    batch_alignment = self._get_rows_alignment(
                        model_index=model_index,
                        rows=rows[batch_indices],
                        add_block_sep=add_block_sep,
                        aligned_insertions=aligned_insertions,
                        only_matches=only_matches,
                        decoding_mode=decoding_mode,
                    )
                    # Render straight to output bytes. Going through numpy's
                    # '<U1' dtype costs 4 bytes per character and two to three
                    # full copies of a (batch_size, alignment_width) buffer.
                    b, W = batch_alignment.shape
                    num_lines = max(
                        1, (W + fasta_line_limit - 1) // fasta_line_limit
                    )
                    total_len = W + num_lines
                    wrapped = np.empty((b, total_len), dtype=np.uint8)
                    if W > 0:
                        chars = lut[batch_alignment]
                        for k in range(num_lines):
                            src_s = k * fasta_line_limit
                            src_e = min(src_s + fasta_line_limit, W)
                            line_len = src_e - src_s
                            dst_s = k * (fasta_line_limit + 1)
                            wrapped[:, dst_s:dst_s + line_len] = \
                                chars[:, src_s:src_e]
                            wrapped[:, dst_s + line_len] = _NEWLINE_BYTE
                        del chars
                    else:
                        wrapped[:, 0] = _NEWLINE_BYTE
                    del batch_alignment
                    # Assemble the whole batch and write it in one call,
                    # avoiding per-string write overhead and the text codec.
                    buf = bytearray()
                    for k, j in enumerate(batch_indices):
                        buf += b">"
                        buf += full_data.get_header(
                            int(seqs[j])
                        ).encode("utf-8")
                        buf += b"\n"
                        buf += wrapped[k].tobytes()
                    output_file.write(buf)
                    i += batch_size
        else:
            # Decode the whole alignment into memory and write the entire
            # thing at once
            msa = self.to_string(
                model_index, add_block_sep, aligned_insertions
            )
            _, seqs = self._output_rows()
            full_ids = self.data[0].unfiltered().seq_ids
            msa = [(full_ids[seqs[i]], msa[i]) for i in range(len(msa))]
            data = AlignedDataset(sequences=msa)
            data.write(filepath, format)
        return filepath

    def estimate_fasta_size(
        self,
        model_index: int,
        add_block_sep: bool = False,
        aligned_insertions: AlignedInsertions = AlignedInsertions(),
        fasta_line_limit: int = 80,
        only_matches: bool = False,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
    ) -> int:
        """ Estimates the size in bytes of the uncompressed fasta/a2m file
            written by to_file with the same arguments, without rendering the
            alignment. The sequence part is exact; header bytes are
            extrapolated from a sample of records for large inputs.
        """
        # Number of records whose headers are measured by estimate_fasta_size.
        _HEADER_SAMPLE_SIZE = 10000
        if not model_index in self.metadata:
            self.build_alignment([model_index], decoding_mode)
        meta_data = self.metadata[model_index]
        width = _alignment_width(
            meta_data,
            aligned_insertions,
            add_block_sep,
            only_matches,
            meta_data.repeat_occupancy_mask(),
            np.maximum(
                meta_data.insertion_lens_total,
                aligned_insertions.ext_insertions,
            ),
            np.maximum(
                meta_data.unannotated_segment_lens_total,
                aligned_insertions.ext_unannotated,
            ),
        )
        _, seqs = self._output_rows()
        full_data = self.data[0].unfiltered()
        n = int(seqs.size)
        if n == 0:
            return 0
        num_lines = max(1, (width + fasta_line_limit - 1) // fasta_line_limit)
        # Headers: ">" + header + "\n" per record.
        if n <= _HEADER_SAMPLE_SIZE:
            sample = np.arange(n)
        else:
            sample = np.linspace(0, n - 1, _HEADER_SAMPLE_SIZE).astype(int)
        sample_bytes = sum(
            len(full_data.get_header(int(seqs[j])).encode("utf-8"))
            + 2
            for j in sample
        )
        header_bytes = round(sample_bytes * n / sample.size)
        return n * (width + num_lines) + header_bytes

    def get_batch_alignment(
        self,
        model_index: int,
        batch_indices: np.ndarray,
        add_block_sep: bool = True,
        aligned_insertions: AlignedInsertions = AlignedInsertions(),
        only_matches: bool = False,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
    ) -> np.ndarray:
        """ Returns a dense matrix representing a subset of sequences
            as specified by batch_indices with respect to the alignment of all
            sequences (i.e. the sub alignment can contain gap-only columns and
            stacking all batches yields a complete alignment).
        Args:
            model_index: Specifies the model for decoding. Use a suitable
                criterion like loglik to decide for a model.
            batch_indices: Sequence indices / indices of alignment rows.
            add_block_sep: If true, columns containing a special character are
                added to the alignment indicating domain boundaries.
            aligned_insertions: Can be used to override insertion metadata if
                insertions are aligned after the main procedure.
            only_matches: If true, omit all insertions and write only those
                amino acids that are assigned to match states.
            decoding_mode: The mode used for decoding the alignment.
        """
        if not model_index in self.metadata:
            self.build_alignment([model_index], decoding_mode)
        meta_data = self.metadata[model_index]

        # Gather the sequences for the batch as integer render tokens (original
        # residues preserved). uint8 suffices: render tokens are < 32.
        b = batch_indices.size
        output_len= len(self.data[0].output_alphabet)
        term_val = output_len- 1  # gap token (last of the render alphabet)
        sequences = np.full((b, self.data[0].max_len), term_val, dtype=np.uint8)
        for i, j in enumerate(batch_indices):
            idx = int(self.indices[j])
            l = self.data[0].seq_lens[idx]
            sequences[i, :l] = self.data[0].get_encoded_seq(
                idx, remap=False
            ).argmax(axis=-1)

        # Cache expensive metadata properties (each triggers _flat_virt_rep_and_row).
        _ins_lens_total = meta_data.insertion_lens_total          # (num_repeats, M-1)
        _uns_lens_total = meta_data.unannotated_segment_lens_total  # (num_repeats-1,)

        # Pre-apply aligned_insertions extensions so that per-repeat indexing
        # is safe regardless of whether ext_insertions is a scalar or a
        # (num_repeats, M-1) array (broadcasting would give the wrong shape
        # if done after slicing by rep_i).
        _ins_lens_total_ext = np.maximum(
            _ins_lens_total, aligned_insertions.ext_insertions
        )  # (num_repeats, M-1)
        _uns_lens_total_ext = np.maximum(
            _uns_lens_total, aligned_insertions.ext_unannotated
        )  # (num_repeats-1,)

        # Pre-compute which match-state columns are non-empty across all rows.
        is_non_empty_all = meta_data.repeat_occupancy_mask()  # (num_repeats, num_match)

        # compute total alignment width so we can pre-allocate the   #
        # output array and write each block directly into it
        sep_val = 2 * output_len # separator token value
        num_repeats = meta_data.num_repeats
        total_width = _alignment_width(
            meta_data,
            aligned_insertions,
            add_block_sep,
            only_matches,
            is_non_empty_all,
            _ins_lens_total_ext,
            _uns_lens_total_ext,
        )

        out = np.full((b, total_width), term_val, dtype=np.uint8)
        # Mark separator columns immediately so we don't have to scatter them later.
        if add_block_sep and not only_matches:
            out[:, :] = term_val  # already done; separators written below
        col = 0  # current write cursor

        # ------ Left flank ------ #
        if not only_matches:
            lf_maxlen = int(max(
                meta_data.left_flank_len_total,
                aligned_insertions.ext_left_flank
            ))
            if lf_maxlen > 0:
                out[:, col:col + lf_maxlen] = self.get_insertion_block(
                    sequences,
                    meta_data.left_flank_len_for(batch_indices),
                    lf_maxlen,
                    meta_data.left_flank_start_for(batch_indices),
                    output_len,
                    adjust_to_right=True,
                    custom_columns=aligned_insertions.left_flank(batch_indices)
                )
            col += lf_maxlen
            if add_block_sep:
                out[:, col] = sep_val
                col += 1

        for rep_i in range(num_repeats):
            dh_batch, il_batch, is_batch, _, _ = meta_data.get_repeat_data(
                rep_i, batch_indices
            )

            # One domain hit
            ab = self.get_alignment_block(
                sequences=sequences,
                consensus=dh_batch,
                ins_len=il_batch,
                ins_len_total=_ins_lens_total_ext[rep_i],
                ins_start=is_batch,
                output_len=output_len,
                is_non_empty=is_non_empty_all[rep_i],
                custom_columns_fn=lambda c, r=rep_i: (
                    aligned_insertions.insertion(batch_indices, r, c)
                ),
                only_matches=only_matches
            )
            w = ab.shape[1]
            out[:, col:col + w] = ab
            col += w

            if add_block_sep:
                out[:, col] = sep_val
                col += 1

            # Unannotated segment (if there are more repeats to come)
            if rep_i < num_repeats - 1 and not only_matches:
                uns_l, uns_s = meta_data.get_unannotated_data(rep_i, batch_indices)
                uns_maxlen = int(_uns_lens_total_ext[rep_i])
                if uns_maxlen > 0:
                    out[:, col:col + uns_maxlen] = self.get_insertion_block(
                        sequences,
                        uns_l,
                        uns_maxlen,
                        uns_s,
                        output_len,
                        custom_columns=aligned_insertions.unannotated_segment(
                            batch_indices, rep_i
                        )
                    )
                col += uns_maxlen
                if add_block_sep:
                    out[:, col] = sep_val
                    col += 1

        # ------ Right flank ------ #
        if not only_matches:
            rf_maxlen = int(max(
                meta_data.right_flank_len_total,
                aligned_insertions.ext_right_flank
            ))
            if rf_maxlen > 0:
                out[:, col:col + rf_maxlen] = self.get_insertion_block(
                    sequences,
                    meta_data.right_flank_len_for(batch_indices),
                    rf_maxlen,
                    meta_data.right_flank_start_for(batch_indices),
                    output_len,
                    custom_columns=aligned_insertions.right_flank(batch_indices)
                )
            col += rf_maxlen

        return out

    def _output_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """ Rows of the alignment and sequences of the output.

        Duplicates hidden in data[0] (see Dataset.filter_duplicates) are
        output with the row of their representative.

        Returns:
            rows: Alignment row (index into indices) of each output sequence.
            seqs: Index of each output sequence in data[0].unfiltered().
                Without hidden duplicates, these are the indices.
        """
        redundancy = self.data[0].redundancy
        trivial = redundancy is None or redundancy.is_trivial
        if self.output_seqs is None:
            if trivial:
                return np.arange(self.indices.size), np.asarray(self.indices)
            seqs = np.arange(redundancy.num_full)
        else:
            seqs = np.asarray(self.output_seqs)
        reps = seqs if trivial else redundancy.rep_index[seqs]
        row_of = np.full(self.data[0].num_seq, -1, dtype=np.int64)
        row_of[self.indices] = np.arange(self.indices.size)
        rows = row_of[reps]
        if self.output_seqs is None:
            seqs = seqs[rows >= 0]
            rows = rows[rows >= 0]
        elif np.any(rows < 0):
            raise ValueError("Some output sequences were not decoded.")
        return rows, seqs

    def _get_rows_alignment(
        self, model_index: int, rows: np.ndarray, **kwargs
    ) -> np.ndarray:
        """ Like get_batch_alignment, but rows may repeat and be unsorted.
        """
        unique_rows, inverse = np.unique(rows, return_inverse=True)
        alignment = self.get_batch_alignment(
            model_index=model_index, batch_indices=unique_rows, **kwargs
        )
        if np.array_equal(unique_rows, rows):
            return alignment
        return alignment[inverse]

    def batch_to_string(
        self, batch_alignment: np.ndarray, output_alphabet: np.ndarray
    ) -> list[str]:
        """ Converts a dense matrix into string format.
        """
        chars = output_alphabet[batch_alignment]  # (n, L) dtype '<U1'
        # View each row as a single string (requires C-contiguous, fixed-width chars)
        n, L = chars.shape
        return np.ascontiguousarray(chars).view(f'U{L}').reshape(n).tolist()

    def get_batch_states(
        self,
        model_index: int,
        batch_indices: np.ndarray,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
    ) -> np.ndarray:
        """ Returns the decoded state sequences of a subset of sequences as
            specified by batch_indices.

        Args:
            model_index: Specifies the model for decoding.
            batch_indices: Sequence indices / indices of alignment rows.
            decoding_mode: The mode used for decoding the alignment.

        Returns:
            A matrix of shape (len(batch_indices), max_len) with model state
            ids (see :func:`get_state_tokens`). Positions beyond the end of
            a sequence are -1.
        """
        if not model_index in self.metadata:
            self.build_alignment([model_index], decoding_mode)
        meta_data = self.metadata[model_index]
        L = meta_data.num_match

        b = batch_indices.size
        seq_lens = self.data[0].seq_lens[self.indices[batch_indices]]
        states = np.full((b, self.data[0].max_len), -1, dtype=np.int32)
        rows = np.arange(b)

        _scatter_segments(
            states, rows,
            meta_data.left_flank_start_for(batch_indices),
            meta_data.left_flank_len_for(batch_indices),
            np.full(b, 2*L-1),
        )
        for rep_i in range(meta_data.num_repeats):
            dh, il, is_, _, _ = meta_data.get_repeat_data(
                rep_i, batch_indices
            )
            r, k = np.nonzero(dh != -1)
            states[r, dh[r, k]] = k
            r, c = np.nonzero(il > 0)
            _scatter_segments(states, r, is_[r, c], il[r, c], L + c)
            if rep_i < meta_data.num_repeats - 1:
                uns_l, uns_s = meta_data.get_unannotated_data(
                    rep_i, batch_indices
                )
                _scatter_segments(
                    states, rows, uns_s, uns_l, np.full(b, 2*L)
                )
        _scatter_segments(
            states, rows,
            meta_data.right_flank_start_for(batch_indices),
            meta_data.right_flank_len_for(batch_indices),
            np.full(b, 2*L+1),
        )

        in_seq = np.arange(states.shape[1])[None, :] < seq_lens[:, None]
        assert np.all(states[in_seq] != -1), \
            "Some residues were not assigned a decoded state."
        return states

    def get_state_tokens(self, model_index: int) -> np.ndarray:
        """ Returns the string representation of all emitting states indexed
            by state id. For a model of length L, the tokens are
            ``M1..ML`` (match states, ids 0..L-1), ``I1..I{L-1}`` (insertion
            between Mk and Mk+1, ids L..2L-2), ``L`` (left flank, 2L-1),
            ``U`` (unannotated segment between hits, 2L) and ``R`` (right
            flank, 2L+1).
        """
        L = self.model.context.model_lengths[model_index]
        return _state_tokens(L)

    def states_to_string(
        self,
        model_index: int,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
    ) -> list[str]:
        """ Decodes the state sequences of all sequences and returns them as
            a list of strings with one space-separated token per residue.
            See :func:`get_state_tokens` for the token format.
        """
        rows, _ = self._output_rows()
        return self._states_to_strings(model_index, rows, decoding_mode)

    def states_to_file(
        self,
        filepath: str | Path,
        model_index: int,
        batch_size: int = 10000,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
    ) -> None:
        """ Writes the decoded state sequences in fasta format. Each record
            holds one space-separated state token per residue on a single
            line (no gaps). See :func:`get_state_tokens` for the token
            format and :func:`read_state_file` for a parser.

        Args:
            filepath: Path of the output file.
            model_index: Specifies the model for decoding.
            batch_size: Defines how many sequences are decoded and written to
                file at a time.
            decoding_mode: The mode used for decoding the alignment.
        """
        rows, seqs = self._output_rows()
        full_data = self.data[0].unfiltered()
        with open(filepath, "wb") as output_file:
            n = rows.size
            for i in range(0, n, batch_size):
                batch_indices = np.arange(i, min(n, i+batch_size))
                strings = self._states_to_strings(
                    model_index, rows[batch_indices], decoding_mode
                )
                buf = bytearray()
                for j, s in zip(batch_indices, strings):
                    buf += b">"
                    buf += full_data.get_header(
                        int(seqs[j])
                    ).encode("utf-8")
                    buf += b"\n"
                    buf += s.encode("ascii")
                    buf += b"\n"
                output_file.write(buf)

    def posterior_to_file(
        self,
        filepath: str | Path,
        model_index: int,
        decoding_mode: DecodingMode = DecodingMode.VITERBI,
        full: bool = False,
        batch_size: int = 10000,
    ) -> None:
        """ Decodes the sequences and writes state posterior probabilities to
            a file, either only the posterior of the decoded state (fasta-like,
            4 decimal probabilities space-separated) or full (all state
            posterior probabilities as numpy array of shape
            ``(total residues, 2L+2)``, written by memmap; slice it per
            sequence with the sequence lengths, e.g.
            ``np.load(path, mmap_mode="r")``). A ``.npy`` filepath without
            ``full`` writes the posteriors of the decoded states as a float32
            array of shape ``(total residues,)``, records in the order of
            :meth:`states_to_file`.

        Args:
            filepath: Path of the output file.
            model_index: Specifies the model for decoding.
            decoding_mode: The mode used for decoding the alignment.
            full: Write full posterior vectors instead of the posterior of
                the decoded state.
            batch_size: Number of records formatted at a time (text only).
        """
        # Row-flat posteriors in the order of self.indices
        flat = self.build_alignment(
            [model_index], decoding_mode, "full" if full else "decoded"
        )
        assert flat is not None
        row_offsets = self._row_residue_offsets()
        rows, seqs = self._output_rows()

        def record(o: int) -> np.ndarray:
            """Posteriors of output record o (duplicates share a row)."""
            r = rows[o]
            return flat[row_offsets[r]:row_offsets[r+1]]

        if full or str(filepath).endswith(".npy"):
            out_lens = np.diff(row_offsets)[rows]
            total = int(out_lens.sum())
            values = np.lib.format.open_memmap(
                filepath, mode="w+", dtype=np.float32,
                shape=(total,) + flat.shape[1:],
            )
            offset = 0
            for o in range(rows.size):
                v = record(o)
                values[offset:offset+len(v)] = v
                offset += len(v)
            values.flush()
            del values
            return

        # Format via a lookup table, much faster than per-value f-strings
        table = np.array([f"{v/10000:.4f}" for v in range(10001)])
        full_data = self.data[0].unfiltered()
        with open(filepath, "wb") as output_file:
            n = rows.size
            for i in range(0, n, batch_size):
                buf = bytearray()
                for o in range(i, min(n, i+batch_size)):
                    v = record(o)
                    q = np.rint(np.clip(v, 0, 1) * 10000).astype(np.int64)
                    buf += b">"
                    buf += full_data.get_header(int(seqs[o])).encode("utf-8")
                    buf += b"\n"
                    buf += " ".join(table[q]).encode("ascii")
                    buf += b"\n"
                output_file.write(buf)

    def _states_to_strings(
        self,
        model_index: int,
        rows: np.ndarray,
        decoding_mode: DecodingMode,
    ) -> list[str]:
        # Rows may repeat (duplicates); decode each row once
        unique_rows, inverse = np.unique(rows, return_inverse=True)
        states = self.get_batch_states(
            model_index, unique_rows, decoding_mode
        )
        tokens = self.get_state_tokens(model_index)
        seq_lens = self.data[0].seq_lens[self.indices[unique_rows]]
        strings = [
            " ".join(tokens[row[:l]]) for row, l in zip(states, seq_lens)
        ]
        return [strings[k] for k in inverse]

    def write_scores(self, filepath: Path, model: int) -> None:
        """ Writes per-sequence scores (loglik, bitscore) to a
            tsv file sorted by the bitscore ``loglik(S) - log P(S; nullmodel)``.
        Args:
            filepath: Path of the output file.
            model: The model for which scores are written.
        """

        # Disable ancestral probabilities as they are specific for the
        # training sequences and will not apply to target sequences
        _anc_probs = self.model.context.config.tree.use_anc_probs
        self.model.context.config.tree.use_anc_probs = False

        # Compute the likelihood and bitscores for all sequences
        loglik = self.model.estimate_loglik(
            self.data, self.data[0].num_seq, reduce=False, models=[model]
        )[:,0]
        # Compute the bitscore
        A = self.model.phmm_layer.transition_matrix()
        assert self.model.phmm_layer.profile_emitter is not None,\
            "Profile emitter is not set. Using no_aa?"
        B = self.model.phmm_layer.emission_matrix("aa")
        L = self.model.lengths[model]
        log_null = self.model.compute_null_model_log_probs(
            self.data[0],
            background_dist=B[model, L],
            transition_prob=A[model, 2*L-1, 2*L-1]
        )
        bitscore = (loglik - log_null) / np.log(2.0)

        # Duplicates hidden in the dataset get the scores of their
        # representative
        seq_ids = self.data[0].seq_ids
        redundancy = self.data[0].redundancy
        if redundancy is not None and not redundancy.is_trivial:
            loglik = loglik[redundancy.rep_index]
            bitscore = bitscore[redundancy.rep_index]
            seq_ids = self.data[0].unfiltered().seq_ids

        # Sort by bitscore in descending order
        sorted_indices = np.argsort(-bitscore)

        # Write to file
        with open(filepath, "w") as scorefile:
            scorefile.write(
                "\t".join(["seq_id", "loglik", "bit_score"]) + "\n"
            )
            for idx in sorted_indices:
                scorefile.write("\t".join([
                    f"{seq_ids[idx]}",
                    f"{loglik[idx]}",
                    f"{bitscore[idx]}"
                ]) + "\n")

        # Restore the original setting for ancestral probabilities
        self.model.context.config.tree.use_anc_probs = _anc_probs

    def save(self, filepath: str | Path, pack: bool = True) -> None:
        """ Writes the underlying models to file.

        Args:
            filepath: Path of the written file.
            pack: If true, the output will be a zip file, otherwise a directory.
        """
        filepath = Path(filepath)
        filepath.mkdir(parents=True, exist_ok=True)
        # Serialize metadata
        d: dict = {
            "gap_symbol" : self.gap_symbol,
            "gap_symbol_insertions" : self.gap_symbol_insertions,
            "best_head" : getattr(self, "best_head", None),
            "backend" : get_backend(),
            "format" : checkpoint_format(),
        }
        with open(filepath / "meta.json", "w") as metafile:
            metafile.write(json.dumps(d, indent=4))
        # Serialize indices
        np.savetxt(filepath / "indices", self.indices, fmt='%i')
        # Save the model
        save_model(self.model, filepath)
        if pack:
            shutil.make_archive(str(filepath), "zip", filepath)
            try:
                shutil.rmtree(filepath)
            except OSError as e:
                print("Error: %s - %s." % (e.filename, e.strerror))

    @classmethod
    def load(
        cls,
        filepath: str | Path,
        data: SequenceDataset | tuple[SequenceDataset, *tuple[Dataset, ...]],
        from_packed: bool = True,
        config: Configuration | None = None,
    ):
        """ Loads an AlignmentModel instance from a file.

        Args:
            filepath: Path of the file to load.
            from_packed: Pass true or false depending on the pack argument used
                with write_models_to_file.
            config: Configuration of the current run. Can inject transient
            settings that changes between runs (like `--compile`).

        Returns:
            An AlignmentModel instance with equivalent behavior as the
            AlignmentModel instance used while saving the model.
        """
        filepath = Path(filepath)
        if from_packed:
            # Unpack into a private directory in the current run's work dir
            unpack_root = None
            if config is not None:
                unpack_root = Path(config.input_output.work_dir)
                unpack_root.mkdir(parents=True, exist_ok=True)
            archive_dir = Path(tempfile.mkdtemp(
                prefix=filepath.name + "_", dir=unpack_root
            ))
            shutil.unpack_archive(str(filepath) + ".zip", archive_dir)
        else:
            archive_dir = filepath

        # Deserialize metadata
        with open(archive_dir / "meta.json") as metafile:
            d = json.load(metafile)

        # Deserialize indices
        indices = np.loadtxt(archive_dir / "indices", dtype=int)

        if from_packed:
            shutil.rmtree(archive_dir, ignore_errors=True)

        # Select the backend the model was saved with before loading it, so
        # that no framework is imported until the choice is settled. Archives
        # written before the backend was recorded are TensorFlow ones.
        saved_backend = d.get("backend", "tensorflow")
        if is_backend_set() and get_backend() != saved_backend:
            raise RuntimeError(
                f"The model at {filepath} was saved with the "
                f"'{saved_backend}' backend, but the '{get_backend()}' backend "
                "is active. Rerun with --backend " + saved_backend + "."
            )
        set_backend(saved_backend)

        # Load the model
        model = load_model(filepath, config)

        am = cls(
            data,
            model,
            indices,
            d["gap_symbol"],
            d["gap_symbol_insertions"],
            d.get("best_head", -1),
        )
        return am


    @classmethod
    def decode_core(cls, model_length, state_seqs_max_lik, indices):
        """
        Decodes consensus columns as a matrix as well as insertion lengths
        and starting positions as auxiliary vectors.

        Args:
            model_length: Number of match states
                (length of the consensus sequence).
            state_seqs_max_lik: A tensor with the most likeli state sequences.
                Shape: (num_seq, L)
            indices: Indices in the sequences where decoding should start.
                Shape: (num_seq)
        Returns:
            consensus_columns: Decoded consensus columns.
                Shape: (num_seq, model_length)
            insertion_lens: Number of amino acids emitted per insertion state.
                Shape: (num_seq, model_length-1)
            insertion_start: Starting position of each insertion in the
                sequences. Shape: (num_seq, model_length-1)
            finished: Boolean vector indicating sequences that are fully
                decoded. Shape: (num_seq)
        """
        n, T = state_seqs_max_lik.shape
        c = model_length
        consensus_columns = -np.ones((n, c), dtype=np.int16)
        insertion_lens    = np.zeros((n, c-1), dtype=np.int16)
        insertion_start   = -np.ones((n, c-1), dtype=np.int16)

        pos    = np.arange(T)
        active = pos[None, :] >= indices[:, None]  # (n, T): positions in scope
        s      = state_seqs_max_lik

        # Locate the terminal state (unannotated or end) for each sequence
        is_unannotated = active & (s == 2*c)
        is_at_end      = active & ((s == 2*c+1) | (s == 2*c+2))
        is_terminal    = is_unannotated | is_at_end
        has_terminal   = np.any(is_terminal, axis=1)                           # (n,)
        end_pos        = np.where(has_terminal, np.argmax(is_terminal, axis=1), T)  # (n,)

        # Only process positions inside the core region [indices[i], end_pos[i])
        in_core   = active & (pos[None, :] < end_pos[:, None])
        is_match  = in_core & (s >= 0)   & (s < c)
        is_insert = in_core & (s >= c)   & (s < 2*c - 1)

        # Consensus columns: record which sequence position fills each match state
        seq_idx_m, pos_idx_m = np.where(is_match)
        consensus_columns[seq_idx_m, s[seq_idx_m, pos_idx_m]] = pos_idx_m.astype(np.int16)

        # Insertion lengths (count per seq × insert-state)
        seq_idx_i, pos_idx_i = np.where(is_insert)
        insert_states = s[seq_idx_i, pos_idx_i] - c
        np.add.at(insertion_lens, (seq_idx_i, insert_states), 1)

        # Insertion starts: minimum position per (seq, insert-state)
        ins_start_tmp = np.full((n, c-1), T, dtype=np.int32)
        np.minimum.at(ins_start_tmp, (seq_idx_i, insert_states), pos_idx_i)
        has_insert = ins_start_tmp < T
        insertion_start[has_insert] = ins_start_tmp[has_insert].astype(np.int16)

        # finished[i] = True when terminal is an end state, not unannotated
        ep_clamped = np.minimum(end_pos, T - 1)
        finished   = has_terminal & is_at_end[np.arange(n), ep_clamped]

        indices[:] = end_pos.astype(indices.dtype)
        return consensus_columns, insertion_lens, insertion_start, finished


    @classmethod
    def decode_flank(cls, state_seqs_max_lik, flank_state_id, indices):
        """
        Decodes flanking insertion states. The decoding is active as long
        as at least one sequence remains in a flank/unannotated state.

        Args:
            state_seqs_max_lik: A tensor with the most likeli state sequences.
                Shape: (num_seq, L)
            flank_state_id: Index of the flanking state.
            indices: Indices in the sequences where decoding should start.
                Shape: (num_seq)

        Returns:
            insertion_lens: Number of amino acids emitted per insertion state.
                Shape: (num_seq, model_length-1)
            insertion_start: Starting position of each insertion in the
                sequences. Shape: (num_seq, model_length-1)
        """
        n, T = state_seqs_max_lik.shape
        insertion_start = np.copy(indices)

        # For each sequence find the first position >= indices[i] that is not
        # the flank state; that is where the flank run ends.
        pos       = np.arange(T)
        active    = pos[None, :] >= indices[:, None]  # (n, T)
        non_flank = active & (state_seqs_max_lik != flank_state_id)
        has_non_flank = np.any(non_flank, axis=1)
        end_pos   = np.where(has_non_flank, np.argmax(non_flank, axis=1), T)

        insertion_lens = (end_pos - indices).astype(np.int16)
        indices[:] = end_pos.astype(indices.dtype)
        return insertion_lens, insertion_start


    @classmethod
    def decode(cls, model_length, state_seqs_max_lik) -> AlignmentMetaData:
        """
        Decodes an implicit alignment (insertion start/length are
        represented as 2 integers) from most likely state sequences.

        Args:
            model_length: Number of match states (length of the consensus
                sequence).
            state_seqs_max_lik: A tensor with the most likeli state sequences.
                Shape: (num_seq, L)

        Returns:
            AlignmentMetaData: Object containing the decoded alignment
                information.
        """
        n = state_seqs_max_lik.shape[0]
        c = model_length #alias for code readability
        indices = np.zeros(n, np.int16) # active positions in the sequence

        left_flank = cls.decode_flank(state_seqs_max_lik, 2*c-1, indices)

        core_blocks = []
        insertion_lens = []
        insertion_starts = []
        unannotated_segments = []
        core_starts = []
        core_ends = []
        finished_blocks = []
        while True:
            core_start = np.copy(indices)
            C, IL, IS, finished = cls.decode_core(
                model_length, state_seqs_max_lik, indices
            )
            core_end = np.copy(indices)
            core_blocks.append(C)
            insertion_lens.append(IL)
            insertion_starts.append(IS)
            core_starts.append(core_start)
            core_ends.append(core_end)
            finished_blocks.append(finished)

            if np.all(finished):
                break

            unannotated_segments.append(
                cls.decode_flank(state_seqs_max_lik, 2*c, indices)
            )

        right_flank = cls.decode_flank(state_seqs_max_lik, 2*c+1, indices)

        # Compute num_repeats_per_row from finished_blocks.
        # finished_blocks[r][j] = True means sequence j finishes after repeat r.
        max_R = len(core_blocks)
        finished_stack = np.stack(finished_blocks, axis=0)  # (max_R, n)
        first_finish = np.argmax(finished_stack, axis=0)    # (n,) 0-based index
        num_repeats_per_row = (first_finish + 1).astype(np.int32)

        # Row offsets into flat arrays
        row_offsets = np.concatenate([[0], np.cumsum(num_repeats_per_row)]).astype(np.int32)
        total_R = int(row_offsets[-1])
        M = core_blocks[0].shape[1] if max_R > 0 else 0

        # Allocate flat arrays
        domain_hit_flat  = np.full((total_R, M), -1, dtype=np.int16)
        domain_loc_flat  = np.full((total_R, 2), -1, dtype=np.int16)
        ins_lens_flat    = np.zeros((total_R, max(0, M - 1)), dtype=np.int16)
        ins_start_flat   = np.full((total_R, max(0, M - 1)), -1, dtype=np.int16)

        for r in range(max_R):
            rows = np.where(num_repeats_per_row > r)[0]
            flat_idx = row_offsets[rows] + r
            domain_hit_flat[flat_idx] = core_blocks[r][rows]
            domain_loc_flat[flat_idx, 0] = core_starts[r][rows]
            domain_loc_flat[flat_idx, 1] = core_ends[r][rows]
            ins_lens_flat[flat_idx]  = insertion_lens[r][rows]
            ins_start_flat[flat_idx] = insertion_starts[r][rows]

        # Flat unannotated segments
        # row j with k repeats has k-1 unannotated segments
        num_uns_per_row = np.maximum(num_repeats_per_row - 1, 0)
        uns_offsets = np.concatenate([[0], np.cumsum(num_uns_per_row)]).astype(np.int32)
        total_U = int(uns_offsets[-1])
        uns_len_flat   = np.zeros(total_U, dtype=np.int16)
        uns_start_flat = np.full(total_U, -1, dtype=np.int16)
        for r, (seg_len, seg_start) in enumerate(unannotated_segments):
            rows = np.where(num_repeats_per_row > r + 1)[0]
            flat_idx = uns_offsets[rows] + r
            uns_len_flat[flat_idx]   = seg_len[rows]
            uns_start_flat[flat_idx] = seg_start[rows]

        return AlignmentMetaData(
            num_rows           = n,
            num_match          = c,
            num_repeats_per_row= num_repeats_per_row,
            domain_hit         = domain_hit_flat,
            domain_loc         = domain_loc_flat,
            insertion_lens     = ins_lens_flat,
            insertion_start    = ins_start_flat,
            left_flank_len     = left_flank[0],
            left_flank_start   = left_flank[1],
            right_flank_len    = right_flank[0],
            right_flank_start  = right_flank[1],
            unannotated_segments_len   = uns_len_flat,
            unannotated_segments_start = uns_start_flat,
        )



    @classmethod
    def get_insertion_block(
        cls,
        sequences,
        lens,
        maxlen,
        starts,
        output_len,
        adjust_to_right=False,
        custom_columns=None
    ):
        """ Constructs one insertion block from an implicitly represented
        alignment.

        Args:
            output_len: Size of the render alphabet (residues + gap). Used as
                the lowercase offset and to locate the gap token.
        Returns:
        """
        n = sequences.shape[0]
        s = output_len
        gap_val = s - 1
        seq_max = sequences.shape[1] - 1

        if custom_columns is None:
            # Fast vectorised path: build the full (n, maxlen) gather in one shot.
            # col_idx shape: (1, maxlen); lens/starts shape: (n, 1) via broadcast.
            col_idx = np.arange(maxlen, dtype=np.int32)[np.newaxis, :]  # (1, maxlen)
            lens2d = np.asarray(lens, dtype=np.int32)[:, np.newaxis]   # (n, 1)
            starts2d = np.asarray(starts, dtype=np.int32)[:, np.newaxis]  # (n, 1)

            if adjust_to_right:
                # Right-align: source index relative to start = col_j - (maxlen - lens[i])
                src_i = col_idx - (maxlen - lens2d)   # (n, maxlen); negative means gap
                valid = src_i >= 0
                src_pos = np.clip(starts2d + src_i, 0, seq_max)
            else:
                valid = col_idx < lens2d              # (n, maxlen)
                src_pos = np.clip(starts2d + col_idx, 0, seq_max)

            row_idx = np.arange(n, dtype=np.int32)[:, np.newaxis]  # (n, 1)
            gathered = sequences[row_idx, src_pos]   # (n, maxlen)
            block = np.where(valid, gathered, gap_val).astype(np.uint8)
            block += s  # lowercase offset
            return block

        # Slow path: custom column mapping (arbitrary scatter targets).
        A = np.arange(n)
        block = np.full((n, maxlen), gap_val, dtype=np.uint8)
        columns = np.stack([np.arange(maxlen)] * n)
        columns[:, :custom_columns.shape[1]] = custom_columns
        count_down_lens = np.copy(lens)
        active = count_down_lens > 0
        i = 0
        while np.any(active):
            aa = sequences[A[active], starts[active] + i]
            block[active, columns[active, i]] = aa
            count_down_lens -= 1
            active = count_down_lens > 0
            i += 1
        block += s  # lowercase offset
        return block


    @classmethod
    def get_alignment_block(
        cls,
        sequences,
        consensus,
        ins_len,
        ins_len_total,
        ins_start,
        output_len,
        is_non_empty=None,
        custom_columns=None,
        only_matches=False,
        custom_columns_fn=None,
    ):
        """
        Constructs one core model hit block from an implicitly represented
        alignment.

        Args:
            output_len: Size of the render alphabet (residues + gap).

        Returns:
             block: Shape (num_seq, block_length)
        """
        n = sequences.shape[0]
        s = output_len
        gap_val = s - 1
        num_match = consensus.shape[1]
        A = np.arange(n)

        # Determine which match columns to keep.
        if is_non_empty is not None:
            keep_match = is_non_empty.astype(bool)  # (num_match,)
        else:
            keep_match = np.ones(num_match, dtype=bool)

        if only_matches:
            # Fast path: no insertions, just gather match positions.
            no_gap = consensus != -1                                  # (n, num_match)
            pos_safe = np.where(no_gap, consensus.astype(np.int32), 0)
            match_vals = np.where(
                no_gap,
                sequences[A[:, np.newaxis], pos_safe],
                gap_val
            ).astype(np.uint8)  # (n, num_match)
            return match_vals[:, keep_match]

        # Full path: match columns interleaved with insertion blocks.
        # Pre-compute cumulative insertion widths to determine column offsets.
        ins_len_total_arr = np.asarray(ins_len_total, dtype=np.int32)  # (num_match-1,)
        cum_ins = np.concatenate([[0], np.cumsum(ins_len_total_arr[:-1])]) if num_match > 1 \
            else np.zeros(0, dtype=np.int32)
        # match column i sits at position i + sum(ins_len_total[:i])
        match_col_offsets = (np.arange(num_match, dtype=np.int32) +
                             np.concatenate([[0], np.cumsum(ins_len_total_arr)]))
        total_width = num_match + int(np.sum(ins_len_total_arr))

        block = np.full((n, total_width), gap_val, dtype=np.uint8)

        # Scatter all match columns at once.
        no_gap = consensus != -1                                      # (n, num_match)
        pos_safe = np.where(no_gap, consensus.astype(np.int32), 0)
        block[:, match_col_offsets] = np.where(
            no_gap,
            sequences[A[:, np.newaxis], pos_safe],
            gap_val
        ).astype(np.uint8)

        # Fill insertion blocks.
        for c in range(num_match - 1):
            ins_l_total = int(ins_len_total_arr[c])
            if ins_l_total == 0:
                continue
            ins_col_start = int(match_col_offsets[c]) + 1
            if custom_columns_fn is not None:
                # One insertion position at a time: holding the columns of
                # every position of a repeat costs (n, total insertion width)
                # int32, hundreds of MB for wide alignments.
                custom_column = custom_columns_fn(c)
            elif custom_columns is None:
                custom_column = None
            else:
                custom_column = custom_columns[c]
            block[:, ins_col_start:ins_col_start + ins_l_total] = cls.get_insertion_block(
                sequences,
                ins_len[:, c],
                ins_l_total,
                ins_start[:, c],
                output_len,
                custom_columns=custom_column
            )

        # Remove globally-empty match columns using boolean indexing.
        # Build a keep mask over all columns (match + insertion).
        col_keep = np.ones(total_width, dtype=bool)
        col_keep[match_col_offsets[~keep_match]] = False
        block = block[:, col_keep]
        return block

    #computes an implicit alignment (without storing gaps)
    #eventually, an alignment with explicit gaps can be written
    #in a memory friendly manner to file
    def build_alignment(
        self,
        models,
        decoding_mode: DecodingMode,
        posterior: str | None = None,
    ) -> np.ndarray | None:
        """ Decodes the sequences with the given model and stores the
            alignment metadata.

        Args:
            posterior: ``"decoded"`` or ``"full"`` to also compute state
                posteriors under the decoding HMM (PyTorch only).

        Returns:
            None, or the posteriors of all residues in the order of
            ``indices`` (sequences concatenated): the posterior of the
            decoded state ``(R,)`` or the full posterior ``(R, 2L+2)``.
        """
        assert len(models) == 1, "Not implemented for multiple models."

        if self.model.context.config.input_output.verbose:
            L = self.model.context.model_lengths[models[0]]
            print(
                f"Building alignment for a model of length {L} " +
                f"with decoding mode {decoding_mode}..."
            )

        is_viterbi = decoding_mode == AlignmentModel.DecodingMode.VITERBI
        if is_viterbi:
            # Full posteriors come from a second pass, see below
            def set_mode() -> None:
                self.model.viterbi_mode(
                    "decoded" if posterior == "decoded" else None
                )
        elif decoding_mode == AlignmentModel.DecodingMode.MEA:
            def set_mode() -> None:
                self.model.mea_mode(posterior)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unsupported decoding mode: {decoding_mode}")

        outputs = self._predict_by_struct_source(
            self.indices, models, set_mode
        ) # (B, T, H)

        # Decoding modes with posteriors return ((states, posteriors), idx)
        posteriors = None
        if outputs and isinstance(outputs[0][0], tuple):
            post_outputs = [(post, idx) for (_, post), idx in outputs]
            outputs = [(states, idx) for (states, _), idx in outputs]
            posteriors = self._ragged_to_flat(post_outputs)

        t = time.time()

        meta_data = self._stack_ragged_outputs(outputs, models)

        if self.hit_alignment_mode == HitAlignmentMode.GREEDY_SCORES:
            # Use occupancy (number of used match states) as hit score.
            occupancy = meta_data.occupancy_matrix()  # (R, N), -1 for empty
            meta_data = hit_alignment(
                meta_data, self.hit_alignment_mode, occupancy
            )
        elif self.hit_alignment_mode == HitAlignmentMode.GREEDY_SINGLE:
            # Find sequences with multiple hits
            n = meta_data.num_rows
            # Indices of rows with multiple hits
            multi_hit_rows = np.arange(n)[meta_data.num_repeats_per_row > 1]
            n_multi = len(multi_hit_rows)

            if n_multi == 0:
                # When no multi-hits were predicted, hit alignment is trivial
                meta_data = hit_alignment(meta_data, HitAlignmentMode.LEFT_ALIGN)
            else:
                if self.model.context.config.input_output.verbose:
                    print(f"Predicted {n_multi} sequences with multi-hits.")

                # Re-run Viterbi for all sequences with more than one hit
                # and a model where multi-hits are forbidden
                self.model.phmm_layer.enable_multi_hits(False)
                # plain decoding without posteriors
                outputs_single = self._predict_by_struct_source(
                    multi_hit_rows, models,
                    self.model.viterbi_mode if is_viterbi
                    else self.model.mea_mode,
                ) # (B, T, H)
                meta_data_single = self._stack_ragged_outputs(
                    outputs_single, models
                )
                
                # Restore original behavior
                self.model.phmm_layer.enable_multi_hits(True)

                assert all(meta_data_single.num_repeats_per_row == 1)

                repeated_single_hit_loc = np.repeat(
                    meta_data_single.domain_loc,
                    meta_data.num_repeats_per_row[multi_hit_rows],
                    axis=0
                )

                # (R, N), True for every hit, including hits that use no
                # match state (MEA can decode those); occupancy_matrix()
                # reports them as empty
                virt_rep, flat_to_row = meta_data._flat_virt_rep_and_row()
                occupancy = np.zeros((meta_data.num_repeats, n), dtype=bool)
                occupancy[virt_rep, flat_to_row] = True
                multi_hit_occupancy = occupancy[:, multi_hit_rows]
                idx = np.arange(meta_data.total_repeats, dtype=np.int32)
                idx_helper = np.full(
                    (meta_data.num_rows, meta_data.num_repeats),
                    -1,
                    dtype=np.int32,
                )
                idx_helper[occupancy.T] = idx
                multi_hit_repeats = idx_helper[multi_hit_rows][multi_hit_occupancy.T]

                multi_hit_loc = meta_data.domain_loc[multi_hit_repeats]

                # Score single-hits implicitly with 1 (their score does not matter)
                interval_similarity = occupancy.astype(np.float32)

                multi_hit_interval_similarity = _interval_jaccard(
                    multi_hit_loc, repeated_single_hit_loc
                )

                mh_rows, mh_virt = np.nonzero(multi_hit_occupancy.T)
                interval_similarity[
                    mh_virt,
                    multi_hit_rows[mh_rows],
                ] = multi_hit_interval_similarity
                interval_similarity[~occupancy] = -1
    
                meta_data = hit_alignment(
                    meta_data,
                    HitAlignmentMode.GREEDY_SCORES,
                    interval_similarity,
                )
        else:
            meta_data = hit_alignment(meta_data, self.hit_alignment_mode)

        self.metadata[models[0]] = meta_data

        if self.model.context.config.input_output.verbose:
            print(
                f"Building alignment took {time.time() - t:.2f} "+
                "seconds."
            )

        if posterior == "full" and is_viterbi:
            # Viterbi has no fused full-posterior mode: second pass under
            # the same (decoding) emitter temperature
            posteriors = self._ragged_to_flat(self._predict_by_struct_source(
                self.indices, models,
                lambda: self.model.posterior_mode(decoding_temperature=True),
            ))

        return posteriors

    def _predict_by_struct_source(
        self,
        indices: np.ndarray,
        models: list[int],
        set_mode: Callable[[], None],
    ) -> list[tuple[Any, np.ndarray]]:
        """ ``model.predict`` with ragged output for the sequences at
            ``indices``, in the decoding mode that ``set_mode`` sets. Each
            sequence is decoded at the structural emitter temperature of
            the source of its structural tokens, computed from a structure
            or predicted (``structure.emitter_temperature``): one pass per
            temperature.

        Returns:
            ``(predictions, idx)`` pairs as ``model.predict`` returns them,
            with ``idx`` the positions in ``indices``.
        """
        layer = self.model.phmm_layer
        emitters = [
            e for e in (layer.struct_emitter, layer.joint_emitter)
            if e is not None
        ]
        outputs = []
        for temperature, positions in self._struct_temperature_groups(
            indices
        ):
            set_mode()
            # The mode sets the default temperature; each group sets its own
            saved = [e.temperature for e in emitters]
            if temperature is not None:
                for emitter in emitters:
                    emitter.temperature = temperature
            try:
                for pred, idx in self.model.predict(
                    self.data, indices=indices[positions], models=models,
                    ragged_output=True,
                ):
                    outputs.append((pred, positions[idx]))
            finally:
                for emitter, t in zip(emitters, saved):
                    emitter.temperature = t
        return outputs

    def _struct_temperature_groups(
        self, indices: np.ndarray
    ) -> list[tuple[float | None, np.ndarray]]:
        """ The positions in ``indices`` of the sequences to decode at each
            structural emitter temperature: one group per source of
            structural tokens present, a single group if all sequences
            share one temperature. Temperature None (the default the
            decoding mode sets) if the sources are unknown.
        """
        positions = np.arange(len(indices))
        st = self.model.context.config.structure
        if not st.use_structure or len(self.data) < 2:
            return [(None, positions)]
        predicted = self.data[1].struct_predicted
        if predicted is None:
            return [(None, positions)]
        predicted = predicted[indices]
        t_structure, t_predicted = st.emitter_temperature
        if t_structure == t_predicted or predicted.all() \
                or not predicted.any():
            # Set even then: the mode's default goes by the input format,
            # e.g. logits for a mix of computed and predicted tokens
            temperature = t_predicted if predicted.all() else t_structure
            return [(temperature, positions)]
        return [
            (t_structure, np.flatnonzero(~predicted)),
            (t_predicted, np.flatnonzero(predicted)),
        ]

    def _row_residue_offsets(self) -> np.ndarray:
        """ Offsets of each row's residues when the sequences in
            ``indices`` are concatenated; shape ``(len(indices) + 1,)``.
        """
        lens = self.data[0].seq_lens[self.indices].astype(np.int64)
        offsets = np.zeros(lens.size + 1, dtype=np.int64)
        np.cumsum(lens, out=offsets[1:])
        return offsets

    def _ragged_to_flat(
        self, outputs: list[tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        """ Concatenates ragged per-bucket posteriors of a single model,
            ``(b, T, 1)`` or ``(b, T, 1, Q+1)``, over the residues of all
            rows in the order of ``indices``. Drops the terminal state of
            full posteriors. Consumes ``outputs``.
        """
        offsets = self._row_residue_offsets()
        flat = None
        while outputs:
            post, idx = outputs.pop(0)
            post = post[:, :, 0]
            if post.ndim == 3:
                post = post[..., :-1]  # drop the terminal state
            if flat is None:
                flat = np.empty(
                    (int(offsets[-1]),) + post.shape[2:], dtype=post.dtype
                )
            for k, r in enumerate(idx):
                flat[offsets[r]:offsets[r+1]] = \
                    post[k, :offsets[r+1]-offsets[r]]
        assert flat is not None, "No posteriors were predicted."
        return flat

    def _stack_ragged_outputs(
        self,
        outputs : list[tuple[np.ndarray, np.ndarray]],
        models : list[int]
    ) -> AlignmentMetaData:
        all_meta_data = []
        all_idx = []
        while len(outputs) > 0:
            seqs, idx = outputs.pop(0)
            model_len = self.model.context.model_lengths[models[0]]
            md = AlignmentModel.decode(model_len, seqs[:,:,0])
            del seqs
            all_meta_data.append(md)
            all_idx.append(idx)
        meta_data = AlignmentMetaData.concat(all_meta_data)
        all_idx = np.concatenate(all_idx)
        meta_data.reorder(all_idx)
        return meta_data

def _alignment_width(
    meta_data: AlignmentMetaData,
    aligned_insertions: AlignedInsertions,
    add_block_sep: bool,
    only_matches: bool,
    is_non_empty_all: np.ndarray,
    ins_lens_total_ext: np.ndarray,
    uns_lens_total_ext: np.ndarray,
) -> int:
    """Number of columns of the alignment rendered by get_batch_alignment."""
    if only_matches:
        # Only match columns remain; count non-empty per repeat.
        return int(np.sum(is_non_empty_all))
    num_repeats = meta_data.num_repeats
    left_flank_len = int(max(
        meta_data.left_flank_len_total,
        aligned_insertions.ext_left_flank
    ))
    right_flank_len = int(max(
        meta_data.right_flank_len_total,
        aligned_insertions.ext_right_flank
    ))
    # For each repeat: match cols + insertion cols (after removing
    # empty match cols).  Separators add one column per block.
    total_width = left_flank_len + right_flank_len
    if add_block_sep:
        # left flank sep + num_repeats seps + unannotated seps
        n_seps = 1 + num_repeats
        if num_repeats > 1:
            n_seps += num_repeats - 1  # unannotated segments
        total_width += n_seps
    for rep_i in range(num_repeats):
        n_match = int(np.sum(is_non_empty_all[rep_i]))
        n_ins = int(np.sum(ins_lens_total_ext[rep_i]))
        total_width += n_match + n_ins
        if rep_i < num_repeats - 1:
            total_width += int(uns_lens_total_ext[rep_i])
    return total_width


def _interval_jaccard(i1: np.ndarray, i2: np.ndarray) -> np.ndarray:
    """ Computes the Jaccard index of two arrays of half-open intervals
    defined by [start, end) positions.

    Args:
        i1: Array of intervals, shape (n, 2), where each row is [start, end).
        i2: Array of intervals, shape (n, 2), where each row is [start, end).

    Returns:
        Array of Jaccard indices, shape (n,).
    """
    overlap_start = np.maximum(i1[:, 0], i2[:, 0])
    overlap_end = np.minimum(i1[:, 1], i2[:, 1])
    intersection = np.maximum(0, overlap_end - overlap_start)
    union = (i1[:, 1] - i1[:, 0]) + (i2[:, 1] - i2[:, 0]) - intersection
    return np.where(union > 0, intersection / union, 0.0)


def _scatter_segments(
    states: np.ndarray,
    rows: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    values: np.ndarray,
) -> None:
    """ Writes values[i] to states[rows[i], starts[i]:starts[i]+lens[i]] for
    all i in one vectorized scatter.
    """
    lens = np.asarray(lens, dtype=np.int64)
    mask = lens > 0
    if not np.any(mask):
        return
    lens = lens[mask]
    offsets = np.arange(np.sum(lens)) - np.repeat(np.cumsum(lens) - lens, lens)
    positions = np.repeat(np.asarray(starts, dtype=np.int64)[mask], lens)
    states[
        np.repeat(np.asarray(rows)[mask], lens), positions + offsets
    ] = np.repeat(np.asarray(values)[mask], lens)


def _state_tokens(model_length: int) -> np.ndarray:
    """ Token of each emitting state indexed by state id. """
    L = model_length
    return np.array(
        [f"M{k}" for k in range(1, L+1)]
        + [f"I{k}" for k in range(1, L)]
        + ["L", "U", "R"],
        dtype=object,
    )


def parse_state_string(s: str, model_length: int) -> np.ndarray:
    """ Parses a string of space-separated state tokens as written by
    :meth:`AlignmentModel.states_to_file` back to model state ids.

    Args:
        s: The state string, e.g. ``"L M1 M2 I2 I2 M3 R"``.
        model_length: Number of match states L of the model.

    Returns:
        An int32 array with one state id per token (``Mk`` -> k-1,
        ``Ik`` -> L+k-1, ``L`` -> 2L-1, ``U`` -> 2L, ``R`` -> 2L+1).
    """
    L = model_length
    tokens = np.array(s.split(), dtype=str)
    ids = np.full(tokens.size, -1, dtype=np.int32)
    if tokens.size == 0:
        return ids
    kind = tokens.astype("U1")
    is_flank = np.char.str_len(tokens) == 1
    ids[is_flank & (kind == "L")] = 2*L-1
    ids[is_flank & (kind == "U")] = 2*L
    ids[is_flank & (kind == "R")] = 2*L+1
    for letter, offset, max_k in (("M", -1, L), ("I", L-1, L-1)):
        mask = (kind == letter) & ~is_flank
        if not np.any(mask):
            continue
        digits = np.char.lstrip(tokens[mask], letter)
        if not np.all(np.char.isdigit(digits)):
            raise ValueError(f"Invalid state token in: {s}")
        k = digits.astype(np.int64)
        if np.any((k < 1) | (k > max_k)):
            raise ValueError(
                f"State index out of range for a model of length {L}: {s}"
            )
        ids[mask] = k + offset
    if np.any(ids == -1):
        bad = tokens[ids == -1][0]
        raise ValueError(f"Invalid state token: {bad}")
    return ids


def read_state_file(
    filepath: str | Path,
    model_length: int | None = None,
) -> tuple[list[str], list[np.ndarray]]:
    """ Reads a file written by :meth:`AlignmentModel.states_to_file`.

    Args:
        filepath: Path of the state file.
        model_length: Number of match states L of the model that decoded the
            states. If None, L is inferred as the largest match index (or
            insertion index + 1) in the file. This underestimates L when the
            last match states are used by no sequence, which shifts the ids
            of all non-match states. Pass the true length when it is known,
            e.g. ``am.model.context.model_lengths[am.best_head]``.

    Returns:
        The fasta headers and, per record, an int32 array of state ids (see
        :func:`parse_state_string`).
    """
    headers: list[str] = []
    records: list[list[str]] = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                headers.append(line[1:])
                records.append([])
            elif line:
                if not records:
                    raise ValueError(
                        f"{filepath} does not start with a fasta header."
                    )
                records[-1].append(line)
    strings = [" ".join(r) for r in records]

    if model_length is None:
        model_length = 1
        for s in strings:
            for t in s.split():
                if t[0] == "M" and len(t) > 1:
                    model_length = max(model_length, int(t[1:]))
                elif t[0] == "I" and len(t) > 1:
                    model_length = max(model_length, int(t[1:]) + 1)

    return headers, [parse_state_string(s, model_length) for s in strings]


def read_posterior_file(
    filepath: str | Path,
) -> tuple[list[str], list[np.ndarray]]:
    """ Reads a text file written by :meth:`AlignmentModel.posterior_to_file`
    (without ``full``; the full output is a plain ``.npy`` file).

    Returns:
        The fasta headers and, per record, a float32 array with the
        posterior probability of the decoded state of each residue.
    """
    headers: list[str] = []
    records: list[list[str]] = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                headers.append(line[1:])
                records.append([])
            elif line:
                if not records:
                    raise ValueError(
                        f"{filepath} does not start with a fasta header."
                    )
                records[-1].append(line)
    return headers, [
        np.array(" ".join(r).split(), dtype=np.float32) for r in records
    ]
