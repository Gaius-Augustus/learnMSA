import os
import sys

import time
from contextlib import ExitStack
from pathlib import Path

import learnMSA.backend as backend
import learnMSA.run.util as util
from learnMSA import Configuration
from learnMSA.backend import set_backend
from learnMSA.run.args_to_config import args_to_config
from learnMSA.run.help import handle_help_command
from learnMSA.run.args import parse_args

# Framework-specific environment (log levels, allocator, the triton guard)
# is set in learnMSA.run.util.setup_devices, once the backend is known.


def run_main() -> None:
    # Get version and parse arguments
    version = util.get_version()
    if handle_help_command():
        return
    default_config = Configuration()
    parser = parse_args(version, default_config)
    args = parser.parse_args()

    # Build configuration: CLI args first, then overlay --config file if given
    config = args_to_config(args, default_config)
    if args.config:
        config = util.merge_config_file(args.config, config, parser)

    # Resolve input file (may use --from_msa when -i is omitted)
    util.resolve_input_file(config, parser)

    # Validate that output_file is provided when required
    util.validate_output_file_requirements(config, parser)

    # Print brief description of the tool
    if config.input_output.verbose and parser.description:
        print(parser.description.split("\n")[0])

    # Create working directory if it does not exist
    work_dir = Path(config.input_output.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # When converting files, do not run the full program, but just convert
    if config.input_output.convert:
        convert_file(config)
        return

    # Select the compute backend before anything imports a framework
    if config.advanced.backend != "auto":
        set_backend(config.advanced.backend)

    # Set up devices (CPU/GPU)
    util.setup_devices(
        config.input_output.cuda_visible_devices,
        config.input_output.verbose,
        config.advanced.one_dnn_opts,
    )
    # Memory budget of the adaptive batch sizes when no GPU is used.
    util.set_cpu_memory(args.cpu_memory)

    # --backend may be "auto", so this can only be checked once setup_devices
    # has resolved which framework is actually in use.
    if config.advanced.compile == "jit" and \
            backend.get_backend() == "pytorch":
        parser.error(
            "--compile jit selects TensorFlow's XLA JIT and is not available "
            "under the pytorch backend. Use --compile on for torch.compile."
        )
    if config.input_output.posterior_file != Path() and \
            backend.get_backend() != "pytorch":
        parser.error(
            "--posterior_file is only available under the pytorch backend."
        )

    from learnMSA.align.align import align
    from learnMSA.align.alignment_model import AlignmentModel
    from learnMSA.align.align_inserts import make_aligned_insertions
    from learnMSA.util import SequenceDataset

    with ExitStack() as stack:
        ## Load the amino acid dataset (mandatory)
        data = stack.enter_context(
            SequenceDataset(
                config.input_output.input_file,
                config.input_output.input_format,
                indexed=config.training.indexed_data,
                model_uo=config.hmm.model_uo,
            )
        )
        # rule out issues with the seq file early on
        # allow single seq fastas when computing scores (no MSA)
        data.validate_dataset(
            single_seq_ok = config.input_output.scores != Path()
        )
        datasets = (data, )

        # Language models (ProstT5, ProtT5, ...) only embed representatives
        # of identical or near-identical sequences
        compute_emb = (
            (config.language_model.use_language_model
                or config.language_model.only_embeddings)
            and config.input_output.emb_file is None
        )
        if config.structure.predict_3di or compute_emb:
            reuse = util.find_plm_representatives(config, data)
        else:
            reuse = None

        ## Load a structural dataset (optional)
        struct_data = util.load_struct_data(config, data, stack, reuse)

        if config.structure.use_structure:
            assert struct_data is not None,\
                "Structural data is required but not provided."
            datasets += (struct_data, )

        ## Load embeddings dataset (optional)
        emb_data = util.load_emb_data(config, data, stack)

        # Compute embeddings if required and not provided as a file
        if (config.language_model.use_language_model
                or config.language_model.only_embeddings):
            if emb_data is None:
                from learnMSA.protein_language_models.compute_embeddings \
                    import compute_embeddings

                # Compute the embeddings if not provided as a file
                assert reuse is not None
                emb_data = util.embed_representatives(
                    data, reuse,
                    lambda reps: compute_embeddings(
                        reps,
                        config.language_model,
                        verbose=config.input_output.verbose,
                    ),
                )

                # Save the computed embeddings if a save path is provided
                if (config.input_output.save_emb
                        and config.input_output.save_emb != Path()):
                    emb_data.write(config.input_output.save_emb)
                    if config.input_output.verbose:
                        print(
                            f"Saved computed embeddings to " +
                            f"{config.input_output.save_emb}"
                        )
                    if config.language_model.only_embeddings:
                        if config.input_output.verbose:
                            print(
                                "Found --save-emb argument but not "
                                "--use-language-model. Exiting now without "
                                "running the full alignment."
                            )
                        return

            datasets += (emb_data, )

        # Run a training to align the sequences
        am = align(datasets, config) # type:ignore

        if config.input_output.save_model:
            am.save(config.input_output.save_model)

        decoding_mode = AlignmentModel.DecodingMode.from_str(
            config.training.decoding_mode
        )

        if config.input_output.posterior_file != Path():
            # Decodes and computes the posteriors in one pass; this also
            # builds the alignment metadata used by the outputs below.
            Path(config.input_output.posterior_file).parent.mkdir(
                parents=True, exist_ok=True
            )
            am.posterior_to_file(
                config.input_output.posterior_file,
                am.best_head,
                decoding_mode=decoding_mode,
                full=config.input_output.posterior_full,
            )
            if config.input_output.verbose:
                print(
                    "Wrote posteriors to",
                    config.input_output.posterior_file,
                )
        elif config.input_output.output_file != Path() \
                or config.input_output.decode_file != Path():
            # build the alignment (predict state sequences, create metadata)
            am.build_alignment([am.best_head], decoding_mode=decoding_mode)

        if config.input_output.output_file != Path():

            Path(config.input_output.output_file).parent.mkdir(
                parents=True, exist_ok=True
            )

            # Free datasets that are not the amino acid dataset to save memory.
            if config.input_output.scores == Path():
                for aux in am.data[1:]:
                    if isinstance(aux, SequenceDataset):
                        aux.release_records()

            # measure time of the file generation
            t = time.time()
            if config.input_output.verbose:
                print("Generating output file...")

            assert am.best_head != -1,\
                "Best head was not selected. This should not happen."

            if config.input_output.compress and config.input_output.verbose \
                    and config.input_output.format not in ("fasta", "a2m"):
                print(
                    "Warning: --compress only applies to fasta and a2m "
                    f"output. Writing an uncompressed "
                    f"{config.input_output.format} file."
                )

            if config.training.unaligned_insertions\
                    or config.training.only_matches:
                # Don't align insertions when requested or when only matches need to
                # be written to the output file
                written_file = am.to_file(
                    config.input_output.output_file,
                    am.best_head,
                    format=config.input_output.format,
                    only_matches=config.training.only_matches,
                    decoding_mode=decoding_mode,
                    compress=config.input_output.compress,
                    compress_threshold_mb=\
                        config.input_output.compress_threshold_mb,
                    add_block_sep=config.input_output.add_block_separator_to_msa,
                )
            else:
                aligned_insertions = make_aligned_insertions(
                    am,
                    am.best_head,
                    decoding_mode=decoding_mode,
                    method=config.advanced.insertion_aligner,
                    threads=config.advanced.aligner_threads,
                    verbose=config.input_output.verbose,
                )
                written_file = am.to_file(
                    config.input_output.output_file,
                    am.best_head,
                    aligned_insertions=aligned_insertions,
                    format=config.input_output.format,
                    decoding_mode=decoding_mode,
                    compress=config.input_output.compress,
                    compress_threshold_mb=\
                        config.input_output.compress_threshold_mb,
                    add_block_sep=config.input_output.add_block_separator_to_msa,
                )

            if config.input_output.verbose:
                print(f"Generating output took {time.time()-t:.4f} seconds.")
                print("Wrote file", written_file)

        if config.input_output.decode_file != Path():
            Path(config.input_output.decode_file).parent.mkdir(
                parents=True, exist_ok=True
            )
            am.states_to_file(
                config.input_output.decode_file,
                am.best_head,
                decoding_mode=decoding_mode,
            )
            if config.input_output.verbose:
                print(
                    "Wrote decoded states to",
                    config.input_output.decode_file,
                )

        if config.input_output.scores != Path():
            am.write_scores(
                Path(config.input_output.scores), am.best_head
            )
            if config.input_output.verbose:
                print(f"Wrote scores to {config.input_output.scores}")

        if config.visualization.plot:
            from learnMSA.util.visualize import plot_phmm

            if config.visualization.plot_head == -1:
                head = am.best_head # type: ignore
            else:
                head = config.visualization.plot_head
            fig = plot_phmm(am.model.phmm_layer, head)
            fig.savefig(config.visualization.plot, bbox_inches="tight") # type: ignore
            if config.input_output.verbose:
                print(f"Saved HMM plot to {config.visualization.plot}")

        if config.advanced.dist_out:
            raise NotImplementedError(
                "Distribution output is not implemented in this version."
            )


def convert_file(config : Configuration) -> None:
    from ..util.sequence_dataset import SequenceDataset

    if config.input_output.format == "a2m":
        raise ValueError("Cannot convert to a2m format.")

    with SequenceDataset(
        config.input_output.input_file, config.input_output.input_format
    ) as data:
        data.write(
            config.input_output.output_file,
            config.input_output.format,
            standardize_sequences=config.input_output.format == "fasta",
        )
    if config.input_output.verbose:
        print(
            f"Converted {config.input_output.input_file} to "\
            f"{config.input_output.output_file} in format "\
            f"{config.input_output.format}."
        )

if __name__ == '__main__':
    run_main()
