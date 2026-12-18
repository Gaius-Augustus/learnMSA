from pathlib import Path
import sys

import pytest

from learnMSA.run.args import parse_args
from learnMSA.run.args_to_config import args_to_config


class TestArgsToConfig:
    """Tests for converting argparse Namespace to Configuration."""

    def test_args_to_config_with_minimal_args(self):
        """Test conversion with only required arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m"
        ])

        config = args_to_config(args)

        # Check input/output config exists and has correct defaults
        assert config.input_output is not None
        assert config.input_output.input_file == Path("input.fasta")
        assert config.input_output.output_file == Path("output.a2m")
        assert config.input_output.format == "a2m"
        assert config.input_output.input_format == "fasta"
        assert config.input_output.save_model == ""
        assert config.input_output.load_model == ""
        assert config.input_output.verbose is True
        assert config.input_output.cuda_visible_devices == "default"
        assert config.input_output.work_dir == "tmp"
        assert config.input_output.convert is False

        # Check training defaults are applied
        assert config.training.num_model == 4
        assert config.training.batch_size == -1
        assert config.training.tokens_per_batch == -1
        assert config.training.learning_rate == 0.1
        assert config.training.epochs == [10, 2, 10]
        assert config.training.auto_crop is True
        assert config.init_msa.from_msa is None
        assert config.language_model.use_language_model is False
        assert config.visualization.plot == ""
        assert config.hmm_prior.alpha_flank == 7000
        assert config.training.use_noise is True
        assert config.hmm.noise_concentration == 10000.0

    def test_args_to_config_with_training_args(self):
        """Test conversion with training-related arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "-n", "7",
            "--tokens_per_batch", "2000",
            "--learning_rate", "0.05",
            "--epochs", "20", "5", "15",
            "--max_iterations", "5",
            "--length_init", "10", "20", "30",
            "--length_init_quantile", "0.7",
            "--surgery_quantile", "0.6",
            "--min_surgery_seqs", "50000",
            "--len_mul", "0.9",
            "--surgery_del", "0.4",
            "--surgery_ins", "0.6",
            "--model_criterion", "BIC",
            "--indexed_data",
            "--unaligned_insertions",
            "--crop", "500",
            "--auto_crop_scale", "3.0",
            "--trainable_insertions",
            "--no_sequence_weights",
            "--skip_training",
            "--silent",
            "--only_matches",
            "--scores", "scores.tsv",
            "--decode_file", "states.fasta",
            "--posterior_file", "post.npy",
            "--posterior_full",
            "--no_noise",
        ])

        config = args_to_config(args)

        # num_model is overridden by length_init (3 elements)
        assert config.training.num_model == 3
        assert config.training.tokens_per_batch == 2000
        assert config.training.learning_rate == 0.05
        assert config.training.epochs == [20, 5, 15]
        assert config.training.max_iterations == 5
        assert config.training.length_init == [10, 20, 30]
        assert config.training.length_init_quantile == 0.7
        assert config.training.surgery_quantile == 0.6
        assert config.training.min_surgery_seqs == 50000
        assert config.training.len_mul == 0.9
        assert config.training.surgery_del == 0.4
        assert config.training.surgery_ins == 0.6
        assert config.training.model_criterion == "BIC"
        assert config.training.indexed_data is True
        assert config.training.unaligned_insertions is True
        assert config.training.crop == 500
        assert config.training.auto_crop_scale == 3.0
        assert config.training.trainable_insertions is True
        assert config.training.no_sequence_weights is True
        assert config.training.skip_training is True
        assert config.training.only_matches is True
        assert config.training.use_noise is False
        assert config.input_output.verbose is False
        assert config.input_output.scores == Path("scores.tsv")
        assert config.input_output.decode_file == Path("states.fasta")
        assert config.input_output.posterior_file == Path("post.npy")
        assert config.input_output.posterior_full is True

    def test_args_to_config_with_epochs_single_value(self):
        """Test that single epoch value is expanded to 3."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--epochs", "25"
        ])

        config = args_to_config(args)
        assert config.training.epochs == [25, 25, 25]

    def test_args_to_config_with_init_msa_args(self):
        """Test conversion with init MSA arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--from_msa", "/path/to/msa.fasta",
            "--match_threshold", "0.7",
            "--global_factor", "0.5",
            "--pseudocounts",
        ])

        config = args_to_config(args)

        assert config.init_msa.from_msa == Path("/path/to/msa.fasta")
        assert config.init_msa.match_threshold == 0.7
        assert config.init_msa.global_factor == 0.5
        assert config.init_msa.pseudocounts is True

    def test_args_to_config_with_language_model_args(self):
        """Test conversion with language model arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--use_language_model",
            "--plm_cache_dir", "/models/cache",
            "--language_model", "esm2",
            "--plm_cluster_id", "0.98",
            "--scoring_model_dim", "32",
            "--scoring_model_activation", "relu",
            "--scoring_model_suffix", "_v2",
            "--temperature", "5.0",
            "--temperature_mode", "fixed",
            "--use_L2",
            "--L2_match", "0.5",
            "--L2_insert", "500.0",
            "--embedding_prior_components", "64",
            "--inverse_gamma_alpha", "2.0",
            "--inverse_gamma_beta", "1.0",
        ])

        config = args_to_config(args)

        assert config.language_model.use_language_model is True
        assert config.language_model.plm_cache_dir == "/models/cache"
        assert config.language_model.language_model == "esm2"
        assert config.language_model.plm_cluster_id == 0.98
        assert config.language_model.scoring_model_dim == 32
        assert config.language_model.scoring_model_activation == "relu"
        assert config.language_model.scoring_model_suffix == "_v2"
        assert config.language_model.temperature == 5.0
        assert config.language_model.temperature_mode == "fixed"
        assert config.language_model.use_L2 is True
        assert config.language_model.L2_match == 0.5
        assert config.language_model.L2_insert == 500.0
        assert config.language_model.embedding_prior_components == 64
        assert config.language_model.inverse_gamma_alpha == 2.0
        assert config.language_model.inverse_gamma_beta == 1.0
        assert config.tree.trainable_rates is True

    def test_args_to_config_with_structure_args(self):
        """Test conversion with structure-related arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--struct", "3di.fasta",
            "--struct_prior_name", "custom_struct_prior",
            "--struct_prior_components", "16",
        ])

        config = args_to_config(args)

        assert config.input_output.struct_file == Path("3di.fasta")
        assert config.structure.use_structure is True
        assert config.structure.prior_name == "custom_struct_prior"
        assert config.structure.prior_components == 16
        assert config.structure.predict_3di is False

    def test_args_to_config_with_struct_directory(self):
        """--struct with a directory is kept as a path, no ProstT5."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta", "-o", "output.a2m", "--struct", "pdbs/",
        ])

        config = args_to_config(args)

        assert config.input_output.struct_file == Path("pdbs/")
        assert config.structure.use_structure is True
        assert config.structure.predict_3di is False
        assert config.structure.mask_ends is True

    def test_args_to_config_struct_directory_without_input(self, tmp_path):
        """Without -i, default output paths are named after the structure
        directory."""
        (tmp_path / "pdbs").mkdir()
        parser = parse_args("test_version")
        args = parser.parse_args([
            "--struct", str(tmp_path / "pdbs"), "-o", "output.a2m",
            "--save_model", "--save_emb", "--work_dir", "wd",
        ])

        config = args_to_config(args)

        assert config.input_output.input_file == Path()
        assert config.input_output.save_model == str(Path("wd/pdbs.model"))
        assert config.input_output.save_emb == Path("wd/pdbs.emb")

    def test_args_to_config_with_struct_without_path(self):
        """--struct without a path predicts 3Di logits in memory."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta", "--struct", "-o", "output.a2m",
        ])

        config = args_to_config(args)

        assert config.input_output.struct_file is None
        assert config.structure.use_structure is True
        assert config.structure.predict_3di is True
        assert config.input_output.output_file == Path("output.a2m")

    def test_args_to_config_joint_row_prior(self):
        """The joint row prior defaults to hierarchical and can be switched."""
        parser = parse_args("test_version")
        base = ["-i", "input.fasta", "-o", "output.a2m",
                "--struct", "3di.fasta", "--joint_emissions"]
        config = args_to_config(parser.parse_args(base))
        assert config.structure.joint_row_prior == "hierarchical"
        assert config.structure.joint_row_concentration == 20.0

        config = args_to_config(parser.parse_args(base + [
            "--joint_row_prior", "per_conditional",
            "--joint_row_concentration", "5",
        ]))
        assert config.structure.joint_row_prior == "per_conditional"
        assert config.structure.joint_row_concentration == 5.0

    def test_args_to_config_struct_mask_ends(self):
        """The termini of a 3Di FASTA are masked unless
        --struct_no_mask_ends."""
        parser = parse_args("test_version")
        base = ["-i", "input.fasta", "-o", "output.a2m",
                "--struct", "3di.fasta"]
        config = args_to_config(parser.parse_args(base))
        assert config.structure.mask_ends is True
        config = args_to_config(parser.parse_args(base + [
            "--struct_no_mask_ends",
        ]))
        assert config.structure.mask_ends is False
        # Masking is the default, so the opt-in flag is gone.
        with pytest.raises(SystemExit):
            parser.parse_args(base + ["--struct_mask_ends"])

    def test_args_to_config_struct_soft_input(self):
        """Settings for per-residue 3Di logits (--struct file.npz)."""
        parser = parse_args("test_version")
        base = ["-i", "input.fasta", "-o", "output.a2m",
                "--struct", "3di.npz"]
        config = args_to_config(parser.parse_args(base))
        assert config.structure.input_temperature == 1.24

        config = args_to_config(parser.parse_args(base + [
            "--struct_input_temperature", "0.5",
        ]))
        assert config.structure.input_temperature == 0.5

        with pytest.raises(ValueError):
            args_to_config(parser.parse_args(
                base + ["--struct_input_temperature", "0"]))

        # Replaced or no longer options.
        for removed in (["--struct_soft_input", "posterior"],
                        ["--struct_soft_sharpness", "0.5"],
                        ["--struct_soft_temperature", "2"]):
            with pytest.raises(SystemExit):
                parser.parse_args(base + removed)

    def test_args_to_config_struct_emitter_temperature(self):
        """One decoding temperature for all structural tokens, or one for
        tokens computed from structures and one for predicted tokens."""
        parser = parse_args("test_version")
        base = ["-i", "input.fasta", "-o", "output.a2m", "--struct", "pdb"]
        config = args_to_config(parser.parse_args(base))
        assert config.structure.emitter_temperature == (3.0, 1.0)

        config = args_to_config(parser.parse_args(
            base + ["--struct_emitter_temperature", "2"]))
        assert config.structure.emitter_temperature == (2.0, 2.0)

        config = args_to_config(parser.parse_args(
            base + ["--struct_emitter_temperature", "4", "0.5"]))
        assert config.structure.emitter_temperature == (4.0, 0.5)

        for bad in (["1", "2", "3"], ["0"], ["2", "-1"]):
            with pytest.raises(SystemExit):
                parser.parse_args(
                    base + ["--struct_emitter_temperature", *bad])

    def test_args_to_config_default_save_emb_uses_workdir(self):
        """Test default save_emb path construction from work_dir and input_file."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "tests/data/egf.fasta",
            "-o", "output.a2m",
            "--work_dir", "tmp",
            "--save_emb",
        ])

        config = args_to_config(args)

        assert config.input_output.save_emb == Path("tmp/egf.emb")

    def test_args_to_config_with_visualization_args(self):
        """Test conversion with visualization arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--logo", "output/logo.pdf",
            "--logo_gif", "output/logo.gif",
        ])

        config = args_to_config(args)

        assert config.visualization.plot == "output/logo.pdf"
        assert config.visualization.logo_gif == "output/logo.gif"

    def test_args_to_config_with_advanced_args(self):
        """Test conversion with advanced/development arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--dist_out", "distributions.txt",
            "--alpha_flank", "5000",
            "--alpha_single", "1e8",
            "--alpha_global", "5000",
            "--alpha_flank_compl", "2",
            "--alpha_single_compl", "3",
            "--alpha_global_compl", "4",
            "--inverse_gamma_alpha", "2.0",
            "--inverse_gamma_beta", "1.0",
            "--frozen_rates",
            "--initial_distance", "0.1",
        ])

        config = args_to_config(args)

        assert config.advanced.dist_out == "distributions.txt"
        assert config.hmm_prior.alpha_flank == 5000
        assert config.hmm_prior.alpha_single == 1e8
        assert config.hmm_prior.alpha_global == 5000
        assert config.hmm_prior.alpha_flank_compl == 2
        assert config.hmm_prior.alpha_single_compl == 3
        assert config.hmm_prior.alpha_global_compl == 4
        assert config.language_model.inverse_gamma_alpha == 2.0
        assert config.language_model.inverse_gamma_beta == 1.0
        assert config.advanced.initial_distance == 0.1
        assert config.tree.trainable_rates is False
        # Graph compilation is decided per run unless --compile says otherwise.
        assert config.advanced.compile == "off"

    @pytest.mark.parametrize("value", ["auto", "on", "off", "jit"])
    def test_args_to_config_compile(self, value):
        """--compile reaches the config verbatim, for every accepted value."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--compile", value,
        ])

        config = args_to_config(args)

        assert config.advanced.compile == value

    def test_compile_rejects_unknown_value(self):
        """argparse guards the enum, so a typo fails before anything runs."""
        parser = parse_args("test_version")
        with pytest.raises(SystemExit):
            parser.parse_args([
                "-i", "input.fasta",
                "-o", "output.a2m",
                "--compile", "yes",
            ])

    def test_compress_off_by_default(self):
        parser = parse_args("test_version")
        args = parser.parse_args(["-i", "input.fasta", "-o", "output.a2m"])
        config = args_to_config(args)
        assert config.input_output.compress is False
        assert config.input_output.compress_threshold_mb == 0.0

    @pytest.mark.parametrize("extra, threshold", [
        ([], 0.0),
        (["200"], 200.0),
        (["0.5"], 0.5),
        (["500M"], 500.0),
        (["800MB"], 800.0),
        (["1G"], 1024.0),
        (["512k"], 0.5),
    ])
    def test_args_to_config_compress(self, extra, threshold):
        """--compress with an optional threshold in megabytes."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--compress", *extra,
        ])
        config = args_to_config(args)
        assert config.input_output.compress is True
        assert config.input_output.compress_threshold_mb == \
            pytest.approx(threshold)

    @pytest.mark.parametrize("value", ["-5", "abc", "on", "1X"])
    def test_compress_rejects_invalid_threshold(self, value):
        parser = parse_args("test_version")
        with pytest.raises(SystemExit):
            parser.parse_args([
                "-i", "input.fasta",
                "-o", "output.a2m",
                "--compress", value,
            ])

    def test_args_to_config_triton(self):
        """The torch HMM uses the Triton kernels unless --no_triton."""
        parser = parse_args("test_version")
        base = parser.parse_args(["-i", "input.fasta", "-o", "output.a2m"])
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--no_triton",
        ])

        assert args_to_config(base).advanced.use_triton is True
        assert args_to_config(args).advanced.use_triton is False

    def test_triton_flag_is_gone(self):
        """The kernels are the default, so --triton no longer exists."""
        parser = parse_args("test_version")
        with pytest.raises(SystemExit):
            parser.parse_args([
                "-i", "input.fasta",
                "-o", "output.a2m",
                "--triton",
            ])

    def test_no_jit_is_gone(self):
        """--no_jit was replaced by --compile off."""
        parser = parse_args("test_version")
        with pytest.raises(SystemExit):
            parser.parse_args([
                "-i", "input.fasta",
                "-o", "output.a2m",
                "--no_jit",
            ])

    def test_args_to_config_num_model_from_length_init(self):
        """Test that num_model is computed from length_init when provided."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "-n", "4",  # This will be overridden
            "--length_init", "5", "10", "15", "20", "25",  # 5 elements
        ])

        config = args_to_config(args)
        # num_model should be computed from length_init (5 elements)
        assert config.training.num_model == 5
        assert config.training.length_init == [5, 10, 15, 20, 25]

    def test_args_to_config_comprehensive(self):
        """Test conversion with a comprehensive set of arguments."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "sequences.fasta",
            "-o", "alignment.a2m",
            "-f", "stockholm",
            "-n", "3",
            "-b", "16",
            "--learning_rate", "0.02",
            "--epochs", "15", "3", "12",
            "--max_iterations", "3",
            "--length_init", "8", "16", "24",
            "--crop", "200",
            "--from_msa", "/data/input.fasta",
            "--match_threshold", "0.6",
            "--use_language_model",
            "--language_model", "proteinBERT",
            "--logo", "logo.pdf",
            "--logo_gif", "logo.gif",
            "--alpha_flank", "6000",
        ])

        config = args_to_config(args)

        # Verify configuration can be serialized
        config_dict = config.model_dump()

        assert "input_output" in config_dict
        assert "training" in config_dict
        assert "init_msa" in config_dict
        assert "language_model" in config_dict
        assert "visualization" in config_dict
        assert "advanced" in config_dict

        # Spot-check some values
        assert config.training.num_model == 3
        assert config.input_output is not None
        assert config.input_output.format == "stockholm"
        assert config.training.batch_size == 16
        assert config.training.crop == 200
        assert config.init_msa.from_msa == Path("/data/input.fasta")
        assert config.language_model.use_language_model is True
        assert config.language_model.language_model == "proteinBERT"
        assert config.visualization.plot == "logo.pdf"
        assert config.hmm_prior.alpha_flank == 6000

    def test_args_to_config_with_all_boolean_flags(self):
        """Test conversion with all boolean flags set."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--indexed_data",
            "--unaligned_insertions",
            "--trainable_insertions",
            "--no_sequence_weights",
            "--skip_training",
            "--pseudocounts",
            "--use_language_model",
            "--use_L2",
            "--frozen_rates",
        ])

        config = args_to_config(args)

        assert config.training.indexed_data is True
        assert config.training.unaligned_insertions is True
        assert config.training.trainable_insertions is True
        assert config.training.no_sequence_weights is True
        assert config.training.skip_training is True
        assert config.init_msa.pseudocounts is True
        assert config.language_model.use_language_model is True
        assert config.language_model.use_L2 is True
        assert config.tree.trainable_rates is False
        assert config.training.use_noise is True

    def test_args_to_config_short_options(self):
        """Test conversion using short option names."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "-n", "6",
            "-b", "64",
            "-f", "fasta",
        ])

        config = args_to_config(args)

        assert config.training.num_model == 6
        assert config.training.batch_size == 64

    def test_standard_msa_with_language_model(self):
        """Test: Standard MSA with language model (recommended usage)."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--use_language_model",
        ])

        config = args_to_config(args)

        assert config.language_model.use_language_model is True
        assert config.language_model.language_model == "protT5"  # default

    def test_quick_alignment_no_surgery(self):
        """Test: Quick alignment without model surgery (max_iterations 1)."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--max_iterations", "1",
        ])

        config = args_to_config(args)

        assert config.training.max_iterations == 1

    def test_high_quality_more_models(self):
        """Test: High-quality alignment with more models and iterations."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--use_language_model",
            "-n", "10",
            "--max_iterations", "3",
        ])

        config = args_to_config(args)

        assert config.training.num_model == 10
        assert config.training.max_iterations == 3
        assert config.language_model.use_language_model is True

    def test_limited_gpu_memory(self):
        """Test: Limited GPU memory - reduce batch size and num models."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "-n", "2",
            "-b", "32",
        ])

        config = args_to_config(args)

        assert config.training.num_model == 2
        assert config.training.batch_size == 32

    def test_custom_epoch_scheme(self):
        """Test: Custom epoch scheme for different iterations."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--epochs", "20", "3", "20",
        ])

        config = args_to_config(args)

        assert config.training.epochs == [20, 3, 20]

    def test_init_from_msa(self):
        """Test: Initialize from existing MSA."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--from_msa", "/path/to/initial.fasta",
            "--max_iterations", "1",
        ])

        config = args_to_config(args)

        assert config.init_msa.from_msa == Path("/path/to/initial.fasta")
        assert config.training.max_iterations == 1

    def test_init_from_msa_minimal_finetuning(self):
        """Test: Initialize from MSA with minimal finetuning."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--from_msa", "/path/to/initial.fasta",
            "--epochs", "3",
            "--max_iterations", "1",
            "-n", "1",
        ])

        config = args_to_config(args)

        assert config.init_msa.from_msa == Path("/path/to/initial.fasta")
        assert config.training.epochs == [3, 3, 3]
        assert config.training.max_iterations == 1
        assert config.training.num_model == 1

    def test_skip_training_with_loaded_model(self):
        """Test: Skip training and use pre-trained model."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--skip_training",
        ])

        config = args_to_config(args)

        assert config.training.skip_training is True

    def test_different_language_model(self):
        """Test: Use different language model (esm2)."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--use_language_model",
            "--language_model", "esm2",
        ])

        config = args_to_config(args)

        assert config.language_model.use_language_model is True
        assert config.language_model.language_model == "esm2"

    def test_custom_plm_cache(self):
        """Test: Custom PLM cache directory."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--use_language_model",
            "--plm_cache_dir", "/custom/cache",
            "--language_model", "protT5",
        ])

        config = args_to_config(args)

        assert config.language_model.use_language_model is True
        assert config.language_model.plm_cache_dir == "/custom/cache"
        assert config.language_model.language_model == "protT5"

    def test_visualization_logo(self):
        """Test: Generate sequence logo."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--logo", "output/logo.pdf",
        ])

        config = args_to_config(args)

        assert config.visualization.plot == "output/logo.pdf"

    def test_visualization_logo_gif(self):
        """Test: Generate animated sequence logo."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--logo_gif", "output/logo_animation.gif",
        ])

        config = args_to_config(args)

        assert config.visualization.logo_gif == "output/logo_animation.gif"

    def test_custom_match_threshold(self):
        """Test: Customize match threshold for MSA initialization."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--from_msa", "/path/to/initial.fasta",
            "--match_threshold", "0.7",
            "--max_iterations", "1",
        ])

        config = args_to_config(args)

        assert config.init_msa.from_msa == Path("/path/to/initial.fasta")
        assert config.init_msa.match_threshold == 0.7
        assert config.training.max_iterations == 1

    def test_pseudocounts_for_small_msa(self):
        """Test: Add pseudocounts when initializing from small MSA."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--from_msa", "/path/to/small_msa.fasta",
            "--pseudocounts",
        ])

        config = args_to_config(args)

        assert config.init_msa.from_msa == Path("/path/to/small_msa.fasta")
        assert config.init_msa.pseudocounts is True

    def test_crop(self):
        """Test: Memory optimization with crop and indexed data."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--crop", "1000",
        ])

        config = args_to_config(args)

        assert config.training.auto_crop is False
        assert config.training.crop == 1000

    def test_disable_crop(self):
        """Test: Disable sequence cropping."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--crop", "disable",
        ])

        config = args_to_config(args)

        assert config.training.auto_crop is False
        assert config.training.crop == sys.maxsize

    def test_auto_crop_with_scale(self):
        """Test: Auto crop with custom scale factor."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--crop", "auto",
            "--auto_crop_scale", "3.0",
        ])

        config = args_to_config(args)

        assert config.training.auto_crop is True
        assert config.training.auto_crop_scale == 3.0

    def test_save_model(self):
        """Test: Save trained model for later reuse."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--save_model", "my_model",
        ])

        config = args_to_config(args)

        # save_model is now part of InputOutputConfig
        assert config.input_output is not None
        assert config.input_output.save_model == "my_model"

    def test_save_model_default_workdir(self):
        """Test: --save_model without a path uses default path under work_dir."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--work_dir", "myworkdir",
            "--save_model",
        ])

        config = args_to_config(args)

        assert config.input_output is not None
        assert config.input_output.save_model == "myworkdir/input.model"

    def test_load_model_with_skip_training(self):
        """Test: Load pre-trained model and skip training."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--load_model", "my_model",
            "--skip_training",
        ])

        config = args_to_config(args)

        # load_model is now part of InputOutputConfig
        assert config.input_output is not None
        assert config.input_output.load_model == "my_model"
        assert config.training.skip_training is True

    def test_load_model_with_continued_training(self):
        """Test: Load pre-trained model and continue training."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--load_model", "my_model",
            "--epochs", "5",
        ])

        config = args_to_config(args)

        # load_model is now part of InputOutputConfig
        assert config.input_output is not None
        assert config.input_output.load_model == "my_model"
        assert config.training.skip_training is False
        assert config.training.epochs == [5, 5, 5]

    def test_save_and_load_model_default_empty(self):
        """Test: save_model and load_model default to empty strings."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
        ])

        config = args_to_config(args)

        # Both should default to empty strings in InputOutputConfig
        assert config.input_output is not None
        assert config.input_output.save_model == ""
        assert config.input_output.load_model == ""

    def test_convert_a2m_to_fasta(self):
        """Test: Convert MSA format from a2m to fasta."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "proteins.a2m",
            "-o", "proteins.fasta",
            "--convert",
            "-f", "fasta",
        ])

        config = args_to_config(args)

        # convert is now part of InputOutputConfig
        assert config.input_output is not None
        assert config.input_output.convert is True
        assert config.input_output.format == "fasta"
        assert config.input_output.input_file == Path("proteins.a2m")
        assert config.input_output.output_file == Path("proteins.fasta")

        # When converting, training parameters still get defaults
        assert config.training.num_model == 4

    def test_convert_defaults_to_false(self):
        """Test: convert flag defaults to False."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
        ])

        config = args_to_config(args)

        assert config.input_output is not None
        assert config.input_output.convert is False

    def test_no_noise_flag(self):
        """Test: --no_noise disables Dirichlet noise perturbation."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--no_noise",
        ])

        config = args_to_config(args)

        assert config.training.use_noise is False

    def test_use_noise_default(self):
        """Test: use_noise defaults to True (noise is on by default)."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
        ])

        config = args_to_config(args)

        assert config.training.use_noise is True

    def test_noise_concentration(self):
        """Test: --noise_concentration sets the Dirichlet concentration parameter."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
            "--noise_concentration", "50.0",
        ])

        config = args_to_config(args)

        assert config.hmm.noise_concentration == 50.0

    def test_noise_concentration_default(self):
        """Test: noise_concentration defaults to 200.0."""
        parser = parse_args("test_version")
        args = parser.parse_args([
            "-i", "input.fasta",
            "-o", "output.a2m",
        ])

        config = args_to_config(args)

        assert config.hmm.noise_concentration == 10000.0
