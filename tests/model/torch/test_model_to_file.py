"""Round-trips a PyTorch learnMSA model through a checkpoint file.

The counterpart of ``tests/model/tf/test_model_to_file.py``. A ``.pt``
checkpoint has to carry enough to rebuild the module -- the state dict alone
does not say what shape of model the tensors belong to -- so this checks that
the reloaded model has the same parameters *and* computes the same thing.
"""

import numpy as np
import pytest
import torch
from hidten.torch.triton import step_launch

import tests.hmm.ref as ref
from learnMSA.align.alignment_model import AlignmentModel
from learnMSA.config import Configuration, TrainingConfig, TreeConfig
from learnMSA.config.hmm import PHMMPriorConfig
from learnMSA.model.checkpoint import checkpoint_format
from learnMSA.model.context import LearnMSAContext
from learnMSA.model.torch.checkpoint import (SUFFIX, load_model,
                                             save_model)
from learnMSA.model.torch.model import TorchLearnMSAModel
from learnMSA.util.sequence_dataset import SequenceDataset


@pytest.fixture
def model() -> TorchLearnMSAModel:
    hmm_config = ref.config.model_copy(deep=True)
    hmm_config.use_prior_for_emission_init = False
    config = Configuration(
        training=TrainingConfig(length_init=[4, 3]),
        tree=TreeConfig(use_anc_probs=False),
        hmm=hmm_config,
        hmm_prior=PHMMPriorConfig(use_amino_acid_prior=False),
    )
    context = LearnMSAContext(
        config=config,
        num_seq=10,
        sequence_weights=np.arange(10, dtype=float),
    )
    model = TorchLearnMSAModel(context)
    model.build()
    model.compile()
    return model


@pytest.fixture
def data() -> SequenceDataset:
    return SequenceDataset(
        sequences=[(str(i), "ABA") for i in range(6)], alphabet="AB"
    )


def test_checkpoint_format_is_pt() -> None:
    assert checkpoint_format("pytorch") == "pt"


def test_round_trip_preserves_predictions(
    model: TorchLearnMSAModel, data: SequenceDataset, tmp_path
) -> None:
    model.loglik_mode()
    before = model.predict(data)

    path = tmp_path / "model"
    save_model(model, path)
    assert (tmp_path / ("model" + SUFFIX)).exists()

    loaded = load_model(path)
    loaded.loglik_mode()
    after = loaded.predict(data)

    np.testing.assert_allclose(after, before, rtol=1e-6, atol=1e-6)


def test_round_trip_preserves_weights(
    model: TorchLearnMSAModel, data: SequenceDataset, tmp_path
) -> None:
    # Train first, so the parameters differ from their initial values and a
    # checkpoint that silently reinitialised them would be caught.
    model.fit(data, batch_size=3, epochs=1, steps_per_epoch=2)

    path = tmp_path / "model"
    save_model(model, path)
    loaded = load_model(path)

    original = model.phmm_layer.get_weights()
    restored = loaded.phmm_layer.get_weights()
    assert len(original) == len(restored)
    for a, b in zip(original, restored):
        np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-6)


def test_round_trip_preserves_context(
    model: TorchLearnMSAModel, tmp_path
) -> None:
    path = tmp_path / "model"
    save_model(model, path)
    loaded = load_model(path)

    assert list(loaded.context.model_lengths) == list(
        model.context.model_lengths
    )
    assert loaded.context.config.hmm.alphabet == \
        model.context.config.hmm.alphabet


@pytest.fixture
def restore_triton_thresholds():
    """A model built with ``use_triton`` sets hidten's process-wide
    step-launch thresholds; put them back for the other tests."""
    saved = (step_launch.AUTO_MIN_Q, step_launch.AUTO_MIN_Q_UNALIGNED)
    yield
    step_launch.set_auto_min_q(*saved)


def test_runtime_settings_come_from_the_current_run(
    model: TorchLearnMSAModel, tmp_path, restore_triton_thresholds
) -> None:
    """``--compile`` and ``--no_triton`` say how *this* run executes, so the
    values a checkpoint was trained with must not carry over."""
    model.context.config.advanced.use_triton = False
    model.context.config.advanced.compile = "off"
    path = tmp_path / "model"
    save_model(model, path)

    # Without a run config, the checkpoint's own settings stand.
    kept = load_model(path)
    assert kept.context.config.advanced.use_triton is False
    assert kept.context.config.advanced.compile == "off"
    assert kept.phmm_layer.use_triton is False

    run_config = model.context.config.model_copy(deep=True)
    run_config.advanced.use_triton = True
    run_config.advanced.compile = "on"
    loaded = load_model(path, run_config)

    assert loaded.context.config.advanced.use_triton is True
    assert loaded.context.config.advanced.compile == "on"
    assert loaded.phmm_layer.use_triton == "auto"
    # The rest of the checkpoint's configuration is untouched.
    assert list(loaded.context.model_lengths) == list(
        model.context.model_lengths
    )


@pytest.mark.parametrize("input_format", ["tokens", "logits"])
def test_decoding_temperature_comes_from_the_current_run(
    input_format: str, tmp_path
) -> None:
    """The structural emitter temperature only changes decoding, so a loaded
    model is decoded with the current run's ``--struct_emitter_temperature``.
    """
    config = Configuration(training=TrainingConfig(length_init=[4, 3]))
    config.structure.use_structure = True
    config.structure.input_format = input_format
    config.structure.input_temperature = 2.0
    model = TorchLearnMSAModel(LearnMSAContext(config=config, num_seq=10))
    model.build()
    path = tmp_path / "model"
    save_model(model, path)
    # Letters are computed from structures, logits are predicted
    source = 1 if input_format == "logits" else 0
    trained_temperature = config.structure.emitter_temperature[source]

    # Without a run config, the checkpoint's own temperature stands.
    kept = load_model(path)
    kept.viterbi_mode()
    assert kept.phmm_layer.struct_emitter.temperature == trained_temperature

    run_config = config.model_copy(deep=True)
    run_config.structure.emitter_temperature = (2.0, 5.0)
    loaded = load_model(path, run_config)
    assert loaded.context.config.structure.emitter_temperature == (2.0, 5.0)
    loaded.viterbi_mode()
    assert loaded.phmm_layer.struct_emitter.temperature == (2.0, 5.0)[source]
    # Likelihoods are still computed at temperature 1.
    loaded.loglik_mode()
    assert loaded.phmm_layer.struct_emitter.temperature == 1

    if input_format == "tokens":
        assert loaded.struct_logit_layer is None
    else:
        # The logit layer and its settings round-trip with the checkpoint.
        layer = loaded.struct_logit_layer
        assert layer.temperature == 2.0
        z = torch.randn((2, 5, 1, 20))
        torch.testing.assert_close(
            layer(z.to(layer.log_prior.device)).cpu(),
            model.struct_logit_layer(
                z.to(model.struct_logit_layer.log_prior.device)).cpu(),
        )


def test_loading_writes_only_into_the_current_work_dir(tmp_path) -> None:
    """A saved model may belong to another run, so loading must not write
    next to it; scratch files go to the current run's work dir and are
    removed again."""
    config = Configuration()
    config.training.num_model = 1
    config.training.no_sequence_weights = True
    config.training.length_init = [5]
    data = SequenceDataset("tests/data/simple.fa")
    model = TorchLearnMSAModel(LearnMSAContext(config, data))
    model.build()
    am = AlignmentModel(data, model, np.array([0, 1]))
    am.best_head = 0
    saved = tmp_path / "other_run"
    saved.mkdir()
    am.save(saved / "model")
    before = sorted(p.name for p in saved.iterdir())

    run_config = config.model_copy(deep=True)
    run_config.input_output.work_dir = str(tmp_path / "this_run")
    saved.chmod(0o555)  # any write next to the archive now fails
    try:
        loaded = AlignmentModel.load(saved / "model", data, config=run_config)
    finally:
        saved.chmod(0o755)

    assert sorted(p.name for p in saved.iterdir()) == before
    assert list((tmp_path / "this_run").iterdir()) == []
    assert loaded.best_head == 0
    np.testing.assert_array_equal(loaded.indices, [0, 1])


def test_refuses_a_foreign_checkpoint_format(
    model: TorchLearnMSAModel, tmp_path
) -> None:
    """A checkpoint written by an incompatible version must be rejected with a
    clear message rather than loaded into a mismatched module."""
    path = tmp_path / "model"
    save_model(model, path)

    checkpoint = torch.load(
        str(path) + SUFFIX, map_location="cpu", weights_only=False
    )
    checkpoint["format_version"] = -1
    torch.save(checkpoint, str(path) + SUFFIX)

    with pytest.raises(ValueError, match="checkpoint format"):
        load_model(path)


STRUCT_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _struct_data(num_seq: int, predicted: list[bool]):
    rng = np.random.default_rng(num_seq)
    lengths = rng.integers(5, 9, size=num_seq)
    aa = SequenceDataset(sequences=[
        (f"s{i}", "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), n)))
        for i, n in enumerate(lengths)
    ])
    struct = SequenceDataset(
        sequences=[
            (f"s{i}", "".join(rng.choice(list(STRUCT_ALPHABET), n)))
            for i, n in enumerate(lengths)
        ],
        alphabet=STRUCT_ALPHABET,
        remap=False,
    )
    struct.set_struct_predicted(np.array(predicted))
    return aa, struct


def test_loaded_model_decodes_new_sequences_by_their_struct_source(
    tmp_path, monkeypatch
) -> None:
    """A model trained on 10 sequences decodes 16 others, a mix of
    structural tokens computed from structures and predicted ones: each at
    the temperature of its own source,
    taken from the new data, in one pass per temperature. The checkpoint
    holds nothing per sequence."""
    config = Configuration(
        training=TrainingConfig(length_init=[4, 3]),
        tree=TreeConfig(use_anc_probs=False),
    )
    config.structure.use_structure = True
    model = TorchLearnMSAModel(LearnMSAContext(config=config, num_seq=10))
    model.build()
    torch.manual_seed(0)
    with torch.no_grad():
        model.phmm_layer.struct_emitter.kernel.normal_(std=3.0)
    path = tmp_path / "model"
    save_model(model, path)
    checkpoint = torch.load(
        str(path) + SUFFIX, map_location="cpu", weights_only=False
    )
    assert "struct_predicted" not in str(checkpoint)

    run_config = config.model_copy(deep=True)
    run_config.structure.emitter_temperature = (10.0, 2.0)
    loaded = load_model(path, run_config)
    num_passes = []
    predict = loaded.predict

    def counting_predict(*args, **kwargs):
        num_passes[-1] += 1
        return predict(*args, **kwargs)

    monkeypatch.setattr(loaded, "predict", counting_predict)

    def decode(flags: list[bool]) -> list[np.ndarray]:
        num_passes.append(0)
        data = _struct_data(16, flags)
        am = AlignmentModel(data, loaded)
        outputs = am._predict_by_struct_source(
            am.indices, [0], loaded.viterbi_mode
        )
        # The decoding mode's temperature is back
        assert loaded.phmm_layer.struct_emitter.temperature == 10.0
        paths = [np.empty(0)] * 16
        for states, idx in outputs:
            for k, i in enumerate(idx):
                paths[i] = states[k, :data[0].seq_lens[i], 0]
        return paths

    structure = decode([False] * 16)
    from_prediction = decode([True] * 16)
    predicted = [i % 3 == 0 for i in range(16)]
    mixed = decode(predicted)
    assert num_passes == [1, 1, 2]
    assert any(not np.array_equal(a, b)
               for a, b in zip(structure, from_prediction))
    for i, p in enumerate(predicted):
        np.testing.assert_array_equal(
            mixed[i], from_prediction[i] if p else structure[i])
