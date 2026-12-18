"""Which sequences ``AlignmentModel`` decodes at which structural emitter
temperature: one pass per source of structural tokens present."""

from types import SimpleNamespace

import numpy as np
import pytest

from learnMSA.align.alignment_model import AlignmentModel
from learnMSA.config import Configuration
from learnMSA.util.sequence_dataset import SequenceDataset

SEQS = [(f"s{i}", "ACDEF") for i in range(5)]


def _groups(predicted, temperatures=(3.0, 1.0), indices=None,
            use_structure=True):
    config = Configuration()
    config.structure.use_structure = use_structure
    config.structure.emitter_temperature = temperatures
    model = SimpleNamespace(context=SimpleNamespace(config=config))
    struct = SequenceDataset(sequences=SEQS)
    if predicted is not None:
        struct.set_struct_predicted(np.array(predicted))
    am = AlignmentModel((SequenceDataset(sequences=SEQS), struct), model,
                        indices=indices)
    return [(t, list(pos)) for t, pos in am._struct_temperature_groups(
        am.indices)]


def test_mixed_sources_are_decoded_in_two_passes() -> None:
    assert _groups([True, False, False, True, False]) == [
        (3.0, [1, 2, 4]), (1.0, [0, 3])]


def test_groups_hold_positions_in_the_indices() -> None:
    assert _groups([True, False, False, True, False],
                   indices=np.array([3, 1])) == [(3.0, [1]), (1.0, [0])]


@pytest.mark.parametrize("predicted, temperature", [
    ([False] * 5, 3.0), ([True] * 5, 1.0),
])
def test_one_source_is_one_pass_at_its_temperature(
        predicted, temperature) -> None:
    assert _groups(predicted) == [(temperature, [0, 1, 2, 3, 4])]


def test_equal_temperatures_are_one_pass() -> None:
    assert _groups([True, False, False, True, False], (2.0, 2.0)) == [
        (2.0, [0, 1, 2, 3, 4])]


@pytest.mark.parametrize("predicted, use_structure", [
    (None, True), ([True, False, False, True, False], False),
])
def test_unknown_sources_use_the_layer_default(
        predicted, use_structure) -> None:
    assert _groups(predicted, use_structure=use_structure) == [
        (None, [0, 1, 2, 3, 4])]
