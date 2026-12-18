"""Backend-neutral profile HMM layer.

:class:`PHMMLayer` holds everything about a profile HMM that does not depend on
a tensor framework: the state layout, the decoding-mode state machine, and the
assembly of transitioner, emitters and priors from configuration and value sets.

The framework-specific pieces are the three abstract methods ``build``, ``call``
and ``prior_scores``, plus the :class:`PHMMComponents` table that names the
concrete transitioner, emitter and prior classes a backend provides. A backend
subclasses this alongside its framework layer type, mirroring hidten::

    class TFPHMMLayer(tf.keras.Layer, PHMMLayer[T_TFTensor]):
        components = PHMMComponents(HMM=TFHMM, ProfileEmitter=TFProfileEmitter, ...)
"""

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Generic, Literal, TypeVar

import numpy as np
from hidten import HMMMode

from learnMSA.config import LanguageModelConfig, PHMMConfig, PHMMPriorConfig
from learnMSA.config.structure import StructureConfig
from learnMSA.hmm.util.value_set import PHMMValueSet
from learnMSA.hmm.util.value_set_emb import PHMMEmbeddingValueSet
from learnMSA.util.sequence_dataset import SequenceDataset
from learnMSA.util.tensor import to_numpy

T_Tensor = TypeVar("T_Tensor")


@dataclass(frozen=True)
class PHMMComponents:
    """The concrete classes a backend supplies to build a profile HMM.

    One table per backend keeps the builder methods below free of framework
    names, so they can be shared verbatim.
    """

    HMM: type
    Transitioner: type
    ProfileEmitter: type
    JointProfileEmitter: type
    EmbeddingEmitter: type
    PaddingEmitter: type
    TransitionPrior: type
    StartPrior: type
    InverseGammaPrior: type
    CombinedPrior: type
    load_dirichlet: Callable[..., Any]
    load_mvn: Callable[..., Any]


class PHMMLayer(Generic[T_Tensor]):
    """A profile HMM with one or more heads (independent models)."""

    components: ClassVar[PHMMComponents]


    lengths: np.ndarray
    """The number of match states in each head of the pHMM.
    """

    @property
    def heads(self) -> int:
        """The number of pHMM heads."""
        return len(self.lengths)

    @property
    def states(self) -> Sequence[int]:
        """The total number of states in each head. Without terminal state."""
        return [2*L+2 for L in self.lengths]

    @property
    def states_explicit(self) -> Sequence[int]:
        """The total number of states in each head including silent states
        such as deletes.
        """
        return [3*L+5 for L in self.lengths]

    @property
    def head_subset(self) -> Sequence[int] | None:
        """If set, only these heads are used in computations."""
        return self.hmm.transitioner.head_subset

    @head_subset.setter
    def head_subset(self, subset: Sequence[int] | None) -> None:
        self.hmm.transitioner.head_subset = subset
        for emitter in self.hmm.emitter:
            if hasattr(emitter, "head_subset"):
                emitter.head_subset = subset

    # The emitters and the HMM itself are backend classes named by
    # ``components``; the neutral base only relies on their shared interface.
    #
    # These are annotations without values on purpose. A class-level ``= None``
    # would be found by ordinary attribute lookup and so shadow anything a
    # backend stores elsewhere -- ``torch.nn.Module`` keeps submodules in
    # ``_modules`` and only reaches them through ``__getattr__``, which is
    # never consulted while a class attribute of the same name exists.
    # ``_init_phmm`` sets all four on the instance instead.
    hmm: Any
    """The underlying HMM (``components.HMM``)."""

    profile_emitter: Any
    """The profile emitter for amino acid emissions, if used."""

    embedding_emitter: Any
    """The embedding emitter for embedding emissions, if used."""

    struct_emitter: Any
    """The profile emitter for structural emissions, if used."""

    joint_emitter: Any
    """The joint profile emitter for amino acid and structural emissions, if used."""

    use_structure: bool = False
    """Whether structural emissions are used in the model."""

    _mode: HMMMode = HMMMode.LIKELIHOOD_LOG
    """Determines the return value of the layer."""

    def _init_phmm(
        self,
        lengths: Sequence[int] | np.ndarray | None,
        config : PHMMConfig,
        prior_config: PHMMPriorConfig | None = None,
        plm_config: LanguageModelConfig | None = None,
        struct_config: StructureConfig | None = None,
        use_prior: bool = True,
        trainable_insertions: bool = True,
        aa_value_sets: Sequence[PHMMValueSet] | None = None,
        emb_value_sets: Sequence[PHMMEmbeddingValueSet] | None = None,
        struct_value_sets: Sequence[PHMMValueSet] | None = None,
        joint_aa_struct_value_sets: Sequence[PHMMValueSet] | None = None,
        no_aa: bool = False,
    ) -> None:
        """
        Args:
            lengths: The number of match states in each head of the pHMM.
                May be ``None`` if ``value_sets`` is provided, in which case
                the lengths are inferred from the value sets.
            config: HMM configuration parameters. The initial emission and
                transition values in ``config`` are ignored when ``value_sets``
                is provided.
            prior_config: Prior configuration parameters.
            plm_config: Protein language model configuration.
            structural_config: Structural information configuration.
            use_prior: Whether to use priors for regularization.
            trainable_insertions: Whether insertion emissions are trainable.
            aa_value_sets: Optional pre-built :class:`PHMMValueSet` objects, one
                per head. When provided, ``PHMMValueSet.from_config`` is
                skipped and ``lengths`` may be ``None``. Initializes all
                transitions and the amino acid emissions.
            emb_value_sets: Optional pre-built :class:`PHMMEmbeddingValueSet`
                objects, one per head. Initializes the embedding emissions.
            struct_value_sets: Optional pre-built :class:`PHMMValueSet` objects,
                one per head. Initializes the structural emissions.
            joint_aa_struct_value_sets: Optional pre-built
                :class:`PHMMValueSet` objects, one per head. Initializes the
                joint amino acid and structural emissions.
            no_aa: Whether to use amino acid emissions in the model.
        """
        if prior_config is None:
            prior_config = PHMMPriorConfig()
        self.prior_config = prior_config
        self.plm_config = plm_config
        self.structural_config = struct_config
        self.use_prior = use_prior
        self.no_aa = no_aa
        self.config = config

        # Declare every optional emitter up front so that "not present" is an
        # instance attribute rather than a class default (see the annotations
        # above).
        self.profile_emitter = None
        self.embedding_emitter = None
        self.struct_emitter = None
        self.joint_emitter = None

        if aa_value_sets is not None:
            self.lengths = np.asarray(
                [vs.L for vs in aa_value_sets], dtype=np.int32
            )
        else:
            assert lengths is not None, (
                "lengths must be provided when value_sets is None"
            )
            self.lengths = np.asarray(lengths, dtype=np.int32)

        # Create the HMM, with 2*L+2 states per head
        self.hmm = self.components.HMM(states=self.states, heads=self.heads)

        values = self._add_transitioner(
            aa_value_sets, lengths, trainable_insertions
        )
        self._add_amino_acid_emitter(
            values,
            allow_override = aa_value_sets is None,
            trainable_insertions = trainable_insertions,
        )
        if self.structural_config and self.structural_config.joint_emissions:
            self._add_joint_aa_struct_emitter(
                values,
                struct_value_sets,
                joint_aa_struct_value_sets,
                allow_override = aa_value_sets is None,
                trainable_insertions = trainable_insertions,
            )
        else:
            self._add_struct_emitter(struct_value_sets, trainable_insertions)
        self._add_emb_emitter(emb_value_sets, trainable_insertions)

        # Add the padding emitter
        self.hmm.add_emitter(self.components.PaddingEmitter())

    def loglik_mode(self) -> None:
        """Makes the layer return log-likelihoods.
        """
        self._mode = HMMMode.LIKELIHOOD_LOG
        self._set_emitter_temperature(decoding=False)

    def viterbi_mode(
        self, posterior: Literal["decoded"] | None = None
    ) -> None:
        """Makes the layer return Viterbi paths.

        Args:
            posterior: With ``"decoded"``, the layer returns a tuple of the
                paths and the posterior probability of each decoded state.
                PyTorch backend only.
        """
        if posterior == "decoded":
            self._mode = HMMMode.VITERBI_WITH_POSTERIOR
        elif posterior is None:
            self._mode = HMMMode.VITERBI
        else:
            raise ValueError(
                f"Unsupported posterior output for Viterbi: {posterior}. "
                "Use posterior_mode(decoding_temperature=True) for full "
                "posteriors."
            )
        self._set_emitter_temperature(decoding=True)

    def mea_mode(
        self, posterior: Literal["decoded", "full"] | None = None
    ) -> None:
        """Makes the layer return MEA paths.

        Args:
            posterior: With ``"decoded"``, the layer returns a tuple of the
                paths and the posterior probability of each decoded state;
                with ``"full"``, a tuple of the paths and the full posterior
                they were decoded from. PyTorch backend only.
        """
        self._mode = {
            None: HMMMode.MEA,
            "decoded": HMMMode.MEA_WITH_POSTERIOR,
            "full": HMMMode.MEA_WITH_FULL_POSTERIOR,
        }[posterior]
        self._set_emitter_temperature(decoding=True)

    def posterior_mode(self, decoding_temperature: bool = False) -> None:
        """Makes the layer return state posterior probabilities.

        Args:
            decoding_temperature: Use the emitter temperature of the
                decoding modes, i.e. the same HMM that decodes the alignment.
        """
        self._mode = HMMMode.POSTERIOR
        self._set_emitter_temperature(decoding=decoding_temperature)

    def _set_emitter_temperature(self, decoding: bool) -> None:
        """Sets the structural emitter temperature: for decoding, the
        configured one for the input format (logits are predicted), 1
        otherwise."""
        temperature = 1
        if decoding and self.structural_config is not None:
            t, t_pred = self.structural_config.emitter_temperature
            predicted = self.structural_config.input_format == "logits"
            temperature = t_pred if predicted else t
        for emitter in (self.struct_emitter, self.joint_emitter):
            if emitter is not None:
                emitter.temperature = temperature

    def is_loglik_mode(self) -> bool:
        """Check if the layer is in log-likelihood mode.
        """
        return self._mode == HMMMode.LIKELIHOOD_LOG

    def is_viterbi_mode(self) -> bool:
        """Check if the layer is in Viterbi mode.
        """
        return self._mode in {
            HMMMode.VITERBI, HMMMode.VITERBI_WITH_POSTERIOR
        }

    def is_mea_mode(self) -> bool:
        """Check if the layer is in MEA mode.
        """
        return self._mode in {
            HMMMode.MEA,
            HMMMode.MEA_WITH_POSTERIOR,
            HMMMode.MEA_WITH_FULL_POSTERIOR,
        }

    def is_decoding_mode(self) -> bool:
        """Check if the layer is in decoding mode.
        """
        return self.is_viterbi_mode() or self.is_mea_mode()

    def is_posterior_mode(self) -> bool:
        """Check if the layer is in posterior mode.
        """
        return self._mode == HMMMode.POSTERIOR

    def mode_name(self) -> str:
        if self._mode == HMMMode.VITERBI_WITH_POSTERIOR:
            return "mea"  # costs about as much as MEA (incl. posterior)
        if self.is_viterbi_mode():
            return "viterbi"
        if self.is_mea_mode():
            return "mea"
        if self.is_posterior_mode():
            return "posterior"
        return "loglik"

    def _add_transitioner(
        self,
        aa_value_sets: Sequence[PHMMValueSet] | None,
        lengths: Sequence[int] | np.ndarray | None,
        trainable_insertions: bool,
    ) -> Sequence[PHMMValueSet]:

        if aa_value_sets is not None:
            values = list(aa_value_sets)
        else:
            values = [
                PHMMValueSet.from_config(L, h, self.config)
                for h, L in enumerate(self.lengths)
            ]

        # Apply random noise
        if self.config.use_noise:
            for value_set in values:
                value_set.add_noise(self.config.noise_concentration)

        assert self.config is not None,\
            "config must be set before adding transitioner"
        assert self.prior_config is not None,\
            "prior_config must be set before adding transitioner"
        # Add the transitioner and prior
        self.hmm.transitioner = self.components.Transitioner(
            values=values, shared_flanks=self.config.shared_flank_transitions
        )
        if self.use_prior:
            self.hmm.transitioner.prior = self.components.TransitionPrior(
                self.lengths, self.prior_config
            )
            self.hmm.transitioner.prior_start = self.components.StartPrior(
                self.lengths, self.prior_config
            )

        return values

    def _add_amino_acid_emitter(
        self,
        values: Sequence[PHMMValueSet],
        allow_override: bool,
        trainable_insertions: bool,
    ) -> None:
        if self.no_aa:
            return
        assert self.config is not None,\
            "config must be set before adding amino acid emitter"
        assert self.prior_config is not None,\
            "prior_config must be set before adding amino acid emitter"
        if self.prior_config.use_amino_acid_prior:
            # Set up the Dirichlet prior for emissions (20 aa)
            c = self.prior_config.amino_acid_dirichlet_components
            emission_prior = self.components.load_dirichlet(
                f"{self.prior_config.amino_acid_prior_name}_{c}.weights",
                dim = len(SequenceDataset._default_alphabet),
                components = c,
                states = self.states,
            )

        # Override emission values with prior distribution if requested
        if self.config.use_prior_for_emission_init and allow_override:
            assert self.prior_config.use_amino_acid_prior, (
                "Cannot use prior for emission initialization if no "
                "emission prior is set."
            )
            values = self._override_emissions_with_prior(
                values,
                emission_prior,
                override_matches=self.config.match_emissions is None,
                override_insertions=self.config.insert_emissions is None,
            )

        # Add the profile emitter
        profile_emitter = self.components.ProfileEmitter(
            values=values, trainable_insertions=trainable_insertions
        )
        # When U/O are modeled explicitly the emitter is 22-dimensional but the
        # prior is 20-dimensional; fold U/O uniformly into the 20 (like X).
        profile_emitter.extra_dims = (
            len(self.config.alphabet) - len(SequenceDataset._default_alphabet)
        )
        self.hmm.add_emitter(profile_emitter)
        if self.use_prior and self.prior_config.use_amino_acid_prior:
            profile_emitter.prior = emission_prior
        self.profile_emitter = profile_emitter

    def _add_struct_emitter(
        self,
        struct_values: Sequence[PHMMValueSet] | None,
        trainable_insertions: bool,
    ) -> None:
        assert self.config is not None,\
            "config must be set before adding structural emitter"
        if self.structural_config and self.structural_config.use_structure:
            assert self.structural_config is not None,\
                "structural_config must be set before adding structural emitter"
            self.use_structure = True

            if struct_values is None:
                _struct_values = [
                    PHMMValueSet.from_structural_config(L, h, self.structural_config)
                    for h, L in enumerate(self.lengths)
                ]
            else:
                assert len(struct_values) == self.heads, (
                    "Number of structural value sets must match number of heads"
                )
                _struct_values = list(struct_values)

            # If specified, load and add a Dirichlet prior
            if self.structural_config.prior_name:
                c = self.structural_config.prior_components
                struct_prior = self.components.load_dirichlet(
                    f"{self.structural_config.prior_name}_{c}.weights",
                    dim=self.structural_config.alphabet_size,
                    components=self.structural_config.prior_components,
                    states=self.states,
                )
                struct_prior.temperature = self.structural_config.prior_temperature

                # Override emission values with prior distribution if requested
                override_matches=self.structural_config.match_emissions is None
                override_insertions=self.structural_config.insert_emissions is None
                if self.structural_config.use_prior_for_emission_init\
                        and struct_values is None:
                    _struct_values = self._override_emissions_with_prior(
                        _struct_values,
                        struct_prior,
                        override_matches=override_matches,
                        override_insertions=override_insertions,
                    )
            else:
                struct_prior = None

            structural_emitter = self.components.ProfileEmitter(
                values=_struct_values,
                trainable_insertions=trainable_insertions,
            )
            if struct_prior is not None and self.use_prior:
                structural_emitter.prior = struct_prior
            self.hmm.add_emitter(structural_emitter)
            self.struct_emitter = structural_emitter
        else:
            self.use_structure = False

    def _add_joint_aa_struct_emitter(
        self,
        aa_values: Sequence[PHMMValueSet] | None,
        struct_values: Sequence[PHMMValueSet] | None,
        joint_values: Sequence[PHMMValueSet] | None,
        allow_override: bool,
        trainable_insertions: bool,
    ) -> None:
        assert self.config is not None,\
            "config must be set before adding joint amino acid and structural "\
            "emitter"

        needs_aa_prior = self.prior_config.use_amino_acid_prior\
            and self.use_prior\
            or self.config.use_prior_for_emission_init\
            and allow_override

        if needs_aa_prior:
            # Load the Dirichlet prior for emissions
            c = self.prior_config.amino_acid_dirichlet_components
            emission_prior = self.components.load_dirichlet(
                f"{self.prior_config.amino_acid_prior_name}_{c}.weights",
                dim = len(SequenceDataset._default_alphabet),
                components = c,
                states = self.states,
            )

        assert self.structural_config is not None,\
            "structural_config must be set before adding joint amino acid and "\
            "structural emitter"

        if struct_values is None and joint_values is None:
            _struct_values = [
                PHMMValueSet.from_structural_config(L, h, self.structural_config)
                for h, L in enumerate(self.lengths)
            ]
        elif joint_values is None\
                or self.structural_config.joint_emission_low_rank > 0:
            if struct_values is None:
                # Surgery path with low_rank > 0: struct_values are not saved
                # by surgery (joint emitter owns both). Use config defaults;
                # these become the struct marginals for C recomputation.
                _struct_values = [
                    PHMMValueSet.from_structural_config(L, h, self.structural_config)
                    for h, L in enumerate(self.lengths)
                ]
            else:
                assert len(struct_values) == self.heads, (
                    "Number of structural value sets must match number of heads"
                )
                _struct_values = list(struct_values)
        else:
            _struct_values = None

        needs_struct_prior = self.structural_config.prior_name\
            and self.use_prior\
            or self.structural_config.prior_name\
            and self.structural_config.use_prior_for_emission_init\
            and struct_values is None

        if needs_struct_prior:
            c = self.structural_config.prior_components
            struct_prior = self.components.load_dirichlet(
                f"{self.structural_config.prior_name}_{c}.weights",
                dim=self.structural_config.alphabet_size,
                components=self.structural_config.prior_components,
                states=self.states,
            )
            struct_prior.temperature = self.structural_config.prior_temperature

        # Override emission values with prior distribution if requested
        if self.config.use_prior_for_emission_init:
            assert self.prior_config.use_amino_acid_prior, (
                "Cannot use prior for emission initialization if no "
                "emission prior is set."
            )
            assert aa_values is not None
            # Override amino acid emissions with prior distribution
            aa_values = self._override_emissions_with_prior(
                aa_values,
                emission_prior,
                override_matches=self.config.match_emissions is None,
                override_insertions=self.config.insert_emissions is None,
            )
            # Override structural emissions with prior distribution if
            # specified. Only the value sets built from the config are
            # overridden: supplied ones come from surgery, and _struct_values
            # is None when the full joint kernel is restored instead.
            if self.structural_config.prior_name \
                    and self.structural_config.use_prior_for_emission_init \
                    and struct_values is None \
                    and _struct_values is not None:
                _struct_values = self._override_emissions_with_prior(
                    _struct_values,
                    struct_prior,
                    override_matches=self.structural_config.match_emissions is None,
                    override_insertions=self.structural_config.insert_emissions is None,
                )

        conditional = True
        if joint_values is None:
            assert aa_values is not None
            assert _struct_values is not None
            joint_emitter = self.components.JointProfileEmitter(
                marginal_values=[aa_values, _struct_values],
                trainable_insertions=trainable_insertions,
                low_rank=self.structural_config.joint_emission_low_rank,
                conditional=conditional
            )
        elif self.structural_config.joint_emission_low_rank > 0:
            # Coming from surgery: C is recomputed from current marginals;
            # A and B are restored from the saved AB kernel values.
            assert aa_values is not None
            assert _struct_values is not None
            joint_emitter = self.components.JointProfileEmitter(
                marginal_values=[aa_values, _struct_values],
                AB_values=joint_values,
                trainable_insertions=trainable_insertions,
                low_rank=self.structural_config.joint_emission_low_rank,
                conditional=conditional
            )
        else:
            # Coming from surgery (full joint case): joint_values holds
            # probabilities; safe_log is applied inside __init__.
            joint_emitter = self.components.JointProfileEmitter(
                values=joint_values,
                trainable_insertions=trainable_insertions,
                low_rank=self.structural_config.joint_emission_low_rank,
                conditional=conditional
            )

        if self.use_prior:
            if conditional:
                # The emitter models P(struct | aa, state), so only the
                # structural prior is added
                # The amino acid emitter P(aa | state) adds the amino acid prior
                if self.structural_config.prior_name:
                    joint_emitter.prior = struct_prior
                    row_prior = self.structural_config.joint_row_prior
                    if row_prior == "hierarchical":
                        assert self.profile_emitter is not None, \
                            "The hierarchical joint row prior requires the " \
                            "amino acid emitter (incompatible with no_aa)."
                    joint_emitter.set_row_prior(
                        row_prior,
                        self.structural_config.joint_row_concentration,
                        self.profile_emitter,
                    )
            else:
                # Add priors on both marginals
                if self.prior_config.use_amino_acid_prior:
                    joint_emitter.add_marginal_prior(0, emission_prior)

                if self.structural_config.prior_name:
                    joint_emitter.add_marginal_prior(1, struct_prior)

        self.hmm.add_emitter(joint_emitter, observations=(0,1))
        self.joint_emitter = joint_emitter

    def _add_emb_emitter(
        self,
        emb_values: Sequence[PHMMEmbeddingValueSet] | None,
        trainable_insertions: bool,
    ) -> None:
        assert self.config is not None,\
            "config must be set before adding embedding emitter"
        self.use_language_model = self.plm_config != None\
            and self.plm_config.use_language_model
        self.emb_mean = None
        if self.use_language_model:
            assert self.plm_config is not None,\
                "plm_config must be provided if use_language_model is True"
            # Create embedding value sets
            if emb_values is None:
                _emb_values = [
                    PHMMEmbeddingValueSet.from_config(L, h, self.plm_config) # type: ignore
                    for h, L in enumerate(self.lengths)
                ]
            else:
                assert len(emb_values) == self.heads, (
                    "Number of embedding value sets must match number of heads"
                )
                _emb_values = list(emb_values)

            # Set up the MVN prior for mean embeddings
            mvn_prior = self.components.load_mvn(
                self.plm_config.id_string() + ".weights",
                dim=self.plm_config.scoring_model_dim,
                components=self.plm_config.embedding_prior_components,
                states=self.states,
            )

            # Override embedding values with prior distribution if requested
            if self.config.use_prior_for_emission_init\
                    and emb_values is None:
                override_matches = self.plm_config.match_expectations is None\
                    and self.plm_config.match_variance is None
                override_insertions = self.plm_config.insert_expectation is None\
                    and self.plm_config.insert_variance is None
                _emb_values, emb_mean = self._override_embeddings_with_prior(
                    _emb_values,
                    mvn_prior,
                    override_matches=override_matches,
                    override_insertions=override_insertions,
                )
                self.emb_mean = emb_mean

            # Set the inverse gamma prior for embedding variances
            inv_gamma_prior = self.components.InverseGammaPrior()
            inv_gamma_prior.share = np.tile(
                [0, 1],
                reps=2 * sum(self.lengths) + 2 * len(self.lengths)
            )
            inv_gamma_prior.initializer = [
                self.plm_config.inverse_gamma_alpha,
                self.plm_config.inverse_gamma_beta,
            ]

            combined_prior = self.components.CombinedPrior()
            combined_prior.add_prior(mvn_prior)
            combined_prior.add_prior(inv_gamma_prior)

            # Add the embedding emitter
            embedding_emitter = self.components.EmbeddingEmitter(
                values=_emb_values,
                trainable_insertions=trainable_insertions,
                temperature=self.plm_config.temperature,
            )
            self.hmm.add_emitter(embedding_emitter)
            self.embedding_emitter = embedding_emitter
            if self.use_prior:
                embedding_emitter.prior = combined_prior

    @staticmethod
    def _override_emissions_with_prior(
        values: Sequence[PHMMValueSet],
        prior,
        override_matches: bool,
        override_insertions: bool,
    ) -> list[PHMMValueSet]:
        """Override emission values in value sets with prior distribution.

        Args:
            values: The original value sets.
            prior: The Dirichlet prior for emissions.
            override_matches: Whether to override match state emissions.
            override_insertions: Whether to override insertion state emissions.

        Returns:
            New value sets with emissions replaced by prior distribution.
        """
        prior_dist = to_numpy(prior.mean())[0, 0]
        updated_values = []
        if not override_matches and not override_insertions:
            return list(values)
        # The prior mean is over the standard alphabet; when the emission
        # alphabet is larger (U/O modeled explicitly) pad the extra columns with
        # a small mass and renormalize so U/O are still emittable at init.
        target_dim = values[0].match_emissions.shape[-1]
        if prior_dist.shape[0] < target_dim:
            pad = np.full(
                target_dim - prior_dist.shape[0],
                float(prior_dist.min()),
                dtype=prior_dist.dtype,
            )
            prior_dist = np.concatenate([prior_dist, pad])
            prior_dist = prior_dist / prior_dist.sum()
        for value_set in values:
            if override_matches:
                match_emissions = np.tile(prior_dist, (value_set.L, 1))
            else:
                match_emissions = value_set.match_emissions
            if override_insertions:
                insert_emissions = prior_dist
            else:
                insert_emissions = value_set.insert_emissions
            updated_values.append(PHMMValueSet(
                L=value_set.L,
                match_emissions=match_emissions,
                insert_emissions=insert_emissions,
                transitions=value_set.transitions,
                start=value_set.start,
            ))
        return updated_values

    @staticmethod
    def _override_embeddings_with_prior(
        values: Sequence[PHMMEmbeddingValueSet],
        prior,
        override_matches: bool,
        override_insertions: bool,
    ) -> tuple[list[PHMMEmbeddingValueSet], np.ndarray]:
        """Override embedding values with prior distribution.

        Args:
            values: The original embedding value sets.
            prior: The MVN prior for embeddings.
            override_matches: Whether to override match state emissions.
            override_insertions: Whether to override insertion state emissions.

        Returns:
            New value sets with embeddings replaced by prior distribution.
        """
        # Get the mean from the mixture model prior
        mean_per_component = to_numpy(prior.mean())[0, 0]
        mix_coef = to_numpy(prior.mixture_coefficients())[0, 0]
        mix_coef = np.expand_dims(mix_coef, axis=-1)
        mean = np.sum(mean_per_component * mix_coef, axis=0)

        if not override_matches and not override_insertions:
            return list(values), mean

        updated_values = []
        for value_set in values:
            if override_matches:
                match_expectations = np.tile(mean, (value_set.L, 1))
            else:
                match_expectations = value_set.match_expectations
            if override_insertions:
                insert_expectation = mean
            else:
                insert_expectation = value_set.insert_expectation
            updated_values.append(PHMMEmbeddingValueSet(
                L=value_set.L,
                match_expectations=match_expectations,
                match_variance=value_set.match_variance,
                insert_expectation=insert_expectation,
                insert_variance=value_set.insert_variance,
            ))
        return updated_values, mean

    # --- backend-specific -------------------------------------------------

    @abstractmethod
    def build(self, input_shape) -> None:
        """Build the underlying HMM for the given input shape."""
        ...

    @abstractmethod
    def call(self, x, padding, adds=None):
        """Run the HMM in the layer's current mode."""
        ...

    @abstractmethod
    def prior_scores(self) -> T_Tensor:
        """Prior scores of all pHMM parameters, of shape ``(H,)``."""
        ...

    @abstractmethod
    def get_weights(self) -> list[np.ndarray]:
        """All of the layer's parameters, as numpy arrays.

        The order is stable for a given architecture, which is what lets
        :func:`set_weights` accept the result of this call on another instance
        of the same shape.
        """
        ...

    @abstractmethod
    def set_weights(self, weights: list[np.ndarray]) -> None:
        """Overwrite all of the layer's parameters, in :func:`get_weights`
        order."""
        ...

    # --- neutral numpy views ----------------------------------------------
    # Callers outside the backend packages read parameters through these
    # instead of reaching into ``self.hmm`` and calling ``.numpy()``.

    @property
    def transitioner(self):
        """The transitioner of the underlying HMM."""
        return self.hmm.transitioner

    @property
    def emitters(self) -> list:
        """The emitters of the underlying HMM, in the order they were added.

        The last one is the padding emitter.
        """
        return list(self.hmm.emitter)

    def transition_matrix(self) -> np.ndarray:
        """The (implicit) transition matrix, of shape ``(H, Q, Q)``."""
        return to_numpy(self.hmm.transitioner.matrix())

    def explicit_transition_matrix(self) -> np.ndarray:
        """The explicit transition matrix, including silent states."""
        return to_numpy(self.hmm.transitioner.explicit_transitioner.matrix())

    def emission_matrix(self, track: str = "aa") -> np.ndarray:
        """Emission parameters of one track as a numpy array.

        Args:
            track: One of ``"aa"``, ``"struct"``, ``"emb"``, ``"joint"`` or
                ``"joint_AB"`` (the low-rank factors of the joint emitter).
        """
        emitter = self._emitter_for(track)
        if track == "joint_AB":
            return to_numpy(emitter.AB_matrix())
        return to_numpy(emitter.matrix())

    def emitter_prior_mean(self, track: str = "aa") -> np.ndarray:
        """The mean of the prior attached to one track's emitter."""
        return to_numpy(self._emitter_for(track).prior.mean())

    def enable_multi_hits(self, enable: bool) -> None:
        """Allow or forbid more than one hit of the model per sequence."""
        self.hmm.transitioner.enable_multi_hits(enable)

    def _emitter_for(self, track: str):
        emitters = {
            "aa": self.profile_emitter,
            "struct": self.struct_emitter,
            "emb": self.embedding_emitter,
            "joint": self.joint_emitter,
            "joint_AB": self.joint_emitter,
        }
        if track not in emitters:
            raise ValueError(
                f"Unknown emission track '{track}'. "
                f"Expected one of {sorted(emitters)}."
            )
        emitter = emitters[track]
        if emitter is None:
            raise AttributeError(f"This pHMM has no '{track}' emitter.")
        return emitter


def make_phmm_layer(*args, **kwargs) -> PHMMLayer:
    """Construct a pHMM layer for the selected backend."""
    from learnMSA.backend import resolve
    return resolve("hmm.layer", "PHMMLayer")(*args, **kwargs)
