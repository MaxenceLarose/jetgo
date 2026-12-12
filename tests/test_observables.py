"""
    @file:              test_observables.py
    @Author:            Maxence Larose

    @Creation Date:     09/2026
    @Last modification: 12/2026

    @Description:       Tests for the shipped observables, covering the binning contract each one enforces at
                        ``finalize`` time and the normalization it applies.
"""

import numpy as np
import pytest

from jetgo.observables import DoubleDifferentialJetCrossSection, EEC, GroomedRadius
from jetgo.observables.base import Observable
from jetgo.observables.classes import OBSERVABLE_CLASSES
from jetgo.observables.identifier import ObservableIdentifier

from conftest import massive_pseudo_jet, pseudo_jet


class TestObservableRegistry:

    def test_every_identifier_maps_to_an_observable_subclass(self):
        assert set(OBSERVABLE_CLASSES) == set(ObservableIdentifier)

        for identifier, cls in OBSERVABLE_CLASSES.items():
            assert issubclass(cls, Observable)
            assert cls(bin_edges=np.linspace(1.0, 2.0, 3), **(
                {"max_abs_rapidity": 1.0} if identifier is ObservableIdentifier.D2SIG_DPT_DYRAP else {}
            )).identifier is identifier


class TestDoubleDifferentialJetCrossSectionAcceptance:

    def test_rejects_both_acceptance_arguments(self):
        with pytest.raises(ValueError, match="Exactly one of"):
            DoubleDifferentialJetCrossSection(
                bin_edges=np.linspace(100.0, 200.0, 3), max_abs_rapidity=1.0, max_abs_pseudorapidity=1.0
            )

    def test_rejects_neither_acceptance_argument(self):
        with pytest.raises(ValueError, match="Exactly one of"):
            DoubleDifferentialJetCrossSection(bin_edges=np.linspace(100.0, 200.0, 3))

    @pytest.mark.parametrize("kwargs", [{"max_abs_rapidity": 1.5}, {"max_abs_pseudorapidity": 1.5}])
    def test_either_acceptance_alone_sets_the_interval_width(self, kwargs):
        observable = DoubleDifferentialJetCrossSection(bin_edges=np.linspace(100.0, 200.0, 3), **kwargs)
        metadata = observable.to_dict()[Observable.METADATA_KEY]

        assert metadata[DoubleDifferentialJetCrossSection.RAPIDITY_INTERVAL_KEY] == pytest.approx(3.0)


class TestDoubleDifferentialJetCrossSectionFill:

    def test_counts_land_in_the_right_bin(self):
        observable = DoubleDifferentialJetCrossSection(
            bin_edges=np.array([100.0, 110.0, 120.0]), max_abs_rapidity=1.0
        )
        observable.fill(jets=[pseudo_jet(pt=105.0), pseudo_jet(pt=115.0), pseudo_jet(pt=118.0)], cluster=None)

        assert observable.to_dict()[Observable.VALUES_KEY] == [1.0, 2.0]

    def test_jets_outside_the_grid_are_dropped(self):
        observable = DoubleDifferentialJetCrossSection(
            bin_edges=np.array([100.0, 110.0]), max_abs_rapidity=1.0
        )
        observable.fill(jets=[pseudo_jet(pt=50.0), pseudo_jet(pt=105.0), pseudo_jet(pt=500.0)], cluster=None)

        assert observable.to_dict()[Observable.VALUES_KEY] == [1.0]


class TestDoubleDifferentialJetCrossSectionRebinning:

    FILLED_EDGES = np.array([100.0, 110.0, 120.0, 130.0, 140.0])

    def test_sums_whole_bins_onto_coarser_edges(self):
        counts = np.array([1.0, 2.0, 3.0, 4.0])

        rebinned = DoubleDifferentialJetCrossSection._rebin(
            counts, self.FILLED_EDGES, np.array([100.0, 120.0, 140.0])
        )

        assert rebinned.tolist() == [3.0, 7.0]

    def test_the_identity_rebinning_returns_the_counts_unchanged(self):
        counts = np.array([1.0, 2.0, 3.0, 4.0])

        rebinned = DoubleDifferentialJetCrossSection._rebin(counts, self.FILLED_EDGES, self.FILLED_EDGES)

        assert rebinned.tolist() == counts.tolist()

    def test_rejects_an_edge_that_falls_between_grid_edges(self):
        """The individual jet pT values are gone, so a partial bin cannot be reconstructed."""
        with pytest.raises(ValueError, match="does not lie on the grid"):
            DoubleDifferentialJetCrossSection._rebin(
                np.array([1.0, 2.0, 3.0, 4.0]), self.FILLED_EDGES, np.array([100.0, 115.0, 140.0])
            )

    def test_finalize_normalizes_by_bin_width_and_rapidity_interval(self):
        observable = DoubleDifferentialJetCrossSection(bin_edges=self.FILLED_EDGES, max_abs_rapidity=1.0)
        observable.fill(jets=[pseudo_jet(pt=105.0), pseudo_jet(pt=115.0)], cluster=None)
        observable.scale(4.0)

        saved = observable.to_dict()
        finalized = DoubleDifferentialJetCrossSection.finalize(
            saved[Observable.VALUES_KEY], np.array([100.0, 120.0]), saved[Observable.METADATA_KEY]
        )

        # 2 jets * 4.0 scale / (20 GeV bin width * 2.0 rapidity interval)
        assert finalized.tolist() == pytest.approx([0.2])

    def test_finalize_refuses_a_file_with_no_saved_grid(self):
        with pytest.raises(ValueError, match="individual jet pT values"):
            DoubleDifferentialJetCrossSection.finalize(
                [1.0], np.array([100.0, 110.0]),
                {DoubleDifferentialJetCrossSection.RAPIDITY_INTERVAL_KEY: 2.0,
                 DoubleDifferentialJetCrossSection.SCALE_FACTOR_KEY: 1.0},
            )


class TestEECBinningContract:

    BIN_EDGES = np.geomspace(0.01, 0.5, 11)

    def _filled_eec(self, **kwargs) -> EEC:
        observable = EEC(bin_edges=self.BIN_EDGES, pt_min=0.0, **kwargs)
        jet = pseudo_jet(pt=100.0)
        constituents = [
            pseudo_jet(pt=50.0, eta=0.0, phi=0.0, pythia_event_index=1, charged=True),
            pseudo_jet(pt=50.0, eta=0.1, phi=0.0, pythia_event_index=2, charged=True),
        ]

        class _Jet:
            def pt(self):
                return jet.pt()

            def constituents(self):
                return constituents

        observable.fill(jets=[_Jet()], cluster=None)
        return observable

    def test_finalize_serves_the_edges_it_was_filled_on(self):
        observable = self._filled_eec()
        saved = observable.to_dict()

        finalized = EEC.finalize(saved[Observable.VALUES_KEY], self.BIN_EDGES, saved[Observable.METADATA_KEY])

        assert len(finalized) == len(self.BIN_EDGES) - 1
        # Unity normalized: the integral over ΔR is one.
        assert float(np.sum(finalized * np.diff(self.BIN_EDGES))) == pytest.approx(1.0)

    def test_finalize_refuses_different_edges(self):
        """Unlike the cross-section, the EEC will not re-bin: the pairs are gone."""
        observable = self._filled_eec()
        saved = observable.to_dict()

        with pytest.raises(ValueError, match="was filled on"):
            EEC.finalize(saved[Observable.VALUES_KEY], np.geomspace(0.01, 0.5, 6),
                         saved[Observable.METADATA_KEY])

    def test_finalize_refuses_the_same_range_with_a_different_count(self):
        observable = self._filled_eec()
        saved = observable.to_dict()

        with pytest.raises(ValueError, match="was filled on"):
            EEC.finalize(saved[Observable.VALUES_KEY], np.geomspace(0.01, 0.5, 12),
                         saved[Observable.METADATA_KEY])

    def test_finalize_refuses_a_file_with_no_saved_edges(self):
        with pytest.raises(ValueError, match="raw"):
            EEC.finalize([1.0], self.BIN_EDGES, {EEC.W_PAIRS_KEY: 1.0, EEC.N_JETS_KEY: 1})

    def test_scale_is_a_no_op_because_the_eec_is_self_normalized(self):
        observable = self._filled_eec()
        before = list(observable.to_dict()[Observable.VALUES_KEY])

        observable.scale(1234.5)

        assert observable.to_dict()[Observable.VALUES_KEY] == before

    def test_charged_only_drops_neutral_constituents(self):
        observable = EEC(bin_edges=self.BIN_EDGES, pt_min=0.0, charged_only=True)

        class _Jet:
            def pt(self):
                return 100.0

            def constituents(self):
                return [
                    pseudo_jet(pt=50.0, eta=0.0, pythia_event_index=1, charged=True),
                    pseudo_jet(pt=50.0, eta=0.1, pythia_event_index=2, charged=False),
                ]

        observable.fill(jets=[_Jet()], cluster=None)

        # Only one charged constituent survives, so there is no pair to accumulate.
        assert observable.to_dict()[Observable.METADATA_KEY][EEC.W_PAIRS_KEY] == 0.0


class TestEECNormalizationConventions:

    def test_per_jet_conversion_uses_the_ordered_pair_factor(self):
        metadata = {EEC.W_PAIRS_KEY: 8.0, EEC.N_JETS_KEY: 4}
        shape = np.array([1.0, 2.0])

        converted = EEC.to_per_jet_normalized(shape, metadata)

        assert converted.tolist() == pytest.approx([4.0, 8.0])

    def test_normalization_denominator_switches_with_the_convention(self):
        metadata = {EEC.W_PAIRS_KEY: 8.0, EEC.N_JETS_KEY: 4}

        assert EEC.normalization_denominator(metadata, per_jet_normalized=False) == 8.0
        assert EEC.normalization_denominator(metadata, per_jet_normalized=True) == 4.0


class _StubJet:
    """
    Stands in for a reconstructed jet: the groomed radius only ever asks a jet for its constituents, which it
    reclusters itself, so a real ``ClusterSequence`` is not needed to exercise the grooming.
    """

    def __init__(self, constituents) -> None:
        self._constituents = list(constituents)

    def constituents(self):
        return tuple(self._constituents)


def _groomed(bin_edges, constituents, n_jets: int = 1, **kwargs) -> GroomedRadius:
    """Fill a GroomedRadius with ``n_jets`` identical jets built from ``constituents``."""
    observable = GroomedRadius(bin_edges=bin_edges, **kwargs)
    observable.fill(jets=[_StubJet(constituents) for _ in range(n_jets)], cluster=None)

    return observable


class TestGroomedRadiusConstruction:

    @pytest.mark.parametrize("z_cut", [0.0, -0.1, 0.5, 0.6])
    def test_rejects_a_momentum_threshold_z_never_reaches(self, z_cut):
        with pytest.raises(ValueError, match=r"z_cut must lie in \(0, 0.5\)"):
            GroomedRadius(bin_edges=np.geomspace(0.01, 0.4, 5), z_cut=z_cut)

    def test_rejects_a_non_zero_beta_with_no_radius_to_normalize_the_angle_by(self):
        with pytest.raises(ValueError, match="jet radius is required"):
            GroomedRadius(bin_edges=np.geomspace(0.01, 0.4, 5), beta=1.0)

    def test_accepts_a_non_zero_beta_with_a_radius(self):
        observable = GroomedRadius(bin_edges=np.geomspace(0.01, 0.4, 5), beta=1.0, radius=0.4)

        assert observable.identifier is ObservableIdentifier.GROOMED_RADIUS


class TestGroomedRadiusGrooming:

    BIN_EDGES = np.array([0.05, 0.2, 0.3, 0.6])

    # A symmetric pair, z = 0.5, separated by ΔR = 0.3 in rapidity-azimuth.
    SYMMETRIC = (
        pseudo_jet(pt=60.0, eta=0.0, phi=0.0, pythia_event_index=1),
        pseudo_jet(pt=60.0, eta=0.3, phi=0.0, pythia_event_index=2),
    )

    def test_a_passing_splitting_lands_in_its_bin(self):
        saved = _groomed(self.BIN_EDGES, self.SYMMETRIC).to_dict()

        assert saved[Observable.VALUES_KEY] == [0.0, 1.0, 0.0]
        assert saved[Observable.METADATA_KEY][GroomedRadius.N_JETS_KEY] == 1
        assert saved[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY] == 0

    def test_a_splitting_below_z_cut_leaves_the_jet_single_prong(self):
        """z = 10 / 110 is under the 0.2 threshold, so the jet has no groomed angle to bin at all."""
        constituents = (
            pseudo_jet(pt=100.0, eta=0.0, phi=0.0, pythia_event_index=1),
            pseudo_jet(pt=10.0, eta=0.3, phi=0.0, pythia_event_index=2),
        )

        saved = _groomed(self.BIN_EDGES, constituents).to_dict()

        assert saved[Observable.VALUES_KEY] == [0.0, 0.0, 0.0]
        assert saved[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY] == 1
        assert GroomedRadius.single_prong_fraction(saved[Observable.METADATA_KEY]) == pytest.approx(1.0)

    def test_a_single_constituent_jet_is_single_prong(self):
        saved = _groomed(self.BIN_EDGES, self.SYMMETRIC[:1]).to_dict()

        assert saved[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY] == 1

    def test_a_splitting_outside_the_binned_range_is_filled_but_not_binned(self):
        """It is neither a bin entry nor single-prong: the jet groomed, its angle just fell off the grid."""
        constituents = (
            pseudo_jet(pt=60.0, eta=0.0, phi=0.0, pythia_event_index=1),
            pseudo_jet(pt=60.0, eta=0.01, phi=0.0, pythia_event_index=2),
        )

        metadata = _groomed(self.BIN_EDGES, constituents).to_dict()[Observable.METADATA_KEY]

        assert metadata[GroomedRadius.N_JETS_KEY] == 1
        assert metadata[GroomedRadius.N_SINGLE_PRONG_KEY] == 0
        assert metadata[GroomedRadius.ITERATED_VALUES_KEY] == [0.0, 0.0, 0.0]

    def test_only_the_first_passing_splitting_is_the_groomed_radius(self):
        """
        Three particles give a tree with two passing splittings on the harder branch: the wide one, at
        ΔR ≈ 0.45, is r_g, and the narrow one at ΔR = 0.1 is the next iterated Soft Drop entry.
        """
        constituents = (
            pseudo_jet(pt=50.0, eta=0.0, phi=0.0, pythia_event_index=1),
            pseudo_jet(pt=50.0, eta=0.1, phi=0.0, pythia_event_index=2),
            pseudo_jet(pt=50.0, eta=0.5, phi=0.0, pythia_event_index=3),
        )

        saved = _groomed(self.BIN_EDGES, constituents).to_dict()
        metadata = saved[Observable.METADATA_KEY]

        assert saved[Observable.VALUES_KEY] == [0.0, 0.0, 1.0]
        assert metadata[GroomedRadius.ITERATED_VALUES_KEY] == [1.0, 0.0, 1.0]
        assert metadata[GroomedRadius.N_SPLITTINGS_KEY] == 2

    def test_pt_min_filters_constituents_before_the_reclustering(self):
        constituents = (
            pseudo_jet(pt=60.0, eta=0.0, phi=0.0, pythia_event_index=1),
            pseudo_jet(pt=0.5, eta=0.3, phi=0.0, pythia_event_index=2),
        )

        metadata = _groomed(self.BIN_EDGES, constituents, pt_min=1.0).to_dict()[Observable.METADATA_KEY]

        assert metadata[GroomedRadius.N_SINGLE_PRONG_KEY] == 1

    def test_charged_only_changes_the_grooming_rather_than_the_pairs(self):
        constituents = (
            pseudo_jet(pt=60.0, eta=0.0, phi=0.0, pythia_event_index=1, charged=True),
            pseudo_jet(pt=60.0, eta=0.3, phi=0.0, pythia_event_index=2, charged=False),
        )

        with_neutrals = _groomed(self.BIN_EDGES, constituents).to_dict()
        charged_only = _groomed(self.BIN_EDGES, constituents, charged_only=True).to_dict()

        assert with_neutrals[Observable.VALUES_KEY] == [0.0, 1.0, 0.0]
        assert charged_only[Observable.VALUES_KEY] == [0.0, 0.0, 0.0]
        assert charged_only[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY] == 1

    def test_a_non_zero_beta_loosens_the_threshold_at_small_angles(self):
        """z = 0.1 fails the bare z_cut, but passes 0.2 * (0.04 / 0.4) once β = 1 weights the angle in."""
        bin_edges = np.array([0.01, 0.1])
        constituents = (
            pseudo_jet(pt=90.0, eta=0.0, phi=0.0, pythia_event_index=1),
            pseudo_jet(pt=10.0, eta=0.04, phi=0.0, pythia_event_index=2),
        )

        at_beta_zero = _groomed(bin_edges, constituents).to_dict()
        at_beta_one = _groomed(bin_edges, constituents, beta=1.0, radius=0.4).to_dict()

        assert at_beta_zero[Observable.VALUES_KEY] == [0.0]
        assert at_beta_zero[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY] == 1
        assert at_beta_one[Observable.VALUES_KEY] == [1.0]

    def test_pseudorapidity_and_rapidity_give_different_angles_for_massive_subjets(self):
        """Δy and Δη coincide only for massless prongs, and r_g is published in rapidity by default."""
        bin_edges = np.array([0.4, 0.8, 1.6])
        constituents = (
            massive_pseudo_jet(pt=20.0, eta=0.6, phi=0.0, mass=40.0),
            massive_pseudo_jet(pt=20.0, eta=-0.6, phi=0.0, mass=40.0),
        )

        in_rapidity = _groomed(bin_edges, constituents).to_dict()
        in_pseudorapidity = _groomed(bin_edges, constituents, use_pseudorapidity=True).to_dict()

        assert in_rapidity[Observable.VALUES_KEY] == [1.0, 0.0]
        assert in_pseudorapidity[Observable.VALUES_KEY] == [0.0, 1.0]


class TestGroomedRadiusNormalization:

    BIN_EDGES = np.array([0.05, 0.2, 0.3, 0.6])

    SYMMETRIC = (
        pseudo_jet(pt=60.0, eta=0.0, phi=0.0, pythia_event_index=1),
        pseudo_jet(pt=60.0, eta=0.3, phi=0.0, pythia_event_index=2),
    )
    ASYMMETRIC = (
        pseudo_jet(pt=100.0, eta=0.0, phi=0.0, pythia_event_index=1),
        pseudo_jet(pt=10.0, eta=0.3, phi=0.0, pythia_event_index=2),
    )

    def test_finalize_divides_by_the_jet_count_and_the_bin_width(self):
        saved = _groomed(self.BIN_EDGES, self.SYMMETRIC, n_jets=4).to_dict()

        finalized = GroomedRadius.finalize(
            saved[Observable.VALUES_KEY], self.BIN_EDGES, saved[Observable.METADATA_KEY]
        )

        # 4 jets in the 0.2-0.3 bin: 4 / 4 jets / 0.1 wide.
        assert finalized.tolist() == pytest.approx([0.0, 10.0, 0.0])

    def test_the_integral_and_the_single_prong_fraction_account_for_every_jet(self):
        """
        N_jets counts single-prong jets too, so the two readings add up instead of each normalizing to one.
        """
        observable = GroomedRadius(bin_edges=self.BIN_EDGES)
        observable.fill(jets=[_StubJet(self.SYMMETRIC), _StubJet(self.ASYMMETRIC)], cluster=None)

        saved = observable.to_dict()
        metadata = saved[Observable.METADATA_KEY]
        shape = GroomedRadius.finalize(saved[Observable.VALUES_KEY], self.BIN_EDGES, metadata)

        integral = float(np.sum(shape * np.diff(self.BIN_EDGES)))

        assert integral == pytest.approx(0.5)
        assert GroomedRadius.single_prong_fraction(metadata) == pytest.approx(0.5)
        assert integral + GroomedRadius.single_prong_fraction(metadata) == pytest.approx(1.0)

    def test_finalize_iterated_counts_splittings_rather_than_jets(self):
        constituents = (
            pseudo_jet(pt=50.0, eta=0.0, phi=0.0, pythia_event_index=1),
            pseudo_jet(pt=50.0, eta=0.1, phi=0.0, pythia_event_index=2),
            pseudo_jet(pt=50.0, eta=0.5, phi=0.0, pythia_event_index=3),
        )

        metadata = _groomed(self.BIN_EDGES, constituents).to_dict()[Observable.METADATA_KEY]
        iterated = GroomedRadius.finalize_iterated(self.BIN_EDGES, metadata)

        # Both passing splittings of the one jet, so the integral is the mean count per jet, not a fraction.
        assert float(np.sum(iterated * np.diff(self.BIN_EDGES))) == pytest.approx(2.0)

    @pytest.mark.parametrize("requested", [np.array([0.05, 0.3, 0.6]), np.array([0.05, 0.2, 0.3, 0.7])])
    def test_finalize_refuses_edges_other_than_the_ones_filled(self, requested):
        """Even the coarsening the cross section allows is refused: the r_g values are gone."""
        saved = _groomed(self.BIN_EDGES, self.SYMMETRIC).to_dict()

        with pytest.raises(ValueError, match="was filled on"):
            GroomedRadius.finalize(saved[Observable.VALUES_KEY], requested, saved[Observable.METADATA_KEY])

    def test_scale_is_a_no_op_because_the_distribution_is_per_jet_normalized(self):
        observable = _groomed(self.BIN_EDGES, self.SYMMETRIC)
        before = list(observable.to_dict()[Observable.VALUES_KEY])

        observable.scale(1234.5)

        assert observable.to_dict()[Observable.VALUES_KEY] == before

    def test_an_empty_run_normalizes_to_zero_rather_than_dividing_by_zero(self):
        observable = GroomedRadius(bin_edges=self.BIN_EDGES)
        saved = observable.to_dict()

        finalized = GroomedRadius.finalize(
            saved[Observable.VALUES_KEY], self.BIN_EDGES, saved[Observable.METADATA_KEY]
        )

        assert finalized.tolist() == [0.0, 0.0, 0.0]
        assert GroomedRadius.single_prong_fraction(saved[Observable.METADATA_KEY]) == 0.0

    def test_the_normalization_denominator_is_the_jet_count(self):
        saved = _groomed(self.BIN_EDGES, self.SYMMETRIC, n_jets=3).to_dict()

        assert GroomedRadius.normalization_denominator(saved[Observable.METADATA_KEY]) == 3.0
