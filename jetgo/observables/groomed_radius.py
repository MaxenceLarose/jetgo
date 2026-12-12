"""
    @file:              groomed_radius.py
    @Author:            Maxence Larose

    @Creation Date:     12/2026
    @Last modification: 12/2026

    @Description:       This file defines the GroomedRadius observable, the opening angle r_g of the hardest
                        splitting a jet retains once it has been groomed.

                        A jet's constituents carry no record of the shower that produced them, but reclustering
                        them with the Cambridge-Aachen algorithm rebuilds an angular-ordered tree whose
                        splittings can be read back one at a time. Walking that tree from the top down the
                        harder branch and stopping at the first splitting that passes the Soft Drop condition

                            z = min(pT_1, pT_2) / (pT_1 + pT_2) > z_cut * (ΔR_12 / R)^β

                        discards the soft, wide-angle radiation the jet picked up along the way and leaves the
                        one splitting that is perturbatively meaningful. Its angular separation is r_g. At
                        β = 0, which is what the measurements this observable exists for use, the condition
                        carries no angular factor at all and is a bare z > z_cut (the modified Mass Drop
                        Tagger).

                        Some jets have no such splitting: every branching in their tree is too asymmetric to
                        pass, or they have a single constituent to begin with. They are not a bin of the r_g
                        distribution -- there is no angle to report -- so they are counted separately, as the
                        *single-prong* category the measurements quote on its own. The histogram and that
                        counter together account for every jet filled, up to the jets whose r_g falls outside
                        the binned range.

                        Alongside the r_g histogram, the same walk accumulates a second one over *every*
                        splitting that passes the condition on the harder branch, not just the first -- the
                        iterated Soft Drop sequence. It costs nothing at fill time, being the same tree walk
                        carried to its end, and it is what answers whether a result depends on resolving only
                        the hardest splitting of a jet or its whole primary branch. Which of the two a given
                        analysis should use is a physics question, not a question about the simulation, so both
                        are saved and neither is called the right one here. The secondary branches that Soft
                        Drop discarded are not followed: they are the radiation grooming exists to remove.
"""

from typing import Dict, List, Optional

import fastjet as fj
import numpy as np

from .base import Observable
from .identifier import ObservableIdentifier
from ..kinematics import delta_r, is_charged


class GroomedRadius(Observable):
    """
    Distribution of the groomed jet radius r_g, the opening angle of the hardest splitting a jet retains after
    Soft Drop grooming.

    Each jet's constituents are reclustered with Cambridge-Aachen, and the resulting tree is declustered along
    its harder branch until a splitting satisfies

        z = min(pT_1, pT_2) / (pT_1 + pT_2) > z_cut * (ΔR_12 / R)^β,

    at which point r_g = ΔR_12, the rapidity-azimuth separation of the two subjets. Jets with no such
    splitting are counted as single-prong rather than binned (see ``single_prong_fraction``).
    """

    N_JETS_KEY = "n_jets"
    N_SINGLE_PRONG_KEY = "n_single_prong"
    N_SPLITTINGS_KEY = "n_splittings"
    # The iterated Soft Drop histogram: every passing splitting of the harder branch, not just the first.
    # Saved beside the r_g histogram rather than in place of it, on the same edges (see the module docstring).
    ITERATED_VALUES_KEY = "iterated_values"
    # The r_g edges the values were accumulated on, and what ``finalize`` checks the requested edges against.
    BIN_EDGES_KEY = "bin_edges"

    # Reclustering radius for the Cambridge-Aachen pass. Large enough that every constituent of any jet ends
    # up in a single tree, whatever the original jet radius was, so the walk always starts from one top node.
    RECLUSTERING_RADIUS = 999.0

    def __init__(
        self,
        bin_edges: np.ndarray,
        z_cut: float = 0.2,
        beta: float = 0.0,
        radius: Optional[float | int] = None,
        pt_min: float | int = 0,
        charged_only: bool = False,
        use_pseudorapidity: bool = False
    ) -> None:
        """
        Constructor for the GroomedRadius observable.

        Parameters
        ----------
        bin_edges : np.ndarray
            The r_g bin edges to accumulate the distribution on, ordinarily those of the measurement the run
            will be compared against. Required, as for every observable (see ``Observable``), and here also
            because the individual r_g values are not kept: these must be the edges the analysis will ask
            ``finalize`` for, since it raises rather than silently re-binning onto anything else.

            r_g = 0 is not a bin of this distribution. A jet with no splitting passing the grooming has no
            opening angle to report and is counted as single-prong instead, so the first edge should sit at
            the smallest angle the measurement resolves, not at zero.
        z_cut : float, default=0.2
            The Soft Drop momentum-sharing threshold. Must lie in (0, 0.5), since z is a minimum over the two
            subjets divided by their sum and so never exceeds 0.5: a threshold at or above it would leave
            every jet single-prong.
        beta : float, default=0.0
            The Soft Drop angular exponent β. The default of zero is the modified Mass Drop Tagger, where the
            condition reduces to a bare z > z_cut and the jet radius plays no part; it is what the groomed-jet
            measurements this observable targets use.
        radius : Optional[float | int]
            The jet radius R normalizing the angular factor (ΔR_12 / R)^β, which should be the radius the jets
            being filled were found with. Required when ``beta`` is non-zero and unused when it is zero, the
            factor being identically one there.
        pt_min : float | int, default=0
            Minimum constituent transverse momentum pT [GeV] for a particle to enter the reclustering.
        charged_only : bool, default=False
            If True, only charged constituents enter the reclustering.

            Unlike the same flag on the EEC, which only filters the pairs an already-built jet contributes,
            this one changes the grooming itself: the tree is rebuilt from a different set of particles, so
            which splitting passes first, and whether any does, both change. It is a different quantity, not a
            sub-selection of the same one, and a measurement made on charged-particle jets is the thing to
            match it against.
        use_pseudorapidity : bool, default=False
            If True, r_g is computed using the pseudorapidity η instead of the (true, mass-dependent) rapidity
            y, i.e. r_g = sqrt((Δη)² + (Δφ)²) instead of r_g = sqrt((Δy)² + (Δφ)²). The subjets a splitting
            separates are massive, so the two genuinely differ; measurements of r_g are ordinarily published
            in rapidity, which is the default here.

        Raises
        ------
        ValueError
            If ``z_cut`` is outside (0, 0.5), or if ``beta`` is non-zero and no ``radius`` was given to
            normalize the angular factor with.
        """
        if not 0.0 < z_cut < 0.5:
            raise ValueError(
                f"z_cut must lie in (0, 0.5), got {z_cut}. The momentum sharing z is a minimum over the two "
                f"subjets divided by their sum, so it never exceeds 0.5 and a threshold there or above would "
                f"leave every jet single-prong."
            )

        if beta != 0.0 and radius is None:
            raise ValueError(
                f"A jet radius is required to normalize the Soft Drop angular factor (ΔR_12 / R)^β when beta "
                f"is non-zero (got beta = {beta}). Pass the radius the jets being filled were found with, or "
                f"leave beta at zero, where the factor is identically one."
            )

        self._z_cut = z_cut
        self._beta = beta
        self._radius = radius
        self._pt_min = pt_min
        self._charged_only = charged_only
        self._use_pseudorapidity = use_pseudorapidity

        self._bin_edges = np.asarray(bin_edges, dtype=float)
        self._counts = np.zeros(len(self._bin_edges) - 1, dtype=float)
        self._iterated_counts = np.zeros(len(self._bin_edges) - 1, dtype=float)
        self._n_jets = 0
        self._n_single_prong = 0
        self._n_splittings = 0

    @property
    def identifier(self) -> ObservableIdentifier:
        """
        Identifier of the observable.

        Returns
        -------
        identifier : ObservableIdentifier
            Identifier of the observable.
        """
        return ObservableIdentifier.GROOMED_RADIUS

    def fill(
        self,
        jets: List[fj.PseudoJet],
        cluster: fj.ClusterSequence
    ) -> None:
        """
        Groom every reconstructed jet of one event and accumulate its r_g into the histogram.

        Each jet's constituents are filtered on pT and, optionally, charge, reclustered with
        Cambridge-Aachen, and declustered along the harder branch (see ``_passing_angles``). The first
        passing splitting's angle is the jet's r_g; every passing splitting, including that one, also enters
        the iterated Soft Drop histogram. A jet with no passing splitting is counted as single-prong, and one
        whose r_g falls outside the binned range is counted among the jets filled but lands in no bin.

        Parameters
        ----------
        jets : List[fj.PseudoJet]
            Reconstructed jets for this event.
        cluster : fj.ClusterSequence
            Cluster sequence for this event. Unused by this observable, which rebuilds its own.
        """
        for jet in jets:
            self._n_jets += 1

            angles = self._passing_angles(jet)

            if not angles:
                self._n_single_prong += 1
                continue

            self._n_splittings += len(angles)
            self._accumulate(self._counts, angles[0])

            for angle in angles:
                self._accumulate(self._iterated_counts, angle)

    def scale(self, scale_factor: float | int) -> None:
        """
        The groomed radius distribution is normalized per jet (see ``finalize``) and is therefore independent
        of the event normalization. Consequently, this method intentionally performs no operation.

        Parameters
        ----------
        scale_factor : float | int
            Multiplicative scale factor. Ignored.
        """
        pass

    @classmethod
    def finalize(cls, values: List[float], bin_edges: np.ndarray, metadata: Dict) -> np.ndarray:
        """
        Normalize the accumulated r_g histogram into the per-jet distribution (1 / N_jets) dN / dr_g, by
        dividing by the number of jets filled and by each bin's width in r_g.

        N_jets counts every jet the observable was filled with, single-prong ones included, so that the
        integral of the result over the binned range is the fraction of jets that groomed to a splitting
        inside it. What is missing from unity is the single-prong fraction (see ``single_prong_fraction``)
        plus the jets whose r_g fell outside the range -- and not an arbitrary normalization, which is what
        makes the two readable together.

        Parameters
        ----------
        values : List[float]
            The jet count per r_g bin.
        bin_edges : np.ndarray
            The bin edges the result is wanted on, which must be the ones the observable was filled with.
        metadata : Dict
            This observable's saved metadata, must contain ``N_JETS_KEY`` and ``BIN_EDGES_KEY``.

        Returns
        -------
        np.ndarray
            (1 / N_jets) dN / dr_g, one value per bin.

        Raises
        ------
        ValueError
            If the requested edges are not the ones the observable was filled on. The individual r_g values
            are not kept, so a different binning -- even a coarser one that happened to fall on these edges --
            is refused rather than approximated, exactly as for the EEC.
        """
        return cls._normalize(values, bin_edges, metadata)

    @classmethod
    def finalize_iterated(cls, bin_edges: np.ndarray, metadata: Dict) -> np.ndarray:
        """
        Normalize the iterated Soft Drop histogram the same way ``finalize`` normalizes the r_g one, into
        (1 / N_jets) dN_splittings / dr_g over every passing splitting of the harder branch.

        Its integral over the binned range is the mean number of passing splittings per jet inside that
        range, not a fraction of jets: a jet contributes once per splitting it retains. Unlike ``finalize``,
        it reads its values out of the metadata, where the second histogram is saved.

        Parameters
        ----------
        bin_edges : np.ndarray
            The bin edges the result is wanted on, which must be the ones the observable was filled with.
        metadata : Dict
            This observable's saved metadata, must contain ``ITERATED_VALUES_KEY``, ``N_JETS_KEY`` and
            ``BIN_EDGES_KEY``.

        Returns
        -------
        np.ndarray
            (1 / N_jets) dN_splittings / dr_g, one value per bin.
        """
        return cls._normalize(metadata[cls.ITERATED_VALUES_KEY], bin_edges, metadata)

    @classmethod
    def single_prong_fraction(cls, metadata: Dict) -> float:
        """
        The fraction of jets with no splitting passing the grooming, which the r_g histogram does not hold.

        These jets have no opening angle to bin, and measurements quote them as a category of their own
        rather than as an r_g bin, so this is the companion to ``finalize`` rather than a value inside it.

        Parameters
        ----------
        metadata : Dict
            This observable's saved metadata, must contain ``N_SINGLE_PRONG_KEY`` and ``N_JETS_KEY``.

        Returns
        -------
        float
            N_single_prong / N_jets, or 0.0 if no jet was filled.
        """
        n_jets = metadata[cls.N_JETS_KEY]

        return float(metadata[cls.N_SINGLE_PRONG_KEY]) / n_jets if n_jets else 0.0

    @classmethod
    def normalization_denominator(cls, metadata: Dict) -> float:
        """
        The quantity this convention divides by to turn binned jet counts into a distribution, which is what
        a *flavor-summed* result must be recombined with.

        ``finalize`` divides by the number of jets filled, so for two flavors

            D_inclusive = (D_q * s_q + D_g * s_g) / (D_q + D_g)

        with D the value returned here and s the per-flavor distribution. Being a jet count, it is
        proportional to the flavor's cross section in the window, so weighting by cross section gives the
        same answer here -- unlike for the unity-normalized EEC, where it does not.

        Parameters
        ----------
        metadata : Dict
            This observable's saved metadata, must contain ``N_JETS_KEY``.

        Returns
        -------
        float
            The flavor's normalization denominator.
        """
        return float(metadata[cls.N_JETS_KEY])

    @classmethod
    def _normalize(cls, values: List[float], bin_edges: np.ndarray, metadata: Dict) -> np.ndarray:
        """
        Divide a histogram this observable filled by the number of jets filled and by each bin's width,
        after checking that the requested edges are the ones it was filled on.

        Parameters
        ----------
        values : List[float]
            A histogram on the filled edges, either the r_g one or the iterated Soft Drop one.
        bin_edges : np.ndarray
            The bin edges the result is wanted on.
        metadata : Dict
            This observable's saved metadata, must contain ``N_JETS_KEY`` and ``BIN_EDGES_KEY``.

        Returns
        -------
        np.ndarray
            The per-jet normalized histogram, one value per bin.

        Raises
        ------
        ValueError
            If the requested edges are not the ones the observable was filled on.
        """
        bin_edges = np.asarray(bin_edges, dtype=float)
        filled_edges = np.asarray(metadata[cls.BIN_EDGES_KEY], dtype=float)

        if filled_edges.shape != bin_edges.shape or not np.allclose(filled_edges, bin_edges):
            raise ValueError(
                f"This groomed radius was filled on {len(filled_edges) - 1} r_g bins spanning "
                f"[{filled_edges[0]:.6g}, {filled_edges[-1]:.6g}], but finalize was asked for "
                f"{len(bin_edges) - 1} bins spanning [{bin_edges[0]:.6g}, {bin_edges[-1]:.6g}]. The "
                f"individual r_g values are no longer there; regenerate against the requested edges."
            )

        n_jets = metadata[cls.N_JETS_KEY]
        counts = np.asarray(values, dtype=float)

        if not n_jets:
            return np.zeros_like(counts)

        return counts / n_jets / np.diff(bin_edges)

    def _accumulate(self, counts: np.ndarray, angle: float) -> None:
        """
        Add one splitting to its r_g bin, dropping it if it falls outside the binned range.

        Parameters
        ----------
        counts : np.ndarray
            The histogram to add to, either the r_g one or the iterated Soft Drop one.
        angle : float
            The splitting's angular separation r_g.
        """
        index = int(np.searchsorted(self._bin_edges, angle, side="right")) - 1

        if 0 <= index < len(counts):
            counts[index] += 1.0

    def _passing_angles(self, jet: fj.PseudoJet) -> List[float]:
        """
        Recluster one jet's constituents with Cambridge-Aachen and return the angular separation of every
        splitting of the harder branch that passes the Soft Drop condition, in declustering order.

        The first entry is the jet's r_g, and the whole list is its iterated Soft Drop sequence. An empty
        list means the jet is single-prong: either no splitting passed, or there was no splitting at all.

        At each node the two parents are ordered by pT and the harder one is followed, so the walk traces
        the primary branch of the tree. The branch Soft Drop rejected is not followed: it is the soft,
        wide-angle radiation grooming exists to discard.

        Parameters
        ----------
        jet : fj.PseudoJet
            A reconstructed jet, whose constituents the tree is rebuilt from.

        Returns
        -------
        List[float]
            The angular separation of each passing splitting, hardest-branch first.
        """
        constituents = [
            c for c in jet.constituents()
            if c.pt() > self._pt_min and (is_charged(c) or not self._charged_only)
        ]

        if len(constituents) < 2:
            return []

        # The list is deliberate: ``constituents()`` hands back a tuple, which this FastJet wrapper rejects.
        # The sequence must also stay referenced for as long as its jets are walked, hence a local.
        sequence = fj.ClusterSequence(
            constituents, fj.JetDefinition(fj.cambridge_algorithm, self.RECLUSTERING_RADIUS)
        )
        current = fj.sorted_by_pt(sequence.inclusive_jets())[0]

        angles: List[float] = []

        while True:
            harder, softer = fj.PseudoJet(), fj.PseudoJet()

            if not current.has_parents(harder, softer):
                return angles

            if harder.pt() < softer.pt():
                harder, softer = softer, harder

            angle = delta_r(harder, softer, self._use_pseudorapidity)
            z = softer.pt() / (harder.pt() + softer.pt())

            if z > self._soft_drop_threshold(angle):
                angles.append(angle)

            current = harder

    def _soft_drop_threshold(self, angle: float) -> float:
        """
        The momentum sharing a splitting at this angle must exceed to pass the grooming,
        z_cut * (ΔR_12 / R)^β.

        Parameters
        ----------
        angle : float
            The splitting's angular separation ΔR_12.

        Returns
        -------
        float
            The threshold on z. Simply ``z_cut`` when β = 0, where the angular factor is identically one.
        """
        if self._beta == 0.0:
            return self._z_cut

        return self._z_cut * (angle / self._radius) ** self._beta

    def _get_complementary_metadata(self) -> dict:
        """
        Return complementary metadata.

        Returns
        -------
        complementary_metadata : dict
            Additional metadata.
        """
        return {
            self.N_JETS_KEY: self._n_jets,
            self.N_SINGLE_PRONG_KEY: self._n_single_prong,
            self.N_SPLITTINGS_KEY: self._n_splittings,
            self.ITERATED_VALUES_KEY: self._iterated_counts.tolist(),
            self.BIN_EDGES_KEY: self._bin_edges.tolist(),
            "z_cut": self._z_cut,
            "beta": self._beta,
            "radius": self._radius,
            "charged_only": self._charged_only,
            "use_pseudorapidity": self._use_pseudorapidity,
        }

    def _get_binned_values(self) -> List[float]:
        """
        Return the jet count accumulated in each r_g bin so far.

        Returns
        -------
        List[float]
            The jet count per r_g bin.
        """
        return self._counts.tolist()
