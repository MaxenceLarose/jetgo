"""
    @Title:             Groomed jet radius, split by jet flavor.

    @Description:       Measures the groomed radius r_g of anti-kT R = 0.4 jets and the quark fraction in
                        every r_g bin, on the sample and the binning of ATLAS's groomed-radius measurement
                        at 5.02 TeV (arXiv:2211.11470).

                        Grooming is what makes this run a different sample rather than a different reading of
                        an existing one. r_g is built from a jet's own constituents, so it is defined by the
                        particles that went into the jet: a charged-particle-only run would groom a different
                        tree and report a different angle. ATLAS's jets are built from all stable particles
                        at particle level, and matching that is the point of the configuration below.

                        The second half reads the file back and writes the quark fraction per r_g bin, which
                        is the one ingredient a vacuum simulation has to supply to an analysis of the
                        measured suppression: the jets that fail the grooming are a category of their own
                        there, so their fraction is saved beside the binned ones rather than inside them.
"""

import json

import numpy as np

from jetgo.observables import GroomedRadius
from jetgo.observables.base import Observable
from jetgo.observables.identifier import ObservableIdentifier
from jetgo.simulation import EventGenerator, JetFinder, ParticleSelector, Simulator
from jetgo.taggers import DescendancyTracing
from jetgo.taggers.flavor import JetFlavor
from jetgo.taggers.identifier import JetFlavorTaggerIdentifier

OUTPUT_PATH = "groomed_radius.json"
FRACTION_PATH = "quark_fractions.npz"

# ATLAS publishes <r_g> per bin rather than the edges. These are twelve bins uniform in ln(r_g), of ratio
# 1.5139, ending at the jet radius, the grid on which every published mean falls at the same fraction of its
# own bin in log -- i.e. reconstructed from the measurement, not quoted by it.
BIN_EDGES = np.array([
    0.002760, 0.004178, 0.006325, 0.009576, 0.014497, 0.021947,
    0.033226, 0.050301, 0.076150, 0.115284, 0.174528, 0.264218, 0.400000,
])

# Enough to see the distribution take shape. The narrowest bins are the expensive ones: the lowest holds well
# under a percent of the groomed jets, so a quark fraction good to a percent *everywhere* needs of order a
# million events, not the twenty thousand below.
N_EVENTS = 20_000

if __name__ == "__main__":
    # ---------------------------------------------------------------------------------------------------- #
    #                                              The run                                                  #
    # ---------------------------------------------------------------------------------------------------- #
    simulator = Simulator(
        event_generator=EventGenerator(
            beam_1=2212,
            beam_2=2212,
            sqrt_s=5020,
            # Wide enough around the 158-200 GeV jet window that neither edge is sculpted by the p̂T cut.
            pt_min=110,
            pt_max=260,
            random_seed=42,
        ),
        jet_finder=JetFinder(radius=0.4, pt_min=158, pt_max=200, max_abs_rapidity=2.1),
        # All stable particles, charged and neutral alike, which is ATLAS's particle-level definition. The
        # acceptance exceeds the jet one by the jet radius, so no particle that could belong to an accepted
        # jet is dropped before clustering.
        particle_selector=ParticleSelector(max_abs_rapidity=2.5),
    )

    simulator.simulate(
        n_events=N_EVENTS,
        # z_cut = 0.2, beta = 0: the measurement's grooming, where the Soft Drop condition is a bare
        # z > z_cut with no angular factor, and r_g is the rapidity-azimuth separation of the two subjets.
        observables=GroomedRadius(bin_edges=BIN_EDGES, z_cut=0.2, beta=0.0),
        # Rapidity throughout, matching both the |y| < 2.1 jet acceptance and r_g itself.
        jet_flavor_taggers=DescendancyTracing(delta_r_max=0.4, use_pseudorapidity=False),
        output_path=OUTPUT_PATH,
        verbose=True,
    )

    # ---------------------------------------------------------------------------------------------------- #
    #                                          Reading it back                                              #
    # ---------------------------------------------------------------------------------------------------- #
    histograms = json.loads(open(OUTPUT_PATH).read())[ObservableIdentifier.GROOMED_RADIUS]["histograms"]

    inclusive = histograms["inclusive"]
    shape = GroomedRadius.finalize(
        inclusive[Observable.VALUES_KEY], BIN_EDGES, inclusive[Observable.METADATA_KEY]
    )
    single_prong = GroomedRadius.single_prong_fraction(inclusive[Observable.METADATA_KEY])

    print(f"\njets filled:            {inclusive[Observable.METADATA_KEY][GroomedRadius.N_JETS_KEY]}")
    print(f"single-prong fraction:  {single_prong:.3%}   (ATLAS: under 4% at particle level)")
    print(f"groomed and in range:   {float(np.sum(shape * np.diff(BIN_EDGES))):.3%}")

    # The quark fraction per bin is a ratio of tagged jet counts, so it is read off the raw histograms rather
    # than off the normalized shapes: each flavor's own jet count would otherwise divide out of the ratio.
    quark, gluon = (
        histograms[JetFlavorTaggerIdentifier.DESCENDANCY_TRACING][flavor]
        for flavor in (JetFlavor.QUARK, JetFlavor.GLUON)
    )

    quark_counts = np.asarray(quark[Observable.VALUES_KEY], dtype=float)
    gluon_counts = np.asarray(gluon[Observable.VALUES_KEY], dtype=float)
    tagged = quark_counts + gluon_counts

    # A bin no tagged jet reached has no fraction to report, and must not be read as a quark-free one.
    binned_fraction = np.divide(quark_counts, tagged, out=np.full_like(tagged, np.nan), where=tagged > 0)

    quark_single_prong = quark[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY]
    gluon_single_prong = gluon[Observable.METADATA_KEY][GroomedRadius.N_SINGLE_PRONG_KEY]
    single_prong_total = quark_single_prong + gluon_single_prong
    single_prong_fraction = quark_single_prong / single_prong_total if single_prong_total else np.nan

    print("\n   r_g bin          tagged jets   f_q")
    for low, high, count, fraction in zip(BIN_EDGES[:-1], BIN_EDGES[1:], tagged, binned_fraction):
        print(f"  {low:.5f} - {high:.5f}   {count:9.0f}   {fraction:.3f}")
    print(f"  single-prong         {single_prong_total:9.0f}   {single_prong_fraction:.3f}")

    np.savez(FRACTION_PATH, binned=binned_fraction, single_prong=single_prong_fraction)
    print(f"\nWrote {FRACTION_PATH}: the twelve binned fractions, in edge order, plus the single-prong one.")

    print("\nQuark jets dominate the narrow bins and gluon jets the wide ones: a gluon radiates more, so it")
    print("is likelier to carry a hard, wide-angle splitting that survives the grooming.")
