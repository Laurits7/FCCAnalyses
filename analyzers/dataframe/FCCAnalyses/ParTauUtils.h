#ifndef PARTAUUTILS_ANALYZERS_H
#define PARTAUUTILS_ANALYZERS_H

#include "Math/Vector4D.h"
#include "ROOT/RVec.hxx"
#include "TRandom3.h"
#include "edm4hep/MCParticleData.h"
#include "fastjet/JetDefinition.hh"
#include "edm4hep/ReconstructedParticle.h"
#include <vector>
#include "ONNXRuntime/WeaverInterface.h"


namespace FCCAnalyses {
    namespace ParTauUtils {
        namespace rv = ROOT::VecOps;
        using FCCAnalysesJetConstituentsData = rv::RVec<float>;
        using FCCAnalysesJetConstituents = rv::RVec<edm4hep::ReconstructedParticleData>;

        rv::RVec<FCCAnalysesJetConstituentsData> get_log_e(const rv::RVec<FCCAnalysesJetConstituents>&);
        rv::RVec<FCCAnalysesJetConstituentsData> get_log_pt(const rv::RVec<FCCAnalysesJetConstituents>&);

        rv::RVec<FCCAnalysesJetConstituentsData> get_dEta(
            const rv::RVec<fastjet::PseudoJet>& jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jet_constituents);

        rv::RVec<FCCAnalysesJetConstituentsData> get_dPhi(
            const rv::RVec<fastjet::PseudoJet>& jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jet_constituents);

        rv::RVec<FCCAnalysesJetConstituentsData> get_deltaR(
            const rv::RVec<fastjet::PseudoJet>& jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jet_constituents);

        rv::RVec<FCCAnalysesJetConstituentsData> get_ptrel_log(
            const rv::RVec<fastjet::PseudoJet>& jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jcs);

        rv::RVec<FCCAnalysesJetConstituentsData> get_erel_log(
            const rv::RVec<fastjet::PseudoJet>& jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jcs);

        FCCAnalysesJetConstituents get_jet_constituents(const rv::RVec<FCCAnalysesJetConstituents>&, int);
        rv::RVec<FCCAnalysesJetConstituentsData> get_px(const rv::RVec<FCCAnalysesJetConstituents>&);
        rv::RVec<FCCAnalysesJetConstituentsData> get_py(const rv::RVec<FCCAnalysesJetConstituents>&);
        rv::RVec<FCCAnalysesJetConstituentsData> get_pz(const rv::RVec<FCCAnalysesJetConstituents>&);
        rv::RVec<FCCAnalysesJetConstituentsData> get_mass(const rv::RVec<FCCAnalysesJetConstituents>&);
        rv::RVec<bool> get_mask(const rv::RVec<FCCAnalysesJetConstituents>&);

    } // namespace ParTauUtils
} // namespace FCCAnalyses
#endif
