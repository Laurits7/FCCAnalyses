#include "FCCAnalyses/ParTauUtils.h"
#include "FCCAnalyses/JetConstituentsUtils.h"
#include "FCCAnalyses/JetClusteringUtils.h"
#include "FCCAnalyses/ReconstructedParticle.h"
#include "FCCAnalyses/JetConstituentsUtils.h"
#include "Math/VectorUtil.h"


namespace FCCAnalyses {
    namespace ParTauUtils{

        auto cast_constituent = [](const auto &jcs, auto &&meth)
        {
            rv::RVec<FCCAnalysesJetConstituentsData> out;
            for (const auto &jc : jcs)
                out.emplace_back(meth(jc));
            return out;
        };

        rv::RVec<FCCAnalysesJetConstituentsData> get_log_pt(const rv::RVec<FCCAnalysesJetConstituents> &jcs) {
            auto pts = FCCAnalyses::JetConstituentsUtils::get_pt(jcs);   // get vector of pt
            auto log_pts = rv::Map(pts, [](const rv::RVec<float>& jet_pts){
                return rv::Map(jet_pts, [](float pt){ return std::log(pt); });
            });
            return log_pts;
        }

        rv::RVec<FCCAnalysesJetConstituentsData> get_log_e(const rv::RVec<FCCAnalysesJetConstituents> &jcs) {
            auto es = FCCAnalyses::JetConstituentsUtils::get_e(jcs);   // get vector of e
            auto log_es = rv::Map(es, [](const rv::RVec<float>& jet_es){
                return rv::Map(jet_es, [](float e){ return std::log(e); });
            });
            return log_es;
        }


        rv::RVec<FCCAnalysesJetConstituentsData> get_erel_log(
            const rv::RVec<fastjet::PseudoJet> &jets,
            const rv::RVec<FCCAnalysesJetConstituents> &jcs
        ) {
            rv::RVec<FCCAnalysesJetConstituentsData> out;
            for (size_t i = 0; i < jets.size(); ++i) {
                auto &jet_csts = out.emplace_back();
                float e_jet = jets.at(i).E();
                auto csts = FCCAnalyses::JetConstituentsUtils::get_jet_constituents(jcs, i);
                for (const auto &jc : csts) {
                    float val = (e_jet > 0.) ? jc.energy / e_jet : 1.;
                    float erel_log = float(std::log10(val));
                    jet_csts.emplace_back(erel_log);
                }
            }
            return out;
        }


        rv::RVec<FCCAnalysesJetConstituentsData> get_ptrel_log(
            const rv::RVec<fastjet::PseudoJet> &jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jcs
        ) {

            rv::RVec<FCCAnalysesJetConstituentsData> out;
            for (size_t i = 0; i < jets.size(); ++i) {
                auto &jet_csts = out.emplace_back();
                const auto &jet = jets.at(i);
                float pt_jet = std::sqrt(jet.px()*jet.px() + jet.py()*jet.py());;
                auto csts = FCCAnalyses::JetConstituentsUtils::get_jet_constituents(jcs, i);
                for (const auto &jc : csts) {
                    float jc_pt = std::sqrt(jc.momentum.x*jc.momentum.x + jc.momentum.y*jc.momentum.y);
                    float val = (pt_jet > 0.) ? jc_pt / pt_jet : 1.;
                    float ptrel_log = float(std::log10(val));
                    jet_csts.emplace_back(ptrel_log);
                }
            }
            return out;
        }


        rv::RVec<FCCAnalysesJetConstituentsData> get_dEta(
            const rv::RVec<fastjet::PseudoJet> &jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jcs
        ) {

            rv::RVec<FCCAnalysesJetConstituentsData> out;
            for (size_t i = 0; i < jets.size(); ++i) {
                auto &jet_csts = out.emplace_back();
                const auto &jet = jets.at(i);
                TLorentzVector lv;
                auto csts = FCCAnalyses::JetConstituentsUtils::get_jet_constituents(jcs, i);
                for (const auto &jc : csts) {
                    lv.SetPtEtaPhiM(jc.momentum.x, jc.momentum.y, jc.momentum.z, jc.mass);
                    float dEta = lv.Eta() - jet.eta();
                    jet_csts.emplace_back(dEta);
                }
            }
            return out;
        }


        rv::RVec<FCCAnalysesJetConstituentsData> get_dPhi(
            const rv::RVec<fastjet::PseudoJet> &jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jcs
        ) {

            rv::RVec<FCCAnalysesJetConstituentsData> out;
            for (size_t i = 0; i < jets.size(); ++i) {
                auto &jet_csts = out.emplace_back();
                const auto &jet = jets.at(i);
                TLorentzVector lv;
                auto csts = FCCAnalyses::JetConstituentsUtils::get_jet_constituents(jcs, i);
                for (const auto &jc : csts) {
                    lv.SetPtEtaPhiM(jc.momentum.x, jc.momentum.y, jc.momentum.z, jc.mass);
                    float dPhi = ROOT::Math::VectorUtil::Phi_mpi_pi(lv.Phi() - jet.phi());
                    jet_csts.emplace_back(dPhi);
                }
            }
            return out;
        }


        rv::RVec<FCCAnalysesJetConstituentsData> get_deltaR(
            const rv::RVec<fastjet::PseudoJet> &jets,
            const rv::RVec<FCCAnalysesJetConstituents>& jcs
        ) {

            rv::RVec<FCCAnalysesJetConstituentsData> out;
            for (size_t i = 0; i < jets.size(); ++i) {
                auto &jet_csts = out.emplace_back();
                const auto &jet = jets.at(i);
                TLorentzVector lv;
                auto csts = FCCAnalyses::JetConstituentsUtils::get_jet_constituents(jcs, i);
                for (const auto &jc : csts) {
                    lv.SetPtEtaPhiM(jc.momentum.x, jc.momentum.y, jc.momentum.z, jc.mass);
                    float dPhi = ROOT::Math::VectorUtil::Phi_mpi_pi(lv.Phi() - jet.phi());
                    float dEta = lv.Eta() - jet.eta();
                    float deltaR = sqrt(dEta*dEta+dPhi*dPhi);
                    jet_csts.emplace_back(deltaR);
                }
            }
            return out;
        }


    rv::RVec<FCCAnalysesJetConstituentsData> get_px(const rv::RVec<FCCAnalysesJetConstituents> &jcs)
    {
      return cast_constituent(jcs, ReconstructedParticle::get_px);
    }

    rv::RVec<FCCAnalysesJetConstituentsData> get_py(const rv::RVec<FCCAnalysesJetConstituents> &jcs)
    {
      return cast_constituent(jcs, ReconstructedParticle::get_py);
    }

    rv::RVec<FCCAnalysesJetConstituentsData> get_pz(const rv::RVec<FCCAnalysesJetConstituents> &jcs)
    {
      return cast_constituent(jcs, ReconstructedParticle::get_pz);
    }

    rv::RVec<FCCAnalysesJetConstituentsData> get_mass(const rv::RVec<FCCAnalysesJetConstituents> &jcs)
    {
      return cast_constituent(jcs, ReconstructedParticle::get_mass);
    }

    rv::RVec<bool> get_mask(const rv::RVec<FCCAnalysesJetConstituents> &jcs)
    {
      return ROOT::VecOps::Map(jcs, [](auto const &){ return true; });
    }


    } // Namespace ParTauUtils
} // Namespace FCCAnalyses