#include "FCCAnalyses/ParTau.h"
#include "ONNXRuntime/WeaverInterface.h"

#include <memory>

namespace FCCAnalyses {
  extern std::vector<WeaverInterface *> gWeavers;
  extern bool isSetup;

  namespace ParTau {
    void setup_weaver(const std::string& onnx_filename,
                      const std::string& json_filename,
                      const rv::RVec<std::string>& vars,
                      const unsigned int nSlots) {
      for(unsigned int i=0; i<nSlots; i++) {
        WeaverInterface *gWeaver = new WeaverInterface(onnx_filename, json_filename, vars);
        gWeavers.push_back(gWeaver);
      }
      isSetup = true;
    }

    rv::RVec<rv::RVec<float> > compute_score(unsigned int slot, const rv::RVec<Variables>& vars) {
      if (!isSetup) throw std::runtime_error("Weaver interface is not initialised!");
      rv::RVec<rv::RVec<float> > out;
      if (vars.empty()) return out;  // no variables registered
      size_t num_jets = vars.at(0).size();
      if (num_jets == 0) return out;  // no jets to categorise
      // Transform the input from (C, N, P) -> (N, C, P), where N=num_jets, C=num_features, P=num_particles
      for (size_t i = 0; i < num_jets; ++i) {
        Variables tau_jet_vars;
        size_t num_constits = vars.at(0).at(i).size();
        for (size_t k = 0; k < vars.size(); ++k) {
          FCCAnalysesJetConstituentsData constit_vars;
          for (size_t j = 0; j < num_constits; ++j) {
              constit_vars.push_back((float)vars.at(k).at(i).at(j));
            }
          tau_jet_vars.push_back(constit_vars);
        }
        out.emplace_back(gWeavers.at(slot)->run(tau_jet_vars));
      }
      return out;
    }

    rv::RVec<float> get_score(const rv::RVec<rv::RVec<float> >& jets_weights, int weight) {
      if (weight < 0)
        throw std::runtime_error("Invalid index requested for jet flavour weight.");
      rv::RVec<float> out;
      for (const auto& jet_weights : jets_weights) {
        if (weight >= jet_weights.size())
          throw std::runtime_error("Flavour weight index exceeds the number of weights registered.");
        out.emplace_back(jet_weights.at(weight));
      }
      return out;
    }
  }  // namespace ParTau
}  // namespace FCCAnalyses
