#ifndef FCCAnalyses_ParTau_h
#define FCCAnalyses_ParTau_h

#include <ROOT/RVec.hxx>

namespace FCCAnalyses {
namespace ParTau {
namespace rv = ROOT::VecOps;

using FCCAnalysesJetConstituentsData = rv::RVec<float>;
using Variables = rv::RVec<FCCAnalysesJetConstituentsData>;

/// Compute all weights given a collection of input variables
/// \note This helper should not be used directly in RDataFrame examples
rv::RVec<rv::RVec<float>> compute_score(unsigned int slot,
                                        const rv::RVec<Variables> &);

/// Setup the ONNXRuntime instance using Weaver-provided parameters
void setup_weaver(const std::string &, const std::string &,
                  const rv::RVec<std::string> &, unsigned int nSlots);
/// Compute all weights given an unspecified collection of input variables
template <typename... Args>
ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>> get_scores(unsigned int slot,
                                                         Args &&...args) {
  return compute_score(slot,
                       std::vector<Variables>{std::forward<Args>(args)...});
}
/// Get one specific weight previously computed
rv::RVec<float> get_score(const rv::RVec<rv::RVec<float>> &, int);
} // namespace ParTau
} // namespace FCCAnalyses

#endif