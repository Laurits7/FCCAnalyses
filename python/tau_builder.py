import os
import urllib.request

# ____________________________________________________________
def get_file_path(url, filename):
    if os.path.exists(filename):
        return os.path.abspath(filename)
    else:
        urllib.request.urlretrieve(url, os.path.basename(url))
        return os.path.basename(url)

# ____________________________________________________________

## input file needed for unit test in CI
testFile = "https://fccsw.web.cern.ch/fccsw/testsamples/wzp6_ee_nunuH_Hss_ecm240.root"

## output directory
outputDir   = "outputs/inference"
processList = {
    'p8_noBES_ee_H_Hbb_ecm125':{'fraction': 0.01, 'chunks': 1, 'output': 'test_out'}
}
nCPUS       = 1
runBatch    = False

#Mandatory: Production tag when running over EDM4Hep centrally produced events, this points to the yaml files for getting sample statistics
prodTag     = "FCCee/spring2021/IDEA/"

## latest particle transformer model, trainied on 9M jets in winter2023 samples
model_name = "fccee_flavtagging_edm4hep_wc_v1"

# ## model files needed for unit testing in CI
# url_model_dir = "https://fccsw.web.cern.ch/fccsw/testsamples/jet_flavour_tagging/winter2023/wc_pt_13_01_2022/"
# url_preproc = "{}/{}.json".format(url_model_dir, model_name)
# url_model = "{}/{}.onnx".format(url_model_dir, model_name)

# ## model files locally stored on /eos
# model_dir = "/eos/experiment/fcc/ee/jet_flavour_tagging/winter2023/wc_pt_13_01_2022/"
# local_preproc = "{}/{}.json".format(model_dir, model_name)
# local_model = "{}/{}.onnx".format(model_dir, model_name)

# ## get local file, else download from url
# weaver_preproc = get_file_path(url_preproc, local_preproc)
# weaver_model = get_file_path(url_model, local_model)

# weaver_data_dir = "/eos/user/l/ltani/Share/ParTau_models" # With ParT variables

weaver_data_dir = "/eos/user/l/ltani/Share/ParTau_models_modified" # With OmniJet variables including PID
weaver_preproc_dm = os.path.join(weaver_data_dir, f"ParTau_dm_multiclass.json")
weaver_model_dm = os.path.join(weaver_data_dir, f"dm_multiclass.onnx")

weaver_preproc_jr = os.path.join(weaver_data_dir, f"ParTau_jet_regression.json")
weaver_model_jr = os.path.join(weaver_data_dir, f"jet_regression.onnx")

weaver_preproc_bc = os.path.join(weaver_data_dir, f"ParTau_binary_classification.json")
weaver_model_bc = os.path.join(weaver_data_dir, f"binary_classification.onnx")

from addons.ONNXRuntime.ParTauHelper import ParTauHelper
from addons.FastJet.jetClusteringHelper import ExclusiveJetClusteringHelper


ParTauHelper_ = None
jetClusteringHelper = None

# Mandatory: RDFanalysis class where the use defines the operations on the TTree
class RDFanalysis:
    # __________________________________________________________
    # Mandatory: analysers funtion to define the analysers to process, please make sure you return the last dataframe, in this example it is df2
    def analysers(df):
        global jetClusteringHelper
        global ParTauHelper_

        from examples.FCCee.weaver.config import collections, njets

        tag = ""

        ## define jet clustering parameters
        jetClusteringHelper = ExclusiveJetClusteringHelper(collections["PFParticles"], njets, tag)

        ## run jet clustering
        df = jetClusteringHelper.define(df)

        ## define jet flavour tagging parameters

        ParTauHelper_ = ParTauHelper(
            collections,
            jetClusteringHelper.jets,
            jetClusteringHelper.constituents,
            tag,
        )

        ## define observables for tagger
        df = ParTauHelper_.define(df)

        # tagger inference
        df = ParTauHelper_.inference(weaver_preproc_dm, weaver_model_dm, df, "dm")
        df = ParTauHelper_.inference(weaver_preproc_jr, weaver_model_jr, df, "jr")
        df = ParTauHelper_.inference(weaver_preproc_bc, weaver_model_bc, df, "bc")

        return df

    # __________________________________________________________
    # Mandatory: output function, please make sure you return the branchlist as a python list
    def output():

        ##  outputs jet properties
        branchList = list(jetClusteringHelper.outputBranches())

        ## outputs jet scores and constituent breakdown
        branchList += list(ParTauHelper_.outputBranches())

        return branchList
