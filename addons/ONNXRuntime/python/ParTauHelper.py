import sys
import json
import ROOT

ROOT.gROOT.SetBatch(True)


class ParTauHelper:
    def __init__(self, coll, jet, jetc, tag=""):
        self.jet = jet
        self.const = jetc
        self.particle = coll["GenParticles"]
        self.pfcand = coll["PFParticles"]
        self.pftrack = coll["PFTracks"]
        self.pfphoton = coll["PFPhotons"]
        self.pfnh = coll["PFNeutralHadrons"]
        self.definition = {}

        # ParT PID variables
        self.definition["pfcand_isMu"] = "JetConstituentsUtils::get_isMu({})".format(self.const)
        self.definition["pfcand_isEl"] = "JetConstituentsUtils::get_isEl({})".format(self.const)
        self.definition["pfcand_isChargedHad"] = "JetConstituentsUtils::get_isChargedHad({})".format(self.const)
        self.definition["pfcand_isGamma"] = "JetConstituentsUtils::get_isGamma({})".format(self.const)
        self.definition["pfcand_isNeutralHad"] = "JetConstituentsUtils::get_isNeutralHad({})".format(self.const)
        self.definition["pfcand_charge"] = "JetConstituentsUtils::get_charge({})".format(self.const)

        # ParT kinematic variables
        self.definition["pfcand_log_erel"] = "ParTauUtils::get_erel_log({}, {})".format(self.jet, self.const)
        self.definition["pfcand_log_ptrel"] = "ParTauUtils::get_ptrel_log({}, {})".format(self.jet, self.const)
        self.definition["pfcand_loge"] = "ParTauUtils::get_log_e({})".format(self.const)
        self.definition["pfcand_logpt"] = "ParTauUtils::get_log_pt({})".format(self.const)

        self.definition["pfcand_deltaR"] = "ParTauUtils::get_deltaR({}, {})".format(self.jet, self.const)
        self.definition["pfcand_dPhi"] = "ParTauUtils::get_dPhi({}, {})".format(self.jet, self.const)
        self.definition["pfcand_dEta"] = "ParTauUtils::get_dEta({}, {})".format(self.jet, self.const)

        # ParT cand kinematics
        self.definition["pfcand_px"] = "ParTauUtils::get_px({})".format(self.const)
        self.definition["pfcand_py"] = "ParTauUtils::get_py({})".format(self.const)
        self.definition["pfcand_pz"] = "ParTauUtils::get_pz({})".format(self.const)
        self.definition["pfcand_energy"]  = "JetConstituentsUtils::get_e({})".format(self.const)

        # Additional variables used in some foundation models, such as OmniJet-alpha
        self.definition["pfcand_pt"] = "JetConstituentsUtils::get_pt({})".format(self.const)
        self.definition["pfcand_mass"] = "ParTauUtils::get_mass({})".format(self.const)

        # Create mask for actually existing particles.
        self.definition["pfcand_mask"] = "ParTauUtils::get_mask({})".format(self.const)


    def define(self, df):
        for var, call in self.definition.items():
            df = df.Define(var, call)
        return df

    def inference(self, jsonCfg, onnxCfg, df, model_type):
        ## extract input variables/score name and ordering from json file
        initvars, self.variables, self.scores = [], [], []

        with open(jsonCfg, 'rt') as in_file:
            data = json.load(in_file)

            for varname in data["cand_features"]["var_names"]:
                initvars.append(varname)
                self.variables.append("{}".format(varname))

            for varname in data["cand_kinematics_pxpypze"]["var_names"]:
                initvars.append(varname)
                self.variables.append("{}".format(varname))

            for scorename in data["output_names"]:
                self.scores.append(scorename)
                # self.scores.append(scorename.replace("jet", "jet"))
                # self.scores.append("{}".format(scorename))

        # convert to tuple
        initvars = tuple(initvars)

    #     # then funcs
        for varname in self.variables:
            matches = [obs for obs in self.definition.keys() if obs == varname]
            if len(matches) != 1:
                print("ERROR: {} variables was not defined.".format(varname))
                sys.exit()

        self.get_score_str = "ParTau::get_scores(rdfslot_, {})".format(", ".join(self.variables))

        from ROOT import ParTau

        weaver = ParTau.setup_weaver(
            onnxCfg,  # name of the trained model exported
            jsonCfg,  # .json file produced by weaver during training
            initvars,
            ROOT.GetThreadPoolSize() if ROOT.GetThreadPoolSize() > 0 else 1,
        )

        # run inference and cast scores
        df = df.Define("MVAVec_{}".format(model_type), self.get_score_str)
        for i, scorename in enumerate(self.scores):
            df = df.Define(scorename, "ParTau::get_score(MVAVec_{}, {})".format(model_type, i))

        print("Output scores:", self.scores)
        print("Get score expression:", self.get_score_str)
        print(df.GetDefinedColumnNames())
        return df

    def outputBranches(self):
        out = list(self.definition.keys())
        out += list(self.scores)
        # out += [obs for obs in self.definition.keys() if "jet_" in obs]
        return out
