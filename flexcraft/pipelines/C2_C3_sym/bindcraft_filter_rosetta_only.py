import jax.numpy as jnp

from flexcraft.files.pdb import PDBFile
from flexcraft.data.data import DesignData
from flexcraft.structure.af import AFResult
from flexcraft.rosetta.relax import fastrelax
from flexcraft.rosetta.interface_analyzer import score_interface
from salad.modules.utils.geometry import index_align

from flexcraft.pipelines.C2_C3_sym.evo_common import extract_af2_metrics

def default_filter(result):
    reason = []
    # removed pae success filter bc only designs that passed this filter make it to rosetta

    plddt_success = (
        result["1_pLDDT"] > 0.8
        and result["2_pLDDT"] > 0.8)
    if not plddt_success:
        reason.append("pLDDT")
    success = plddt_success

    ptm_success = (
        result["1_pTM"] > 0.55
        and result["2_pTM"] > 0.55
        and result["1_i_pTM"] > 0.5
        and result["2_i_pTM"] > 0.5)
    if not ptm_success:
        reason.append("pTM")
    success = success and ptm_success

    single_hydrophobicity_success = (
        result["1_Surface_Hydrophobicity"] < 0.35
        and result["2_Surface_Hydrophobicity"] < 0.35)
    if single_hydrophobicity_success:
        hydrophobicity_success = True
    else:
        # If we got here, the caller should have populated both all-binder scores. 
        all_hydrophobicity_1 = result.get("1_Surface_Hydrophobicity_all")
        all_hydrophobicity_2 = result.get("2_Surface_Hydrophobicity_all")

        if (all_hydrophobicity_1 is not None and all_hydrophobicity_2 is not None):
            all_hydrophobicity_success = (
                all_hydrophobicity_1 < 0.35
                and all_hydrophobicity_2 < 0.35)
        else:
            all_hydrophobicity_success = False

        hydrophobicity_success = all_hydrophobicity_success

        if not hydrophobicity_success:
            reason.append("hydrophobicity")
    success = success and hydrophobicity_success

    shape_success = (
        result["1_ShapeComplementarity"] > 0.55
        and result["2_ShapeComplementarity"] > 0.55
        and result["Average_ShapeComplementarity"] > 0.6)
    if not shape_success:
        reason.append("shape_complementarity")
    success = success and shape_success

    sasa_success = (result["1_dSASA"] > 1.0 and result["2_dSASA"] > 1.0)
    if not sasa_success:
        reason.append("dSASA")
    success = success and sasa_success

    interface_success = (
        result["1_n_InterfaceResidues"] >= 7
        and result["2_n_InterfaceResidues"] >= 7
        and result["1_n_InterfaceHbonds"] >= 3
        and result["2_n_InterfaceHbonds"] >= 3
        and result["1_n_InterfaceUnsatHbonds"] < 10
        and result["2_n_InterfaceUnsatHbonds"] < 10
    )
    if not interface_success:
        reason.append("interface")
    success = success and interface_success

    # removed RMSD success criterion; binder may move if interface is still good

    if not reason:
        reason = "none"
    else:
        reason = ";".join(reason)

    return success, reason

class BindCraftRosettaOnly:

    AVAILABLE_FILTERS = {
        "default": default_filter
    }

    def __init__(
        self,
        path: str,
        set_int: str = None, # None / "all_target_all_binder": all target chains vs all binder chains
        filter=None,
        dist_restricted_ipae_threshold: float = 15.0,
        relaxed_name: str = "relaxed",
    ):
        if filter is None:
            xfilter = default_filter
        elif isinstance(filter, str):
            if filter in self.AVAILABLE_FILTERS:
                xfilter = self.AVAILABLE_FILTERS[filter]
            else:
                raise ValueError(
                    f"Unknown filter '{filter}'. "
                    f"Available: {list(self.AVAILABLE_FILTERS.keys())}")
        elif callable(filter):
            xfilter = filter
        else:
            raise ValueError(
                "filter must be a string, callable, or None.")

        # "all_target_all_binder" (and "none") mean: let score_interface relabel ALL target chains to chain A and 
        # ALL binder chains to chain B, which is its set_int=None branch. 
        # Anything else is passed through as a chain specification such as "A,B_C,D".
        if set_int in (None, "none", "None", "all_target_all_binder"):
            set_int = None

        self.path                           = path
        self.set_int                        = set_int
        self.filter                         = xfilter
        self.dist_restricted_ipae_threshold = dist_restricted_ipae_threshold
        self.relaxed_name                   = relaxed_name

    def __call__(
        self,
        name: str,
        design: DesignData,
        af_res_1: AFResult,
        af_res_2: AFResult,
        is_target: jnp.ndarray,
    ) -> tuple[bool, dict]:
        result = {}
        af_results = [af_res_1, af_res_2]

        all_model_metrics = []
        relaxed_structures = []

        # af2 metrics
        for res in af_results:
            m = extract_af2_metrics(res, design, is_target, self.dist_restricted_ipae_threshold)
            all_model_metrics.append(m)

        # rosetta relax and initial interface scoring with provided set_int
        for i, (af_res, af_metrics) in enumerate(zip(af_results, all_model_metrics), 1):
            rosetta_metrics, relaxed = self._run_rosetta_analysis(f"{name}_model_{i}", af_res, design, is_target)

            af_metrics.update(rosetta_metrics)
            relaxed_structures.append(relaxed)

            for k, v in af_metrics.items():
                if k.startswith("_"):
                    continue
                if "AAs" in k:
                    continue

                result[f"{i}_{k}"] = v

                # Surface_Hydrophobicity_all is None unless fallback scoring is activated
                if v is not None:
                    avg_key = f"Average_{k}"
                    if avg_key not in result:
                        result[avg_key] = 0.0
                    result[avg_key] += v / len(af_results)

        # figure out whether the binder failed only because of surface hydrophobicity
        # if so, re-score the interface with all binders (set_int=None)
        non_hydrophobic_failures = self._get_non_hydrophobic_failures(result)

        single_hydrophobicity_success = (result["1_Surface_Hydrophobicity"] < 0.35 and result["2_Surface_Hydrophobicity"] < 0.35)

        if (not single_hydrophobicity_success and not non_hydrophobic_failures):
            # Re-score each model with all target + all binder chains (using set_int=None)
            for i, relaxed in enumerate(relaxed_structures, 1):
                if_scores_all, _ = score_interface(relaxed, is_target, set_int=None)
                result[f"{i}_Surface_Hydrophobicity_all"] = (if_scores_all["surface_hydrophobicity"])

            all_scores = [
                result.get("1_Surface_Hydrophobicity_all"),
                result.get("2_Surface_Hydrophobicity_all")]

            if all(score is not None for score in all_scores):
                result["Average_Surface_Hydrophobicity_all"] = (sum(all_scores) / len(all_scores))

        passed, reason = self.filter(result)

        result["success"] = passed
        result["failure_reason"] = reason

        return passed, result

    def _run_rosetta_analysis(
        self,
        name: str,
        af_result: AFResult,
        design: DesignData,
        is_target: jnp.ndarray,
    ) -> tuple[dict, PDBFile]:

        is_binder = ~is_target

        relaxed: PDBFile = fastrelax(af_result.to_data(), f"{self.path}/{self.relaxed_name}/{name}.pdb")
        relaxed_data = relaxed.to_data()

        # fastrelax writes the AF2 structure out through PDBFile, which drops residues whose
        # DesignData "mask" is False (DesignData.unpad). That does not happen in this pipeline,
        # because the AF2 inputs are never padded, but if a residue were ever dropped the RMSD
        # block below would fail inside index_align with an opaque shape error instead.
        if relaxed_data["atom_positions"].shape[0] != design["atom_positions"].shape[0]:
            raise ValueError(
                f"relaxed structure has {relaxed_data['atom_positions'].shape[0]} residues, "
                f"design has {design['atom_positions'].shape[0]}: a residue was lost on the way "
                f"through fastrelax (masked-out residue, or Rosetta discarded it).")

        # INITIAL interface scoring: all target chains + the selected/single binder interface.
        if_scores, if_aa = score_interface(relaxed, is_target, self.set_int)

        ref = design["atom_positions"]
        aligned = index_align(
            relaxed_data["atom_positions"], ref,
            design["batch_index"], mask=design["mask"], weight=is_target)

        def rmsd(aligned_pos, reference_pos):
            return float(jnp.sqrt(((aligned_pos[:, 1] - reference_pos[:, 1]) ** 2).sum(axis=-1).mean()))

        full_rmsd   = rmsd(aligned, ref)                            # whole complex
        target_rmsd = rmsd(aligned[is_target], ref[is_target])      # target only
        binder_rmsd = rmsd(aligned[is_binder], ref[is_binder])      # binder only

        return {
            "Binder_Energy_Score":      if_scores["binder_score"],
            "Surface_Hydrophobicity":   if_scores["surface_hydrophobicity"],
            "Surface_Hydrophobicity_all": None, # populated only if hydrophobicity is the sole failing criterion
            "binder_sap_score":         if_scores["binder_sap_score"],
            "binder_sap_per_res":       if_scores["binder_sap_per_res"],
            "contact_molecular_surface": if_scores["contact_molecular_surface"],
            "ShapeComplementarity":     if_scores["interface_sc"],
            "PackStat":                 if_scores["interface_packstat"],
            "dG":                       if_scores["interface_dG"],
            "dSASA":                    if_scores["interface_dSASA"],
            "dG/dSASA":                 if_scores["interface_dG_SASA_ratio"],
            "Interface_SASA_%":         if_scores["interface_fraction"],
            "Interface_Hydrophobicity": if_scores["interface_hydrophobicity"],
            "n_InterfaceResidues":      if_scores["interface_nres"],
            "n_InterfaceHbonds":        if_scores["interface_interface_hbonds"],
            "InterfaceHbondsPercentage": if_scores["interface_hbond_percentage"],
            "n_InterfaceUnsatHbonds":   if_scores["interface_delta_unsat_hbonds"],
            "InterfaceUnsatHbondsPercentage": if_scores["interface_delta_unsat_hbonds_percentage"],
            "InterfaceAAs":             if_aa,
            "Relaxed_RMSD":             full_rmsd,
            "Relaxed_target_RMSD":      target_rmsd,
            "Relaxed_binder_RMSD":      binder_rmsd,
        }, relaxed

    @staticmethod
    def _get_non_hydrophobic_failures(result):
        """
        Return a list of failures other than surface hydrophobicity. Mirrors default_filter().
        """

        failures = []

        # pLDDT
        plddt_success = (result["1_pLDDT"] > 0.8 and result["2_pLDDT"] > 0.8)
        if not plddt_success:
            failures.append("pLDDT")

        # pTM / i_pTM
        ptm_success = (
            result["1_pTM"] > 0.55
            and result["2_pTM"] > 0.55
            and result["1_i_pTM"] > 0.5
            and result["2_i_pTM"] > 0.5)
        if not ptm_success:
            failures.append("pTM")

        # Shape complementarity
        shape_success = (
            result["1_ShapeComplementarity"] > 0.55
            and result["2_ShapeComplementarity"] > 0.55
            and result["Average_ShapeComplementarity"] > 0.6)
        if not shape_success:
            failures.append("shape_complementarity")

        # dSASA
        sasa_success = (result["1_dSASA"] > 1.0 and result["2_dSASA"] > 1.0)
        if not sasa_success:
            failures.append("dSASA")

        # Interface
        interface_success = (
            result["1_n_InterfaceResidues"] >= 7
            and result["2_n_InterfaceResidues"] >= 7
            and result["1_n_InterfaceHbonds"] >= 3
            and result["2_n_InterfaceHbonds"] >= 3
            and result["1_n_InterfaceUnsatHbonds"] < 10
            and result["2_n_InterfaceUnsatHbonds"] < 10
        )
        if not interface_success:
            failures.append("interface")

        return failures