import gemmi
import jax
import jax.numpy as jnp
import numpy as np
import pyrosetta as pr

from types import SimpleNamespace

from rfd4fx.flow_matching import RFD4Sampler
from rfd4fx.model import RFD4

from flexcraft.utils import *
from flexcraft.sequence.mpnn import make_pmpnn
from flexcraft.structure.af import *
from flexcraft.data.data import DesignData
from flexcraft.files.csv import ScoreCSV
from flexcraft.pipelines.C2_C3_sym.af2cycler import af_cycler  # symmetric cycler, NOT flexcraft.protocols.af_cycler
from flexcraft.pipelines.C2_C3_sym.bindcraft_filter_rosetta_only import BindCraftRosettaOnly

from flexcraft.pipelines.C2_C3_sym.evo_common import (
    COMMON_OPTIONS, TARGET_MUTATION_OPTIONS,
    AF2_METRIC_NAMES, ROSETTA_METRIC_NAMES,
    symmetry_parameters, setup_target,
    build_layout, make_transform_fn, pick_temperature,
    sample_sequence, apply_target_mutation_mask, count_realized_target_mutations,
    check_af2_template, predict_complex, extract_af2_metrics, collect_af2_metrics,
    metric_columns, af2_complex_gate, make_golden_template,
    setup_output_dirs, save_af2_pdb, copy_relaxed_to_success,
)
from flexcraft.pipelines.C2_C3_sym.rfd4_generate import (
    RFD4_OPTIONS, build_rfd4_input, make_rfd4_step, generate_rfd4fx, native_sequence_res,
)

##############################################################################################################################################
# SET PARAMETERS
##############################################################################################################################################

opt = parse_options(
    "Use RFD4 (rfd4fx) to generate C2/C3 symmetric binder complexes.",
    **{
        # The salad-specific entries of COMMON_OPTIONS (salad_params, clash_lr, compact_lr,
        # contact_lr, relax_cutoff, fix_center_threshold, prev_threshold) and coldspots are
        # accepted but unused here. The option set is kept whole so that the CLI stays
        # consistent with the salad pipelines.
        **COMMON_OPTIONS,
        **RFD4_OPTIONS,
        **TARGET_MUTATION_OPTIONS,
        # design parameters
        "num_designs": 24, # how many successful designs we want until we stop running (so designs that pass all filters)
        "num_success": 1, # per-backbone success criterion: stop designing on this backbone after this many successes
        # two-stage sequence design
        "num_dual_sequences": 10, # stage 1: how many sequences to design per backbone for the DUAL prediction step (1 target chain + 1 binder chain)
        "num_sequences": 10, # stage 2: how many new sequences to design on a promoted backbone for the full-complex prediction
        # AF2 prediction / filtering
        "make_dual_prediction": "False", # whether to make a dual prediction as a preliminary filtering step
        "dual_ipae_threshold": 0.35, # the distance-restricted ipAE threshold for the dual-chain prediction
        "dual_RMSD_threshold": 40.0, # binder RMSD threshold (AF2 vs design) for the dual-chain prediction
        "complex_rmsd_threshold": 40.0, # binder RMSD threshold (AF2 vs design) for the full complex prediction
        # dual-chain target interface mutation
        "dual_mut_target_interface": "True", # whether to mutate target homomer interfaces to glycine for dual chain prediction. highly recommended
        "dual_cb_dist_threshold": 10, # distance to define a C-beta contact for dual chain prediction glycine mutation
        "dual_cb_count_threshold": 1, # min contacts to other chains within dual_cb_dist_threshold to be 'interface'
        "dual_top_exclusion_dist": 18.0, # distance from top to keep wild-type for dual chain prediction glycine mutation
        # output
        "save_dual_af2_PDB": "all", # Options: "all", "success", "fail", or "none"
    }
)

# symmetry choice parameters
rot_angle, num_binders, num_target_chains = symmetry_parameters(opt.symmetry)

# check in the beginning if a valid option was submitted to AF2 template 
check_af2_template(opt.AF2_template)

# set up output directories (dual_chain_af2 holds the dual-chain af2 predictions)
setup_output_dirs(opt.out_path, extra=("dual_chain_af2",))

# set up the JAX random number generator (Keygen) using the random seed defined in opt
key = Keygen(opt.seed)

##############################################################################################################################################
# DUAL-CHAIN PREDICTION HELPERS
# Preliminary screen on a single target chain + a single binder chain
##############################################################################################################################################

def perform_dual_interface_mutation(opt, init_pos, is_target, hotspot_mask, axis, resi, chain):
    """
    AF2 likes to stick binders to exposed target homomer interfaces which are not natively accessible. 
    Mask these with glycine to avoid that, but of course use the wildtype interface for the full complex prediction.
    This function calculates the homomer interface mutation mask and saves a PDB with mutation info stored in the b factors. 
    Returns: A boolean mask of length (target_monomer_length) for the first target chain.
    """
    # coordinate projections onto symmetry axis
    target_ca = init_pos[is_target][:, 1]
    projections = np.dot(target_ca, axis)

    # find out where hotspots (= at the top) are on the symmetry axis
    # we do not want to mutate target homomer interface near the hotspots (at the top) since this is where the binder goes
    hotspot_projs = np.dot(init_pos[hotspot_mask][:, 1], axis)
    is_top_up = np.mean(hotspot_projs) > np.mean(projections)
    top_val = np.max(projections) if is_top_up else np.min(projections)

    if is_top_up:
        is_near_top = projections > (top_val - opt.dual_top_exclusion_dist)
    else:
        is_near_top = projections < (top_val + opt.dual_top_exclusion_dist)

    # Find target-target interface via C-beta contacts, CB is index 4
    target_indices = np.where(is_target)[0]
    cb_coords = init_pos[target_indices, 4]
    chain_ids = chain[target_indices]

    dists = np.linalg.norm(cb_coords[:, None] - cb_coords[None, :], axis=-1)
    contact_matrix = dists < opt.dual_cb_dist_threshold
    diff_chain = chain_ids[:, None] != chain_ids[None, :]

    interface_counts = (contact_matrix * diff_chain).sum(axis=1)
    is_interface = interface_counts >= opt.dual_cb_count_threshold

    # create interface mask for target monomer
    mutate_mask_global = is_interface & (~is_near_top)
    first_target_id = chain[is_target][0]
    monomer_mask = mutate_mask_global[chain[is_target] == first_target_id]

    st = gemmi.read_structure(opt.target)  # target (possibly already bottom-mutated)

    # align Gemmi to init_pos
    model_ca_start = init_pos[0, 1]
    first_ca_orig = None
    for res in st[0][0]:
        for atom in res:
            if atom.name == "CA":
                first_ca_orig = atom.pos
                break
        if first_ca_orig:
            break

    if first_ca_orig:
        trans_vec = gemmi.Position(*model_ca_start) - first_ca_orig
        for model in st:
            for chain_obj in model:
                for res in chain_obj:
                    for atom in res:
                        atom.pos = atom.pos + trans_vec

    # b-factors for visualization of mutations
    backbone_names = ["N", "CA", "C", "O"]
    target_res = [r for m in st for c in m for r in c]
    for i, res in enumerate(target_res):
        if i < len(mutate_mask_global) and mutate_mask_global[i]:
            res.name = "GLY"
            # sidechain removal
            for j in range(len(res) - 1, -1, -1):
                if res[j].name not in backbone_names:
                    del res[j]
            for atom in res:
                atom.b_iso = 80.0  # 80 for interface mutation zone

    viz_path = f"{opt.out_path}/target_dual_interface_mutations.pdb"
    st.write_pdb(viz_path)
    print(f"Dual-chain interface mutation mask calculated. Visualization saved to {viz_path}.")
    return monomer_mask


def get_dual_chain_data(design: DesignData, is_target_full):
    """
    Slice the DesignData object down to a single target chain + a single binder chain.
    Returns (dual_design, dual_is_target, dual_indices).
    """
    chain_indices = np.array(design["chain_index"])
    is_target_full = np.asarray(is_target_full)

    target_chains = np.unique(chain_indices[is_target_full])
    binder_chains = np.unique(chain_indices[~is_target_full])

    dual_mask = (chain_indices == target_chains[0]) | (chain_indices == binder_chains[0])
    dual_indices = np.where(dual_mask)[0]

    # slice every per-residue array, carry everything else over unchanged
    dual_dict = {k: v[dual_indices] for k, v in design.items()
                 if isinstance(v, (np.ndarray, jax.Array)) and len(v) == len(is_target_full)}
    for k, v in design.items():
        if k not in dual_dict:
            dual_dict[k] = v

    return DesignData(dual_dict), is_target_full[dual_indices], dual_indices


def apply_dual_interface_mutation(data: DesignData, is_target_local, monomer_mask) -> DesignData:
    """
    Mutate the target homomer-interface residues of a dual-chain system to GLY.
    monomer_mask is a boolean mask over the residues of ONE target chain, obtained from perform_dual_interface_mutation().
    """
    if monomer_mask is None:
        return data

    is_target_local = np.asarray(is_target_local)
    target_rows = np.where(is_target_local)[0]
    sel_local = np.where(np.asarray(monomer_mask))[0]
    sel_local = sel_local[sel_local < len(target_rows)]
    if sel_local.size == 0:
        return data
    sel = target_rows[sel_local]

    aa = np.array(data["aa"]).copy()
    mask = np.array(data["atom_mask"]).copy()
    pos = np.array(data["atom_positions"]).copy()

    aa[sel] = 7               # GLY in AF2 code
    mask[sel, 4:] = False     # drop side-chain atoms
    pos[sel, 4:] = 0.0

    return data.update(aa=jnp.asarray(aa),
                       atom_mask=jnp.asarray(mask),
                       atom_positions=jnp.asarray(pos))


def predict_dual_chain(design: DesignData):
    # slice the design into a single target chain + binder
    dual_design, dual_is_target, dual_indices = get_dual_chain_data(design, is_target)

    # mutate homomer interface
    dual_design = apply_dual_interface_mutation(dual_design, dual_is_target, dual_interface_mask)

    if opt.AF2_template == "golden_coords":
        dual_golden = golden_target_coords[dual_indices]
        template = make_golden_template(dual_design, dual_golden, dual_is_target)
        # golden coords carry full side chains, so re-strip the mutated interface
        template = apply_dual_interface_mutation(template, dual_is_target, dual_interface_mask)
    else:
        template = dual_design

    # initial guess: AF2 otherwise likes to dock the binder onto the exposed target dimer interface
    af_input = (AFInput.from_data(dual_design)
                .add_template(template, where=dual_is_target)
                .add_guess(dual_design)
                .block_diagonal(num_sequences=2))

    af_results = []
    metrics = {}
    for i, params in enumerate((af2_params_1, af2_params_2), 1):
        res = af2(params, key(), af_input)
        af_results.append(res)

        m = extract_af2_metrics(res, dual_design, dual_is_target, opt.dist_restricted_ipae_threshold)

        for k, v in m.items():
            metrics[f"dual_{i}_{k}"] = v
            avg_key = f"dual_Average_{k}"
            metrics[avg_key] = metrics.get(avg_key, 0.0) + v / 2

    return af_results, metrics, dual_design, dual_is_target


##############################################################################################################################################
# TARGET SETUP
##############################################################################################################################################

# parse_target only reads config.augment_size (which sizes salad's init_pos array) and RFD4
# does not use init_pos for generation, so no salad model has to be loaded here.
config = SimpleNamespace(augment_size=0)

# chain is a 1D array (total_residues,) with the chain index of every residue: [0,0,0,...,1,1,1,...]
# resi is a 1D array (total_residues,) with the residue number of every residue
# init_pos is a 3D array (total_residues, 5+augment, 3) with all atom coordinates
# the target bottom mutation (if enabled) happens inside setup_target, which then re-parses everything
(init_pos, rotation, aa_condition, resi, chain, is_target, cyclic_mask, axis, golden_target_coords, hotspot_mask, coldspot_mask, _) = setup_target(
    opt, config, num_binders, num_target_chains)

target_size = int(is_target.sum()) # length of the target protein in AA
target_monomer_len = target_size // num_target_chains
binder_monomer_len = opt.num_aa
num_chains = num_target_chains + num_binders

# residue layout + ProteinMPNN sequence ties for the full complex
layout = build_layout(is_target, num_target_chains, num_binders, binder_monomer_len, tie_logits=opt.pmpnn_tie_logits == "True")

dual_interface_mask = None
if opt.dual_mut_target_interface == "True":
    dual_interface_mask = perform_dual_interface_mutation(opt, init_pos, is_target, hotspot_mask, axis, resi, chain)

# NOTE: there is no binder placement sphere here. salad starts the binder from a chosen
# centre near the hotspots, whereas RFD4 places it itself from the hotspot conditioning,
# so coldspots and the placement options have no effect in this pipeline.

##############################################################################################################################################
# SET UP MODELS
##############################################################################################################################################

# compile the RFD4 input: num_binders de-novo binder chains plus the target motif.
# build_rfd4_input also checks the compiled token layout and fails loudly if the binder
# copies are not the leading chains, which is what the symmetrization indexes.
rfd4_input, binder_start = build_rfd4_input(opt, layout)
print(f"RFD4 compiled {int(np.asarray(rfd4_input.padding_mask).sum())} tokens")

jax_model = RFD4.from_pretrained()

# one-step denoising function with the C2/C3 binder symmetrization folded in
rfd4_step = make_rfd4_step(jax_model, rotation, rot_angle, layout, binder_start)

# wrapper class that runs the full flow-matching loop by calling rfd4_step repeatedly
rfd4_sampler = RFD4Sampler(rfd4_step, jax_model)
rfd4_batch = rfd4_input.pad_to_nearest(64).to_batch()

# set up ProteinMPNN
# tie_messages=True is required at construction time; ties only take effect when tie_index/tie_weights are passed
pmpnn = jax.jit(make_pmpnn(opt.pmpnn_params, eps=0.05, tie_messages=opt.pmpnn_tie_messages == "True"))

# post-processing of the raw PMPNN logits
transform_fn = make_transform_fn()

# set up AlphaFold2 
af2_params_1 = get_model_haiku_params(model_name="model_1_ptm", data_dir=opt.af2_params, fuse=True)
af2_params_2 = get_model_haiku_params(model_name="model_2_ptm", data_dir=opt.af2_params, fuse=True)
af2_config = model_config("model_1_ptm")
af2_config.model.global_config.use_dgram = False
af2 = jax.jit(make_predict(make_af2(af2_config), num_recycle=4))  # jax compilation of af2, with 4 recycling steps

cycler_obj = af_cycler(
    jax.jit(make_predict(make_af2(af2_config), num_recycle=0)),
    pmpnn,
    is_target,
    num_subunits=num_binders,
    rotation_fn=rotation,
    rot_angle=rot_angle,
    fix_template=opt.fix_template == "True",
    fix_target_coords=opt.fix_target_coords == "True",
    tie_index=layout.tie_index,
    tie_weights=layout.tie_weights,
) if opt.use_cycler == "True" else None

# Rosetta to relax + score the interface
rosetta_filter = BindCraftRosettaOnly(
    opt.out_path,
    set_int=opt.set_rosetta_intf,
    filter=opt.bindcraft_success_filter,
    dist_restricted_ipae_threshold=opt.dist_restricted_ipae_threshold,
)

# set up pyrosetta
pr.init(f'-ignore_unrecognized_res -ignore_zero_occupancy -mute all -holes:dalphaball {opt.alphaball_path} '
        f'-corrections::beta_nov16 true -relax:default_repeats 1')

##############################################################################################################################################
# OUTPUT CSVs
# dual.csv, all.csv, success.csv
##############################################################################################################################################

dual_score_keys = [
    "backbone_id", "design_name", "attempt", "seq_id", "T",
    "target_seq", "binder_seq", "n_target_masked_sites", "n_target_mutations",
    "dual_pass", "dual_failure_reason",
] + metric_columns(AF2_METRIC_NAMES, prefix="dual_")

full_score_keys = [
    "backbone_id", "design_name", "attempt", "seq_id", "stage", "T",
    "target_seq", "binder_seq", "n_target_masked_sites", "n_target_mutations",
    "parent_dual_design", "parent_dual_dist_rest_ipae", "af2_gate_pass",
    "full_eval_run", "success", "failure_reason",
] + metric_columns(AF2_METRIC_NAMES + ROSETTA_METRIC_NAMES)

dual_csv    = ScoreCSV(f"{opt.out_path}/dual.csv", dual_score_keys, default="none")
all_designs = ScoreCSV(f"{opt.out_path}/all.csv", full_score_keys, default="none")
success     = ScoreCSV(f"{opt.out_path}/success.csv", full_score_keys, default="none")

##############################################################################################################################################
# STAGE FUNCTIONS
##############################################################################################################################################

def design_sequence(design, meta, target_aa, n_masked_sites):
    temperature = pick_temperature(opt.pmpnn_temperature)
    pmpnn_res, full_seq, target_seq, binder_seq = sample_sequence(
        design, meta["logit_center"], target_aa, layout,
        pmpnn=pmpnn, transform_fn=transform_fn, key=key,
        temperature=temperature,
        tile_binder_seqs=opt.tile_binder_seqs == "True",
        target_was_masked=n_masked_sites > 0)
    # masked sites are an upper bound; PMPNN may re-sample the native residue
    n_mutations = count_realized_target_mutations(full_seq, aa_condition, layout)
    return pmpnn_res, temperature, target_seq, binder_seq, n_mutations


def run_dual_stage(design, meta, target_aa, n_masked_sites, backbone_id, attempt):
    """
    Takes an input (cycled) backbone. Design opt.num_dual_sequences on this BB + run AF2 prediction.
    Returns the first sequence that passes the thresholds for full complex prediction next or (None, None).
    """
    for idx in range(opt.num_dual_sequences):
        design_name = f"{backbone_id}_dual_{idx}"
        pmpnn_res, temperature, target_seq, binder_seq, n_mutations = design_sequence(design, meta, target_aa, n_masked_sites)

        af_results, metrics, dual_design, dual_is_target = predict_dual_chain(pmpnn_res)

        ipae_1 = metrics["dual_1_dist-rest_i_pAE_global"]
        ipae_2 = metrics["dual_2_dist-rest_i_pAE_global"]
        rmsd_1 = metrics["dual_1_AF2_binder_RMSD"]
        rmsd_2 = metrics["dual_2_AF2_binder_RMSD"]

        # fail if either of the two models' prediction has ipae > threshold or RMSD > threshold
        ipae_fail = (ipae_1 >= opt.dual_ipae_threshold) or (ipae_2 >= opt.dual_ipae_threshold)
        rmsd_fail = (rmsd_1 > opt.dual_RMSD_threshold) or (rmsd_2 > opt.dual_RMSD_threshold)
        dual_failed = ipae_fail or rmsd_fail

        if not dual_failed:
            reason = "none"
        elif ipae_fail and rmsd_fail:
            reason = "dual_ipae+dual_rmsd"
        elif ipae_fail:
            reason = "dual_ipae"
        else:
            reason = "dual_rmsd"

        # conditional saving of the dual-chain PDBs
        should_save = (opt.save_dual_af2_PDB == "all"
                       or (opt.save_dual_af2_PDB == "fail" and dual_failed)
                       or (opt.save_dual_af2_PDB == "success" and not dual_failed))
        if should_save:
            for i, res in enumerate(af_results, 1):
                res.save_pdb(f"{opt.out_path}/dual_chain_af2/{design_name}_model_{i}.pdb")

        row = dict(
            backbone_id=backbone_id, design_name=design_name, attempt=attempt,
            seq_id=idx, T=temperature, target_seq=target_seq, binder_seq=binder_seq,
            n_target_masked_sites=n_masked_sites, n_target_mutations=n_mutations,
            dual_pass=int(not dual_failed), dual_failure_reason=reason,
        )
        row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
        dual_csv.write_line(row)

        if not dual_failed:
            print(f"  [dual] {design_name} PASSED. Promoting this sequence to full complex evaluation.")
            return pmpnn_res, row  # Return immediately on first success

    return None, None


def evaluate_single_full_complex(pmpnn_res, backbone_id, attempt, seq_id, temperature,
                                 target_seq, binder_seq, n_masked_sites, n_mutations,
                                 parent_dual_row=None):
    """
    Evaluates a specific sequence design as a full complex: AF2 prediction, then Rosetta relax + interface scoring.
    """
    design_name = f"{backbone_id}_{seq_id}"

    # af2 prediction 
    af_res_1, af_res_2 = predict_complex(
        pmpnn_res, layout, af2=af2, af2_params_1=af2_params_1, af2_params_2=af2_params_2,
        key=key, golden_target_coords=golden_target_coords,
        af2_template_mode=opt.AF2_template, num_chains=num_chains)

    metrics = collect_af2_metrics([af_res_1, af_res_2], pmpnn_res, is_target, opt.dist_restricted_ipae_threshold)

    # AF2 gate: BOTH models must pass the distance-restricted ipAE and binder RMSD thresholds
    gate_pass = af2_complex_gate(metrics, opt.ipae_shortcut_threshold, opt.complex_rmsd_threshold)

    # row for all.csv
    row = dict(
        design_name=design_name,
        backbone_id=backbone_id,
        attempt=attempt,
        seq_id=seq_id,
        T=temperature,
        stage="full_complex",
        target_seq=target_seq,
        binder_seq=binder_seq,
        n_target_masked_sites=n_masked_sites,
        n_target_mutations=n_mutations,
        parent_dual_design=parent_dual_row["design_name"] if parent_dual_row else "none",
        parent_dual_dist_rest_ipae=parent_dual_row.get("dual_Average_dist-rest_i_pAE_global", "none") if parent_dual_row else "none",
        af2_gate_pass=int(gate_pass),
        success=0,
        full_eval_run=0,
    )
    # Add all standard AF2 metrics (Average_, 1_, 2_)
    row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})

    print(f"  [full] {design_name}: dist-ipAE={row['Average_dist-rest_i_pAE_global']:.3f} binder_RMSD={row['Average_AF2_binder_RMSD']:.2f}")

    # save predicted pdb if desired
    save_af2_pdb(af_res_1, design_name, gate_pass, opt.save_fail_PDB, opt.out_path)

    # AF2 complex gate not passed: write to csv and exit
    if not gate_pass:
        row["failure_reason"] = "bad_AF2_complex"
        all_designs.write_line(row)
        return False

    # if we made it here, AF2 prediction was successful -> run Rosetta
    print(f"  → Running Rosetta Filter on {design_name}...")
    eval_success, eval_props = rosetta_filter(design_name, pmpnn_res, af_res_1, af_res_2, is_target=is_target)

    row.update({"success": int(eval_success), "full_eval_run": 1, **eval_props})
    all_designs.write_line(row)

    if eval_success:
        print(f"  ★ SUCCESS: {design_name}")
        success.write_line(row)
        copy_relaxed_to_success(opt.out_path, design_name)
        return True

    return False


##############################################################################################################################################
# SAMPLE STRUCTURES
##############################################################################################################################################

success_count = 0
attempt = 0

while success_count < opt.num_designs:
    attempt_no = attempt
    attempt += 1
    attempt_success_count = 0
    backbone_id = f"design_{attempt_no}"
    print(f"\n{'='*70}")
    print(f"BACKBONE {backbone_id}   (successes: {success_count}/{opt.num_designs})")
    print(f"{'='*70}")

    # Generate backbone and run optional AF2 cycling
    design, meta = generate_rfd4fx(
        sampler=rfd4_sampler,
        batch=rfd4_batch,
        key=key,
        layout=layout,
        binder_start=binder_start,
        rotation=rotation,
        rot_angle=rot_angle,
        aa_condition=aa_condition,
        resi=resi,
        chain=chain,
        nsteps=opt.rfd4_nsteps,
        max_axis_deviation=opt.rfd4_max_axis_deviation,
        pmpnn=pmpnn,
        transform_fn=transform_fn,
        cycler=cycler_obj,
        use_cycler=opt.use_cycler == "True",
        af2_params=af2_params_1,
        af2_cycler_repeats=opt.af2_cycler_repeats,
        tile_binder_seqs=opt.tile_binder_seqs == "True",
        save_af2cycler_pdb=opt.save_af2cycler_PDB == "True",
        save_cycler_prediction=opt.save_cycler_prediction_PDB == "True",
        cycler_save_path=f"{opt.out_path}/cycles",
        attempt_pdb_path=f"{opt.out_path}/attempts/{backbone_id}.pdb",
        attempt_id=backbone_id,
        dry_run=opt.dry_run == "True",
        golden_target_complex=golden_target_coords,
        paste_golden_first_round=opt.af2cycler_paste_golden_target == "True",
    )
    if meta:
        print(f"  generated target symmetry axis deviation: {meta['target_axis_deviation']:.2f} A")

    if opt.dry_run == "True" or not meta:
        continue

    # Setup target mutations (shared across all sequences on this backbone)
    target_aa, n_masked_sites = apply_target_mutation_mask(opt, design, meta["target_aa"], layout)

    # IF DUAL CHAIN PREDICTION IS ENABLED
    if opt.make_dual_prediction == "True":
        # opt.num_dual_sequences in dual chain prediction for this backbone
        promoted_pmpnn_res, best_dual_row = run_dual_stage(design, meta, target_aa, n_masked_sites, backbone_id, attempt_no)

        if promoted_pmpnn_res is None:
            print(f"  Backbone {backbone_id} discarded: No sequences passed the dual screen.")
            continue

        print(f"  Backbone {backbone_id} promoted to full complex prediction.")
        # First, evaluate the specific sequence that passed the dual prediction screen on this backbone
        if evaluate_single_full_complex(
                promoted_pmpnn_res, backbone_id, attempt_no, best_dual_row["seq_id"],
                best_dual_row["T"], best_dual_row["target_seq"], best_dual_row["binder_seq"],
                n_masked_sites, best_dual_row["n_target_mutations"], best_dual_row):
            success_count += 1
            attempt_success_count += 1

        # if the first dual success sequence was not a full success, design more sequences on the same backbone
        for extra_idx in range(opt.num_sequences):
            if success_count >= opt.num_designs or attempt_success_count >= opt.num_success:
                break

            print(f"  Evaluating extra sequence {extra_idx+1}/{opt.num_sequences} for backbone {backbone_id}...")
            extra_res, extra_T, extra_tgt_seq, extra_bnd_seq, extra_n_mut = design_sequence(design, meta, target_aa, n_masked_sites)

            if evaluate_single_full_complex(
                    extra_res, backbone_id, attempt_no, f"extra_{extra_idx}", extra_T,
                    extra_tgt_seq, extra_bnd_seq, n_masked_sites, extra_n_mut, best_dual_row):
                success_count += 1
                attempt_success_count += 1

    # IF DUAL CHAIN PREDICTION IS NOT ENABLED
    else:
        # First evaluate RFD4's own sequence (binder copy 1, tiled across the copies)
        if opt.rfd4_score_native_sequence == "True":
            native_res, native_full_seq, native_tgt_seq, native_bnd_seq = native_sequence_res(
                design, layout, meta["native_binder_seq"], aa_condition)
            if evaluate_single_full_complex(
                    native_res, backbone_id, attempt_no, "native", 0.0,
                    native_tgt_seq, native_bnd_seq, 0,
                    count_realized_target_mutations(native_full_seq, aa_condition, layout), None):
                success_count += 1
                attempt_success_count += 1

        # Then design solmpnn sequences on the same backbone and evaluate those
        for idx in range(opt.num_sequences):
            if success_count >= opt.num_designs or attempt_success_count >= opt.num_success:
                break

            pmpnn_res, temperature, tgt_seq, bnd_seq, n_mutations = design_sequence(design, meta, target_aa, n_masked_sites)
            if evaluate_single_full_complex(
                    pmpnn_res, backbone_id, attempt_no, idx, temperature,
                    tgt_seq, bnd_seq, n_masked_sites, n_mutations, None):
                success_count += 1
                attempt_success_count += 1

    print(f"  Current total successes: {success_count}/{opt.num_designs}")

print(f"\nDone. {success_count}/{opt.num_designs} successful designs collected.")
