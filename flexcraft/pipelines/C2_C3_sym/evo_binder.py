"""
In-silico binder evolution for C2/C3 symmetric targets.

For each "evolutionary trajectory":
1) Make some designs from scratch (de novo)
Generate "denovo_per_restart" backbones from scratch, predict "seqs_per_backbone_denovo"
PMPNN sequences per backbone with AF2. From the AF2 prediction, get the:
    - distance-restricted ipae (ipae from all binder residues + all target residues within
    dist_restricted_ipae_threshold of the binders)
    - minimum distance of the binder CA to any hotspot CA (or specifically hotspot_target).
    This must be below hotspot_min_dist for the design to be promoted to champion etc.

Champion selection uses the AVERAGE distance-restricted ipAE across both AF2 models
(plus the hotspot proximity check). Submission to full Rosetta evaluation is stricter: 
BOTH AF2 models individually must be below ipae_shortcut_threshold (+ hotspot check). 
The design with the best average distr-ipAE that passes the hotspot check becomes the initial 
champion (regardless of whether full eval passed).

Early-exit: if the best ipAE across ALL de-novo backbones is worse than
"denovo_early_exit_ipae", the trajectory is abandoned to avoid wasting evo cycles.

2) Evolution
Repeat up to "num_evo_cycles" times (with optional extension if any design is below ipae_extension_threshold
in the last evo cycle):

    a) Generate backbones_per_evo_cycle new backbones by partially diffusing the champion.
    Each backbone is scored with seqs_per_backbone_evo sequences.
    Any design that passes the AF2 gate is submitted to full Rosetta evaluation
    immediately. If not successful, extra_seqs are designed for the same BB. 
    If success: break and start a fresh trajectory.
    The best-scoring backbone+sequence across all candidates in the cycle becomes the new
    champion if it strictly improves the average distr-ipAE (independent of full eval outcome).

    b) After all backbones in the cycle are scored, the champion is updated if any improved.

Naming convention:
  - De novo backbone:  trajX_dnY, sequences: trajX_dnY_Z
  - Evo backbone:      trajX_evoY.B, sequences: trajX_evoY.B_Z (B=backbone index 1..N)
  - Extra sequences (scored on a backbone after a failed full eval) are named
    <backbone>_extraK and carry stage "<stage>_extra" (e.g. partial_diff_extra).

A full Rosetta success at ANY stage (denovo, partial_diff, or *_extra) immediately
ends the trajectory and starts a fresh one.
"""

##############################################################################
# IMPORTS
##############################################################################

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pyrosetta as pr

import salad.inference as si
from salad.modules.utils.geometry import index_align

from flexcraft.utils import *
from flexcraft.sequence.mpnn import make_pmpnn
from flexcraft.structure.af import *
from flexcraft.data.data import DesignData
from flexcraft.files.csv import ScoreCSV
from flexcraft.pipelines.C2_C3_sym.af2cycler import af_cycler  # symmetric cycler, NOT flexcraft.protocols.af_cycler
from flexcraft.pipelines.C2_C3_sym.bindcraft_filter_rosetta_only import BindCraftRosettaOnly

from flexcraft.pipelines.C2_C3_sym.evo_common import (
    COMMON_OPTIONS, PLACEMENT_OPTIONS, TARGET_MUTATION_OPTIONS,
    AF2_METRIC_NAMES, ROSETTA_METRIC_NAMES,
    symmetry_parameters, setup_target, parse_residue_spec,
    make_pos_centers, visualize_centers,
    make_model_step, build_layout, make_transform_fn, pick_temperature,
    sample_sequence, apply_target_mutation_mask, count_realized_target_mutations,
    adaptive_start_steps, generate_denovo, generate_partial_diffusion,
    check_af2_template, predict_complex, collect_af2_metrics,
    metric_columns, af2_complex_gate, hotspot_proximity,
    make_golden_template,
    setup_output_dirs, save_af2_pdb, copy_relaxed_to_success,
)

##############################################################################
# PARSE OPTIONS
##############################################################################

opt = parse_options(
    """C2/C3 binder evolution.""",
    **{
        **COMMON_OPTIONS,
        **PLACEMENT_OPTIONS,
        **TARGET_MUTATION_OPTIONS,
        # hotspot proximity guard
        "hotspot_min_dist": 25.0, # check if any binder CA is within this distance (Å) of any hotspot CA in the AF2 prediction
        "hotspot_target": "none", # optionally restrict proximity check to a specific hotspot subset, e.g. "A12,A45"
        # evolutionary loop
        "num_designs": 48, # stop after this many successful designs
        "num_trajectories": 9999,
        "denovo_per_restart": 5,
        "backbones_per_evo_cycle": 5,
        "denovo_early_exit_ipae": 0.8,
        "num_evo_cycles": 10,
        "ipae_extension_threshold": 0.5, # evo extension: add extra cycles if champion ipAE is below this at the last cycle
        "evo_extension_cycles": 5, # how many extra cycles to add for evo extension
        # sequence parameters for binders
        "seqs_per_backbone_denovo": 5,
        "seqs_per_backbone_evo": 5,
        "seqs_per_backbone_good": 20, # extra sequences scored on a backbone after a failed full eval
        # partial diffusion noise range: low steps = high noise; noise is scaled by distr-ipae
        "steps_min": 50,
        "steps_max": 200,
        # whether to make a templated af2 prediction of the champion as the partial diffusion template (to avoid bad templates with binders far away from target)
        "champion_template_predict": "True",
        # overrides of the shared defaults
        "radius": 11.0,
        "min_binder_centre_distance": 5,
        "af2_cycler_repeats": 5,
        "af2cycler_paste_golden_target": "False", # paste golden target before the FIRST cycler round
    }
)


rot_angle, num_binders, num_target_chains = symmetry_parameters(opt.symmetry)
check_af2_template(opt.AF2_template)

setup_output_dirs(opt.out_path)

key = Keygen(opt.seed)

##############################################################################
# MODEL/TARGET SETUP
##############################################################################

config, salad_params = si.make_salad_model("default_ve_scaled", opt.salad_params)

# the target bottom mutation (if enabled) happens inside setup_target, which then re-parses everything
(init_pos, rotation, aa_condition, resi, chain, is_target, cyclic_mask, axis, golden_target_coords, hotspot_mask, coldspot_mask, _) = setup_target(
    opt, config, num_binders, num_target_chains)

target_size = int(is_target.sum())
target_monomer_len = target_size // num_target_chains
binder_monomer_len = opt.num_aa
num_chains = num_target_chains + num_binders

# residue layout + ProteinMPNN sequence ties for the full complex
layout = build_layout(is_target, num_target_chains, num_binders, binder_monomer_len, tie_logits=opt.pmpnn_tie_logits == "True")

# optionally restrict the proximity check to a subset of the hotspots
hotspot_target_mask = parse_residue_spec(opt.hotspot_target, chain, resi)
if hotspot_target_mask is not None and not hotspot_target_mask.any():
    print("WARNING: hotspot_target matched no residues; falling back to all hotspots.")
    hotspot_target_mask = None
if hotspot_target_mask is None:
    hotspot_target_mask = hotspot_mask.copy()

# valid binder starting positions around the hotspots
pos_centers = make_pos_centers(opt, init_pos, is_target, hotspot_mask, coldspot_mask, rotation, rot_angle, num_binders)

if pos_centers.shape[0] == 0:
    print("FATAL: No valid binder starting positions. Adjust radius/clash parameters.")
    sys.exit(1)

if opt.visualize_centers == "True":
    visualize_centers(opt, init_pos, pos_centers)

if opt.dry_run == "True":
    print("Dry run complete, exiting.")
    sys.exit(0)

# salad config
config.clash_lr             = opt.clash_lr
config.compact_lr           = opt.compact_lr
config.contact_lr           = opt.contact_lr
config.relax_cutoff         = opt.relax_cutoff
config.target_size          = target_size
config.fix_center_threshold = opt.fix_center_threshold

# init_data: put the numpy arrays we've prepared (like init_pos, chain, resi...) into a single init_data dictionary
init_data, init_prev = si.data.from_config(
    config, num_aa=init_pos.shape[0], chain_index=chain, residue_index=resi, cyclic_mask=cyclic_mask, init_pos=init_pos)

# salad sampler with dynamic centering for both de novo design and partial diffusion
model_step = make_model_step(config, rotation, is_target, num_binders, rot_angle, opt.symmetry)

salad_sampler = si.Sampler(model_step, prev_threshold=opt.prev_threshold, out_steps=400, timescale="ve(t, sigma_max=80.0)")

# PMPNN
# tie_messages=True is required at construction time; ties only take effect when tie_index/tie_weights are passed
pmpnn = jax.jit(make_pmpnn(opt.pmpnn_params, eps=0.05, tie_messages=opt.pmpnn_tie_messages == "True"))
# post-processing of the raw PMPNN logits
transform_fn = make_transform_fn()

# AF2
af2_params_1 = get_model_haiku_params(model_name="model_1_ptm", data_dir=opt.af2_params, fuse=True)
af2_params_2 = get_model_haiku_params(model_name="model_2_ptm", data_dir=opt.af2_params, fuse=True)
af2_config = model_config("model_1_ptm")
af2_config.model.global_config.use_dgram = False
af2 = jax.jit(make_predict(make_af2(af2_config), num_recycle=4))

# af2 cycler
cycler_obj = af_cycler(
    jax.jit(make_predict(make_af2(af2_config), num_recycle=0)),
    pmpnn, is_target,
    num_subunits=num_binders, rotation_fn=rotation, rot_angle=rot_angle,
    fix_template=opt.fix_template == "True",
    fix_target_coords=opt.fix_target_coords == "True",
    tie_index=layout.tie_index, tie_weights=layout.tie_weights,
) if opt.use_cycler == "True" else None

# Rosetta-only filter
rosetta_filter = BindCraftRosettaOnly(
    opt.out_path,
    set_int=opt.set_rosetta_intf,
    filter=opt.bindcraft_success_filter,
    dist_restricted_ipae_threshold=opt.dist_restricted_ipae_threshold,
)

# PyRosetta
pr.init(f'-ignore_unrecognized_res -ignore_zero_occupancy -mute all -holes:dalphaball {opt.alphaball_path} '
        f'-corrections::beta_nov16 true -relax:default_repeats 1')

# centered golden target acts as reference frame for aligning the partial diffusion templates
# must be padded to the full complex length in salad's atom layout [N, 5 + augment_size, 3]
# binder rows are zero but never used for alignment (weight=is_target)
# this describes the same frame as golden_target_coords which is atom14 

ext_centered = init_pos.copy()

##############################################################################
# OUTPUT CSVs
##############################################################################

detail_score_keys = [
    "design_name", "trajectory", "evo_cycle", "backbone_id", "seq_id", "stage",
    "T", "target_seq", "binder_seq",
    "n_target_masked_sites", "n_target_mutations",
    "start_steps", "parent_rmsd", "parent_binder_rmsd",
    "hotspot_min_dist", "hotspot_pass",
    "avg_dist_rest_ipae", "af2_gate_pass",
    "full_eval_run", "success", "failure_reason",
] + metric_columns(AF2_METRIC_NAMES + ROSETTA_METRIC_NAMES)

all_designs_csv = ScoreCSV(f"{opt.out_path}/all.csv", detail_score_keys, default="none")
success_csv     = ScoreCSV(f"{opt.out_path}/success.csv", detail_score_keys, default="none")

champion_guess_log_keys = [
    "trajectory", "evo_cycle", "stage", "design_name", "backbone_id",
    "binder_seq", "non_guess_avg_dist_rest_ipae",
    "non_guess_hotspot_min_dist", "guess_hotspot_min_dist",
    "guess_avg_dist_rest_ipae",
] + metric_columns(AF2_METRIC_NAMES) + ["guess_model_1_pdb", "guess_model_2_pdb"]

champion_guess_csv = ScoreCSV(f"{opt.out_path}/champion_guess_predict.csv", champion_guess_log_keys, default="none")

evo_log_keys = [
    "trajectory", "evo_cycle", "stage",
    "champion_design_name",
    "champion_dist_rest_ipae",
    "champion_hotspot_min_dist",
    "champion_binder_seq",
    "champion_start_steps",
]
evo_log_csv = ScoreCSV(f"{opt.out_path}/evo_trajectory.csv", evo_log_keys, default="none")


def log_champion(*, trajectory, evo_cycle, champion_info):
    if champion_info is None:
        evo_log_csv.write_line(dict(
            trajectory=trajectory, evo_cycle=evo_cycle, stage="none", champion_design_name="none", champion_dist_rest_ipae=1.0,
            champion_hotspot_min_dist="none", champion_binder_seq="none", champion_start_steps="none"))
        return
    evo_log_csv.write_line(dict(
        trajectory=trajectory, evo_cycle=evo_cycle, stage=champion_info.get("stage", "none"), champion_design_name=champion_info.get("design_name", "none"),
        champion_dist_rest_ipae=round(champion_info.get("avg_dist_rest_ipae", 1.0), 4), champion_hotspot_min_dist=champion_info.get("hotspot_min_dist", "none"),
        champion_binder_seq=champion_info.get("binder_seq", "none"), champion_start_steps=champion_info.get("start_steps", "none"),
    ))

##############################################################################
# HELPER FUNCTIONS
##############################################################################

def af2_champion_template(af_result, golden_coords, is_target):
    """
    Make partial diffusion template for the next round by aligning the champion's AF2 prediction to the initial design
    with weight=is_target to maintain the symmetry parameters.
    """
    af_design = af_result.to_data()
    N = af_design["atom_positions"].shape[0]

    aligned = index_align(
        af_design["atom_positions"],
        jnp.array(golden_coords),
        index=jnp.zeros((N,), dtype=jnp.int32),
        mask=jnp.ones((N,), dtype=jnp.bool_),
        weight=jnp.array(is_target, dtype=jnp.float32))

    return af_design.update(atom_positions=np.array(aligned))


def af2_champion_guess_template(pmpnn_res):
    """
    Optional:  Re-predict the champion with the refined PMPNN/AF2-cycler result supplied
    as an AF2 guess for the binders (normal AF2 target template is still used). The output from model 1 is then 
    aligned to the golden target frame and used as the next partial-diffusion template. 
    """
    champ_template = make_golden_template(pmpnn_res, golden_target_coords, is_target)
    champ_template_aa = jnp.zeros_like(champ_template["aa"])
    champ_template_aa = jnp.where(~is_target, champ_template_aa, champ_template["aa"]) #jnp.where(condition, if_true, if_false) -> mask the residues of the binder, keep the target
    champ_template = champ_template.update(aa=champ_template_aa)

    af_input = (
        AFInput.from_data(pmpnn_res)
        .add_template(champ_template)
        .add_guess(pmpnn_res)
        .block_diagonal(num_sequences=num_chains)
    )
    af_result_1 = af2(af2_params_1, key(), af_input)
    af_result_2 = af2(af2_params_2, key(), af_input)
    champion_template = af2_champion_template(af_result_1, golden_target_coords, is_target)
    return champion_template, af_result_1, af_result_2


def log_champion_guess_prediction(*, trajectory, evo_cycle, champion_info,
                                  pmpnn_res, af_res_1, af_res_2):
    """
    Log the additional AF2-with-guess champion prediction. Not used for anything though.
    """
    if champion_info is None or pmpnn_res is None or af_res_1 is None or af_res_2 is None:
        return

    metrics = collect_af2_metrics([af_res_1, af_res_2], pmpnn_res, is_target, opt.dist_restricted_ipae_threshold)

    prox_dist = hotspot_proximity(af_res_1, is_target, hotspot_target_mask)

    design_name = champion_info.get("design_name", f"traj{trajectory}_evo{evo_cycle}_champion")
    pdb_stem = f"traj{trajectory}_evo{evo_cycle}_{design_name}_guess"
    guess_pdb_dir = f"{opt.out_path}/champion_guess_predict"
    os.makedirs(guess_pdb_dir, exist_ok=True)
    af_res_1.save_pdb(f"{guess_pdb_dir}/{pdb_stem}_model_1.pdb")
    af_res_2.save_pdb(f"{guess_pdb_dir}/{pdb_stem}_model_2.pdb")

    row = dict(
        trajectory=trajectory,
        evo_cycle=evo_cycle,
        stage=champion_info.get("stage", "none"),
        design_name=design_name,
        backbone_id=champion_info.get("backbone_id", "none"),
        binder_seq=champion_info.get("binder_seq", "none"),
        non_guess_avg_dist_rest_ipae=champion_info.get("avg_dist_rest_ipae", "none"),
        non_guess_hotspot_min_dist=champion_info.get("hotspot_min_dist", "none"),
        guess_hotspot_min_dist=round(prox_dist, 2),
        guess_avg_dist_rest_ipae=round(metrics["Average_dist-rest_i_pAE_global"], 4),
        guess_model_1_pdb=f"{pdb_stem}_model_1.pdb",
        guess_model_2_pdb=f"{pdb_stem}_model_2.pdb",
    )
    row.update({k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in metrics.items()})
    champion_guess_csv.write_line(row)
    print(
        f"  [champion guess] {design_name}: "
        f"dist-ipAE={metrics['Average_dist-rest_i_pAE_global']:.3f} "
        f"pLDDT={metrics['1_pLDDT']:.3f} "
        f"hotspot_dist={prox_dist:.1f}Å "
    )


def run_full_eval(design_name: str, pmpnn_result: DesignData, af_res_1, af_res_2):
    success, properties = rosetta_filter(design_name, pmpnn_result, af_res_1, af_res_2, is_target=is_target)

    # Saving of the AF2 complex PDB is handled by score_backbone.
    # Here we only copy the relaxed structure of a full success.
    if success:
        copy_relaxed_to_success(opt.out_path, design_name)
    # do not need to write to CSV here because the caller appends results to the existing row
    return success, properties

def score_backbone(design, meta, *, n_seqs, stage, backbone_id, traj_id, evo_cycle, allow_target_mutations=False, extra_seqs_done=None):
    """
    Score "design" with n_seqs PMPNN sequences, each predicted with both AF2 models.
    If both models are below opt.ipae_shortcut_threshold, run full Roseta eval. 
    If this fails, opt.seqs_per_backbone_good extra sequences are scored once per backbone. 
    """
    # target mutations close to the binder, shared by all sequences on this backbone
    if allow_target_mutations:
        target_aa, n_masked_sites = apply_target_mutation_mask(opt, design, meta["target_aa"], layout)
    else:
        target_aa, n_masked_sites = meta["target_aa"], 0

    best_ipae     = 1.0
    best_info     = None
    best_result   = None
    best_af_res_1 = None
    best_af_res_2 = None
    found_success = False

    # restructured with inner helpers to make sure that normal seqs and "extra seqs" are treated the same

    def _score_one(design_name, seq_id, stage_name):
        """Sample + predict + score one sequence. Returns (row, res, af1, af2r, distr_ipae, gate_pass)."""
        temperature = pick_temperature(opt.pmpnn_temperature)
        res, full_seq, target_seq, binder_seq = sample_sequence(
            design, meta["logit_center"], target_aa, layout,
            pmpnn=pmpnn, transform_fn=transform_fn, key=key,
            temperature=temperature,
            tile_binder_seqs=opt.tile_binder_seqs == "True",
            target_was_masked=n_masked_sites > 0)

        af1, af2r = predict_complex(
            res, layout, af2=af2, af2_params_1=af2_params_1, af2_params_2=af2_params_2,
            key=key, golden_target_coords=golden_target_coords,
            af2_template_mode=opt.AF2_template, num_chains=num_chains)

        metrics = collect_af2_metrics([af1, af2r], res, is_target, opt.dist_restricted_ipae_threshold)

        # champion selection uses the average distance-restricted ipae
        distr_ipae = metrics["Average_dist-rest_i_pAE_global"]

        prox_dist = hotspot_proximity(af1, is_target, hotspot_target_mask)
        prox_pass = prox_dist <= opt.hotspot_min_dist

        # Rosetta gate: both models individually below the threshold, plus the hotspot check
        gate_pass = bool(prox_pass and af2_complex_gate(metrics, opt.ipae_shortcut_threshold))

        row = dict(
            design_name=design_name,
            trajectory=traj_id,
            evo_cycle=evo_cycle,
            backbone_id=backbone_id,
            seq_id=seq_id,
            stage=stage_name,
            T=temperature,
            target_seq=target_seq,
            binder_seq=binder_seq,
            n_target_masked_sites=n_masked_sites,
            # masked sites are an upper bound; PMPNN may re-sample the native residue
            n_target_mutations=count_realized_target_mutations(full_seq, aa_condition, layout),
            start_steps=meta.get("start_steps", "denovo"),
            parent_rmsd=round(float(meta["parent_rmsd"]), 3) if "parent_rmsd" in meta else "none",
            parent_binder_rmsd=round(float(meta["parent_binder_rmsd"]), 3) if "parent_binder_rmsd" in meta else "none",
            hotspot_min_dist=round(prox_dist, 2),
            hotspot_pass=int(prox_pass),
            avg_dist_rest_ipae=round(distr_ipae, 4),
            af2_gate_pass=int(gate_pass),
            full_eval_run=0,
            success="none",
            failure_reason="none",
        )
        row.update({k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in metrics.items()})

        # print status
        status = (f"dist-ipAE={distr_ipae:.3f}  pLDDT={metrics['1_pLDDT']:.3f}  hotspot_dist={prox_dist:.1f}Å")
        if not prox_pass:
            status += "  [HOTSPOT FAIL]"
        print(f"  [score] {design_name}: {status}")

        save_af2_pdb(af1, design_name, gate_pass, opt.save_fail_PDB, opt.out_path)
        return row, res, af1, af2r, distr_ipae, gate_pass

    def _maybe_full_eval(row, res, af1, af2r, design_name, gate_pass):
        """Run Rosetta if the AF2 gate passed. Returns eval_success (bool)."""
        if not gate_pass:
            return False
        print(f"  → AF2 gate passed (distr_ipAE={row['avg_dist_rest_ipae']:.3f}): running Rosetta eval on {design_name}")
        eval_success, eval_props = run_full_eval(design_name, res, af1, af2r)
        row["full_eval_run"] = 1
        row["success"] = int(eval_success)
        row["failure_reason"] = eval_props.get("failure_reason", "none")
        for k, v in eval_props.items():
            if k not in ("success", "failure_reason"):
                row[k] = v
        if eval_success:
            print(f"  ★ SUCCESS: {design_name}")
            success_csv.write_line(row)
        return eval_success

    ##########################################################################
    # main sequence loop
    ##########################################################################

    for idx in range(n_seqs):
        design_name = f"{backbone_id}_{idx}"

        row, pmpnn_res, af_res_1, af_res_2, distr_ipae, gate_pass = _score_one(design_name, idx, stage)

        if _maybe_full_eval(row, pmpnn_res, af_res_1, af_res_2, design_name, gate_pass):
            found_success = True

        all_designs_csv.write_line(row)

        if row["hotspot_pass"] and distr_ipae < best_ipae:
            best_ipae = distr_ipae
            best_info = row
            best_result = pmpnn_res
            best_af_res_1 = af_res_1
            best_af_res_2 = af_res_2

        # If full eval ran and failed: score extra sequences on this backbone (once).
        # Extra sequences can themselves trigger a full eval, but never further extras.
        if (row["full_eval_run"] == 1 and not found_success
                and extra_seqs_done is not None
                and backbone_id not in extra_seqs_done
                and opt.seqs_per_backbone_good > 0):
            extra_seqs_done.add(backbone_id)
            print(f"  Full eval failed; scoring {opt.seqs_per_backbone_good} extra sequences for backbone {backbone_id}.")
            for ex_idx in range(opt.seqs_per_backbone_good):
                ex_name = f"{backbone_id}_extra{ex_idx}"
                ex_row, ex_res, ex_af1, ex_af2, ex_ipae, ex_gate = _score_one(
                    ex_name, f"extra{ex_idx}", f"{stage}_extra")

                if _maybe_full_eval(ex_row, ex_res, ex_af1, ex_af2, ex_name, ex_gate):
                    found_success = True

                all_designs_csv.write_line(ex_row)

                if ex_row["hotspot_pass"] and ex_ipae < best_ipae:
                    best_ipae     = ex_ipae
                    best_info     = ex_row
                    best_result   = ex_res
                    best_af_res_1 = ex_af1
                    best_af_res_2 = ex_af2

                if found_success:
                    # a success at any stage ends scoring; the trajectory will restart
                    break

        if found_success:
            # a success at any stage ends scoring; the trajectory will restart
            break

    return best_ipae, best_info, best_result, best_af_res_1, best_af_res_2, found_success

##############################################################################
# EVOLUTIONARY LOOP
##############################################################################

success_count = 0

for traj_id in range(opt.num_trajectories):
    if success_count >= opt.num_designs:
        break

    print(f"\n{'='*70}")
    print(f"TRAJECTORY {traj_id}  (successes: {success_count}/{opt.num_designs})")
    print(f"{'='*70}")

    # 1) de novo designs
    best_champion_ipae = 1.0
    champion_design    = None
    champion_pmpnn_res = None
    champion_info      = None
    traj_found_success   = False
    traj_extra_seqs_done = set()   # backbone_ids that already ran extra seqs this traj

    for dn_idx in range(opt.denovo_per_restart):
        backbone_id = f"traj{traj_id}_dn{dn_idx}"
        print(f"\n  [de-novo {dn_idx+1}/{opt.denovo_per_restart}] {backbone_id}")

        design, meta = generate_denovo(
            salad_params=salad_params,
            salad_sampler=salad_sampler,
            key=key,
            init_data=dict(init_data),
            init_prev=init_prev,
            pos_centers=pos_centers,
            layout=layout,
            aa_condition=aa_condition,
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
            dry_run=False,
            golden_target_complex=golden_target_coords,
            paste_golden_first_round=opt.af2cycler_paste_golden_target == "True",
        )

        (ipae, best_row, best_res, best_af1, best_af2_r, found_success) = score_backbone(
            design, meta,
            n_seqs=opt.seqs_per_backbone_denovo,
            stage="denovo",
            backbone_id=backbone_id,
            traj_id=traj_id,
            evo_cycle=-1,
            allow_target_mutations=True,
            extra_seqs_done=traj_extra_seqs_done,
        )

        if found_success:
            success_count += 1
            traj_found_success = True
            print(f"  ★ SUCCESS in de-novo! Total: {success_count}/{opt.num_designs}")

        print(f"  [de-novo {dn_idx}] best ipAE = {ipae:.3f}")
        if ipae < best_champion_ipae:
            best_champion_ipae = ipae
            # AF2 prediction aligned to salad design serves as partial diffusion template
            champion_design = (af2_champion_template(best_af1, golden_target_coords, is_target) if best_af1 is not None else design)
            champion_pmpnn_res = best_res
            champion_info = best_row

        if traj_found_success:
            break

    if opt.champion_template_predict == "True":
        # Optionally repredict the final de-novo champion with the design as an AF2 guess for the binders as the partial diffusion template
        if champion_pmpnn_res is not None:
            champion_design, champion_guess_af_res_1, champion_guess_af_res_2 = (af2_champion_guess_template(champion_pmpnn_res))
            log_champion_guess_prediction(
                trajectory=traj_id, evo_cycle=-1, champion_info=champion_info,
                pmpnn_res=champion_pmpnn_res,
                af_res_1=champion_guess_af_res_1,
                af_res_2=champion_guess_af_res_2)

    # log the de-novo champion (evo_cycle = -1)
    log_champion(trajectory=traj_id, evo_cycle=-1, champion_info=champion_info)

    if traj_found_success:
        # new trajectory if success was found
        continue

    if champion_design is None or best_champion_ipae >= opt.denovo_early_exit_ipae:
        print(f"  De-novo best ipAE = {best_champion_ipae:.3f} ≥ early-exit threshold {opt.denovo_early_exit_ipae:.3f}. Restarting trajectory.")
        continue

    print(f"\n  → Initial champion: {champion_info.get('design_name','?')}  ipAE={best_champion_ipae:.3f}")

    # 2) in silico evolution
    total_evo_cycles = opt.num_evo_cycles
    evo_cycle = 0

    while evo_cycle < total_evo_cycles:
        if success_count >= opt.num_designs:
            break

        print(f"\n  [evo cycle {evo_cycle+1}/{total_evo_cycles}] "
              f"champion={champion_info.get('design_name','?')}  "
              f"ipAE={best_champion_ipae:.3f}")

        # check for trajectory extension at the last scheduled cycle
        if evo_cycle == opt.num_evo_cycles - 1:
            if best_champion_ipae < opt.ipae_extension_threshold:
                total_evo_cycles = opt.num_evo_cycles + opt.evo_extension_cycles
                print(f"  → Extending to {total_evo_cycles} cycles (champion ipAE {best_champion_ipae:.3f} < {opt.ipae_extension_threshold:.3f})")

        # best candidate found across all backbones in this cycle
        cycle_best_ipae = best_champion_ipae   # must strictly improve
        cycle_best_design = None
        cycle_best_res = None
        cycle_best_info = None
        cycle_found_success = False

        print(f"  Generating {opt.backbones_per_evo_cycle} backbone(s) from champion")

        for bb_idx in range(1, opt.backbones_per_evo_cycle + 1):
            backbone_id = f"traj{traj_id}_evo{evo_cycle}.{bb_idx}"
            print(f"  [bb {bb_idx}/{opt.backbones_per_evo_cycle}] {backbone_id}")

            # choose start_steps depending on distr_ipae: a good champion gets little noise (refine), a bad one a lot (explore)
            start_steps = adaptive_start_steps(best_champion_ipae, opt.ipae_shortcut_threshold, opt.steps_min, opt.steps_max)
            print(f"  [partial_diff] current_ipae={best_champion_ipae:.3f} → start_steps={start_steps}")

            design, meta = generate_partial_diffusion(
                template=champion_design,
                start_steps=start_steps,
                salad_params=salad_params,
                salad_sampler=salad_sampler,
                key=key,
                config=config,
                layout=layout,
                ext_centered=ext_centered,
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
                dry_run=False,
                golden_target_complex=golden_target_coords,
                paste_golden_first_round=opt.af2cycler_paste_golden_target == "True",
            )

            (ipae, best_row, best_res, best_af1, best_af2_r, found_success) = score_backbone(
                design, meta,
                n_seqs=opt.seqs_per_backbone_evo,
                stage="partial_diff",
                backbone_id=backbone_id,
                traj_id=traj_id,
                evo_cycle=evo_cycle,
                allow_target_mutations=False,
                extra_seqs_done=traj_extra_seqs_done,
            )

            if found_success:
                success_count += 1
                cycle_found_success = True
                print(f"  ★ SUCCESS! Total: {success_count}/{opt.num_designs}")

            print(f"    best ipAE this backbone: {ipae:.3f} (cycle best so far: {cycle_best_ipae:.3f})")

            if ipae < cycle_best_ipae:
                cycle_best_ipae = ipae
                # make this the new partial diffusion template: AF2 realigned to salad
                cycle_best_design = (af2_champion_template(best_af1, golden_target_coords, is_target)
                                     if best_af1 is not None else design)
                cycle_best_res = best_res
                cycle_best_info = best_row

            if cycle_found_success:
                # stop making backbones if successful
                break

        # promote cycle winner to champion if it improved
        improved = (cycle_best_ipae < best_champion_ipae and cycle_best_design is not None)

        if improved:
            print(f"  ✓ Champion updated: {best_champion_ipae:.3f} → {cycle_best_ipae:.3f}  ({cycle_best_info.get('design_name','?')})")
            best_champion_ipae = cycle_best_ipae
            champion_design = cycle_best_design
            champion_pmpnn_res = cycle_best_res
            champion_info = cycle_best_info

            if opt.champion_template_predict == "True":
                # Re-predict the new champion with an AF2 guess to become the template for the next partial diffusion
                if champion_pmpnn_res is not None:
                    champion_design, champion_guess_af_res_1, champion_guess_af_res_2 = (af2_champion_guess_template(champion_pmpnn_res))
                    log_champion_guess_prediction(
                        trajectory=traj_id, evo_cycle=evo_cycle,
                        champion_info=champion_info,
                        pmpnn_res=champion_pmpnn_res,
                        af_res_1=champion_guess_af_res_1,
                        af_res_2=champion_guess_af_res_2)
        else:
            print(f"  ✗ No improvement across {opt.backbones_per_evo_cycle} backbone(s) "
                  f"(best {cycle_best_ipae:.3f} ≥ champion {best_champion_ipae:.3f})")

        # log the champion after the evo cycle is complete
        log_champion(trajectory=traj_id, evo_cycle=evo_cycle, champion_info=champion_info)

        if cycle_found_success:
            break

        evo_cycle += 1

    print(f"\n  Trajectory {traj_id} complete. "
          f"Final champion ipAE = {best_champion_ipae:.3f}. Successes: {success_count}/{opt.num_designs}")

print(f"\nDone. {success_count}/{opt.num_designs} successful designs collected.")
