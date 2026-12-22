##############################################################################################################################################
# IMPORT REQUIRED LIBRARIES AND MODULES
##############################################################################################################################################
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pyrosetta as pr

import salad.inference as si

from flexcraft.utils import *
from flexcraft.sequence.mpnn import make_pmpnn
from flexcraft.structure.af import *
from flexcraft.files.csv import ScoreCSV
from flexcraft.files.pdb import PDBFile
from flexcraft.pipelines.C2_C3_sym.af2cycler import af_cycler  # symmetric cycler, NOT flexcraft.protocols.af_cycler
from flexcraft.pipelines.C2_C3_sym.bindcraft_filter_rosetta_only import BindCraftRosettaOnly

from flexcraft.pipelines.C2_C3_sym.evo_common import (
    COMMON_OPTIONS, TARGET_MUTATION_OPTIONS,
    CHAIN_LETTERS, AF2_METRIC_NAMES, ROSETTA_METRIC_NAMES,
    symmetry_parameters, setup_target,
    make_model_step, build_layout, make_transform_fn, pick_temperature,
    sample_sequence, apply_target_mutation_mask, count_realized_target_mutations,
    parse_start_steps, generate_partial_diffusion,
    check_af2_template, predict_complex, collect_af2_metrics,
    metric_columns, af2_complex_gate,
    align_to_golden, apply_bottom_mutation_to_data,
    setup_output_dirs, save_af2_pdb, copy_relaxed_to_success,
)

##############################################################################################################################################
# SET PARAMETERS
##############################################################################################################################################

opt = parse_options(
    "Use salad to partially diffuse existing C2/C3 symmetric binder complexes.",
    **{
        **COMMON_OPTIONS,
        **TARGET_MUTATION_OPTIONS,
        # hotspots are only used here to identify the "top" of the protein for the bottom mutation
        # partial diffusion specific
        "start_steps": "50-200", # single number "100", range "50-200" or list "100,125,150". Low start_steps = more noise, 400 = no noise
        "partial_diffusion_templates": "path/to/templates", # folder containing partial diffusion template structures
        "reuse_success_as_template": "False", # whether to save successful designs to the partial diffusion template folder to be re-used
        "target_chains": "A,B", # which chains of the template PDBs are the target
        # design parameters
        "num_designs": 48, # how many successful designs we want until we stop running (so designs that pass all filters)
        "num_sequences": 10, # how many sequences to generate with PMPNN per backbone
        "num_success": 1, # per-backbone success criterion: stop designing on this backbone after this many successes
        # AF2 prediction / filtering
        "complex_rmsd_threshold": 40.0, # binder RMSD threshold (AF2 vs design) for the full complex prediction
        # overrides of the shared defaults
        "set_rosetta_intf": "A,B_C", # target chains A,B against the FIRST binder chain only
        "af2_cycler_repeats": 5,
        "save_af2cycler_PDB": "False",
        "seed": 25,
    }
)

# symmetry choice parameters
rot_angle, num_binders, num_target_chains = symmetry_parameters(opt.symmetry)

# check in the beginning if a valid option was submitted to AF2 template 
check_af2_template(opt.AF2_template)

setup_output_dirs(opt.out_path)

key = Keygen(opt.seed)

##############################################################################################################################################
# GOLDEN TARGET SETUP
#
# NOTE: opt.target is the original target structure without binders and without target bottom mutations!
# The symmetry axis, rotation function and AF2 template are all derived from this
# # using the templates instead could lead to accumulating target drift over multiple rounds of partial diffusion
##############################################################################################################################################

config, salad_params = si.make_salad_model("default_ve_scaled", opt.salad_params)

# the target bottom mutation (if enabled) happens inside setup_target, which then re-parses everything
(init_pos, rotation, aa_condition, resi, chain, is_target, cyclic_mask, axis, golden_target_coords, hotspot_mask, coldspot_mask, target_bottom_zone) = setup_target(
    opt, config, num_binders, num_target_chains)

target_size = int(is_target.sum())
target_monomer_len = target_size // num_target_chains
binder_monomer_len = opt.num_aa
num_chains = num_target_chains + num_binders
config.target_size = target_size # important to set this!

# residue layout + ProteinMPNN sequence ties for the full complex
layout = build_layout(is_target, num_target_chains, num_binders, binder_monomer_len, tie_logits=opt.pmpnn_tie_logits == "True")

# centered golden target acts as reference frame for aligning the partial diffusion templates
# must be padded to the full complex length in salad's atom layout [N, 5 + augment_size, 3]
# binder rows are zero but never used for alignment (weight=is_target)
# this describes the same frame as golden_target_coords which is atom14 

ext_centered = jnp.array(init_pos)

print(f"Golden target: {target_size} total target AA, ({num_target_chains} chains x {target_monomer_len} AA), binder {binder_monomer_len} AA x {num_binders} binders -> total {len(is_target)} AA.")

##############################################################################################################################################
# PARTIAL DIFFUSION TEMPLATES
##############################################################################################################################################

# define provided opt.target_chains (e.g. "A,B") as indices
target_chains = np.array([CHAIN_LETTERS.index(c) for c in opt.target_chains.strip().split(",")], dtype=np.int32)

base_path = opt.partial_diffusion_templates
parent_paths = [f for f in os.listdir(base_path) if f.endswith(".pdb") and not f.startswith(".")] # avoid hidden files
if len(parent_paths) == 0:
    print(f"FATAL ERROR: no .pdb templates found in {base_path}.")
    sys.exit(1)
np.random.shuffle(parent_paths) # to avoid always starting from the same template

##############################################################################################################################################
# SET UP MODELS
##############################################################################################################################################

# set config details from opt for salad modelling
config.clash_lr = opt.clash_lr
config.compact_lr = opt.compact_lr
config.contact_lr = opt.contact_lr
config.relax_cutoff = opt.relax_cutoff
config.fix_center_threshold = opt.fix_center_threshold

# shared one-step denoising function
model_step = make_model_step(config, rotation, is_target, num_binders, rot_angle, opt.symmetry)

# wrapper class that runs the full diffusion denoising loop by calling model_step repeatedly
salad_sampler = si.Sampler(model_step,
                           prev_threshold=opt.prev_threshold,
                           out_steps=400,
                           timescale="ve(t, sigma_max=80.0)") #"ve(t, sigma_max=80.0)" specifies how the noise level sigma changes with the time t

# tie_messages=True is required at construction time; ties only take effect when tie_index/tie_weights are passed
pmpnn = jax.jit(make_pmpnn(opt.pmpnn_params, eps=0.05,
                           tie_messages=opt.pmpnn_tie_messages == "True"))

# post-processing of the raw PMPNN logits
transform_fn = make_transform_fn()

# set up AlphaFold2 
af2_params_1 = get_model_haiku_params(model_name="model_1_ptm", data_dir=opt.af2_params, fuse=True)
af2_params_2 = get_model_haiku_params(model_name="model_2_ptm", data_dir=opt.af2_params, fuse=True)
af2_config = model_config("model_1_ptm")
af2_config.model.global_config.use_dgram = False
af2 = jax.jit(make_predict(make_af2(af2_config), num_recycle=4)) #jax compilation of af2, with 4 recycling steps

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
##############################################################################################################################################

score_keys = [
    "design_name", "attempt", "seq_id", "T", "target_seq", "binder_seq",
    "n_target_masked_sites", "n_target_mutations", "start_steps",
    "parent", "parent_rmsd", "parent_binder_rmsd",
    "af2_gate_pass", "full_eval_run", "success", "failure_reason",
] + metric_columns(AF2_METRIC_NAMES + ROSETTA_METRIC_NAMES)

all_designs = ScoreCSV(f"{opt.out_path}/all.csv", score_keys, default="none")
success = ScoreCSV(f"{opt.out_path}/success.csv", score_keys, default="none")

##############################################################################################################################################
# SAMPLE STRUCTURES
##############################################################################################################################################

success_count = 0
_attempt = 0
_parentindex = 0

while success_count < opt.num_designs:
    attempt = _attempt
    _attempt += 1
    attempt_success_count = 0

    # get parent design = partial diffusion template
    parent_index = _parentindex
    _parentindex += 1
    # restart if we've gone through all parent designs in the shuffled list
    if _parentindex >= len(parent_paths):
        _parentindex = 0
    parent_path = opt.partial_diffusion_templates + "/" + parent_paths[parent_index]
    parent_name = ".".join(parent_paths[parent_index].split(".")[:-1])
    print(f"\n{'='*70}")
    print(f"ATTEMPT {attempt}   parent: {parent_name}   (successes: {success_count}/{opt.num_designs})")
    print(f"{'='*70}")

    # load starting PDB file as DesignData
    parent = PDBFile(path=parent_path).to_data()
    parent_is_target = np.asarray((parent.chain_index[:, None] == target_chains).any(axis=-1))

    # confirm that the partial diffusion template has the same residue layout as the golden target
    if (parent_is_target.shape[0] != is_target.shape[0] or not np.array_equal(parent_is_target, np.asarray(is_target))):
        print(f"WARNING: template '{parent_name}' layout ({parent_is_target.shape[0]} residues, "
              f"{int(parent_is_target.sum())} target) does not match the golden target "
              f"({is_target.shape[0]} residues, {target_size} target). Skipping.")
        continue

    # templates should already be bottom mutated like the golden target, but re-mutate just in case (if enabled in opt!)
    if target_bottom_zone is not None:
        parent = apply_bottom_mutation_to_data(parent, is_target, target_bottom_zone)

    # align the template onto the GOLDEN target frame (-> important for symmetry axis + rotation function)
    parent = align_to_golden(parent, golden_target_coords, is_target)

    # partial diffusion start_steps and backbone generation (+ optional af2 cycling)
    design, meta = generate_partial_diffusion(
        template=parent,
        start_steps=parse_start_steps(opt.start_steps),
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
        attempt_pdb_path=f"{opt.out_path}/attempts/design_{attempt}.pdb",
        attempt_id=f"design_{attempt}",
        dry_run=opt.dry_run == "True",
        golden_target_complex=golden_target_coords,
        paste_golden_first_round=opt.af2cycler_paste_golden_target == "True",
    )

    if opt.dry_run == "True" or not meta:
        # if dry_run is set to True, immediately jump back to backbone generation, skip sequence and AF2 modelling etc
        continue

    # everything that is constant for all sequences designed on this backbone
    backbone_info = dict(
        attempt=attempt,
        parent=parent_name,
        parent_rmsd=round(float(meta["parent_rmsd"]), 3),
        parent_binder_rmsd=round(float(meta["parent_binder_rmsd"]), 3),
        start_steps=meta["start_steps"],
    )

    # If target mutations are allowed, mask a symmetric subset of the target interface
    target_aa, n_masked_sites = apply_target_mutation_mask(opt, design, meta["target_aa"], layout)

    # sequence design with ProteinMPNN: iterate up to num_sequences times, but break early once this backbone has produced opt.num_success successful designs
    for idx in range(opt.num_sequences):
        if attempt_success_count >= opt.num_success:
            break

        design_name = f"design_{attempt}_{idx}"
        temperature = pick_temperature(opt.pmpnn_temperature)

        pmpnn_result, full_seq, target_seq, binder_seq = sample_sequence(
            design, meta["logit_center"], target_aa, layout,
            pmpnn=pmpnn, transform_fn=transform_fn, key=key,
            temperature=temperature,
            tile_binder_seqs=opt.tile_binder_seqs == "True",
            target_was_masked=n_masked_sites > 0)

        # AF2 prediction of the full complex (template = golden target or design)
        af2_result_1, af2_result_2 = predict_complex(
            pmpnn_result, layout, af2=af2, af2_params_1=af2_params_1,
            af2_params_2=af2_params_2, key=key,
            golden_target_coords=golden_target_coords,
            af2_template_mode=opt.AF2_template, num_chains=num_chains)

        metrics = collect_af2_metrics([af2_result_1, af2_result_2], pmpnn_result, is_target, opt.dist_restricted_ipae_threshold)

        # AF2 gate for Rosetta: BOTH models must pass the distance-restricted ipAE and the binder RMSD thresholds
        gate_pass = af2_complex_gate(metrics, opt.ipae_shortcut_threshold, opt.complex_rmsd_threshold)

        design_info = dict(
            design_name=design_name,
            seq_id=idx,
            T=temperature,
            target_seq=target_seq,
            binder_seq=binder_seq,
            n_target_masked_sites=n_masked_sites,
            # masked sites are an upper bound; PMPNN may re-sample the native residue
            n_target_mutations=count_realized_target_mutations(full_seq, aa_condition, layout),
            af2_gate_pass=int(gate_pass),
            full_eval_run=0,
            success=0,
            **backbone_info,
        )
        design_info.update({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in metrics.items()})

        print(f"  [full] {design_name}: dist-ipAE={design_info['Average_dist-rest_i_pAE_global']:.3f} "
              f"binder_RMSD={design_info['Average_AF2_binder_RMSD']:.2f}")

        # save predicted pdb if desired
        save_af2_pdb(af2_result_1, design_name, gate_pass, opt.save_fail_PDB, opt.out_path)

        if not gate_pass:
            design_info["failure_reason"] = "bad_AF2_complex"
            all_designs.write_line(design_info)
            continue

        ### RUN ROSETTA FILTER ###
        # relaxation + interface scoring + threshold filtering on the pre-computed AF2 results
        print(f"  → Running Rosetta Filter on {design_name}...")
        eval_success, properties = rosetta_filter(design_name, pmpnn_result, af2_result_1, af2_result_2, is_target=is_target)

        design_info.update(properties)
        design_info.update(success=int(eval_success), full_eval_run=1)
        all_designs.write_line(design_info)

        if not eval_success:
            continue

        # if the design was successful, save the metrics and the relaxed PDB file to "success"
        print(f"  ★ SUCCESS: {design_name}")
        success.write_line(design_info)
        copy_relaxed_to_success(opt.out_path, design_name)
        
        # if set in opt, copy the new success to the template folder to re-use it as a template
        if opt.reuse_success_as_template == "True":
            af2_result_1.save_pdb(f"{opt.partial_diffusion_templates}/{design_name}_new.pdb")
        success_count += 1
        attempt_success_count += 1

    print(f"  Current total successes: {success_count}/{opt.num_designs}")

print(f"\nDone. {success_count}/{opt.num_designs} successful designs collected.")
