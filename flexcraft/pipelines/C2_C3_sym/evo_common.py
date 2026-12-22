from __future__ import annotations

import os
import random
import shutil
from copy import deepcopy
from typing import NamedTuple

import gemmi
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

import salad.inference as si
from salad.aflib.common.protein import from_pdb_string
from salad.modules.utils.geometry import index_mean, index_align, positions_to_ncacocb

from flexcraft.utils import *
from flexcraft.structure.af import *
from flexcraft.data.data import DesignData
from flexcraft.structure.metrics import RMSD
from flexcraft.sequence.sample import *
import flexcraft.sequence.aa_codes as aas


##############################################################################
# 1. CONSTANTS AND SHARED OPTIONS
##############################################################################

# chain letters used to turn hotspot/coldspot/target chain specifications into chain indices
# (same list as flexcraft.rosetta.interface_analyzer uses for set_rosetta_intf)
CHAIN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# standard af2 amino acid code, used to write sequences to the output CSVs
AF2_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"

# metric names for the CSV headers. these lists are expanded with "Average_" / "1_" / "2_" prefixes.

AF2_METRIC_NAMES = [
    "pLDDT", "Binder_pLDDT",
    "pTM", "Binder_pTM", "i_pTM",
    "pAE", "Binder_pAE", "i_pAE",
    "dist-rest_i_pAE_global",
    "AF2_RMSD", "AF2_target_RMSD", "AF2_binder_RMSD",
]

ROSETTA_METRIC_NAMES = [
    "Binder_Energy_Score", "Surface_Hydrophobicity", "Surface_Hydrophobicity_all",
    "binder_sap_score", "binder_sap_per_res",
    "contact_molecular_surface", "ShapeComplementarity",
    "PackStat", "dG", "dSASA", "dG/dSASA",
    "Interface_SASA_%", "Interface_Hydrophobicity",
    "n_InterfaceResidues", "n_InterfaceHbonds", "InterfaceHbondsPercentage",
    "n_InterfaceUnsatHbonds", "InterfaceUnsatHbondsPercentage",
    "Relaxed_RMSD", "Relaxed_target_RMSD", "Relaxed_binder_RMSD",
]

# options shared by all three pipelines (each script overwrites if needed: opt = parse_options(__doc__, **{**COMMON_OPTIONS, "radius": 12.0, ...}))
COMMON_OPTIONS = dict(
    # paths
    salad_params="params/salad/default_ve_scaled-200k.jax",
    pmpnn_params="params/solmpnn/v_48_030.pkl",
    af2_params="params/af/",
    alphaball_path="dependencies/DAlphaBall.gcc", # paths are relative to the flexcraft repo root, as set up by ./download_params.sh
    out_path="out_path",
    target="target.pdb", # target input structure
    # hotspots / coldspots
    hotspots="none", # specific residues on the target that we want the binder to interact with, indicate chain + res, e.g. "A127,A130"
    coldspots="none", # residues on the target that we want to avoid. no specific contact loss, binder centres are just not placed in proximity
    # salad diffusion potentials
    clash_lr=5e-3, # clash function learning rate, basically the strength of the force that pushes clashing atoms apart
    compact_lr=1e-4, # compact function learning rate, the strength of the force that pulls the binder into a compact shape
    contact_lr=1e-2, # contact function learning rate, the strength of the force that pulls the binder towards the target interface
    # Both thresholds below are compared against t = data["t_pos"], which with
    # timescale="ve(t, sigma_max=80.0)" is the noise sigma and runs 80 -> ~0.46 over the loop.
    relax_cutoff=0.0, # the timestep t up until which the target structure is perfectly rigid. 0.0 keeps the target rigid throughout.
    fix_center_threshold=0.5, # below this t, the binder placement center follows the averaged binder COM (dynamic centering, last few steps only).
    prev_threshold=0.9,
    # binder geometry
    num_aa=65, # desired binder length in AA
    symmetry="C2", # symmetry, C2 for homodimers, C3 for homotrimers
    # sequence design
    pmpnn_temperature="0.01,0.1,0.2", # random choice from this list
    pmpnn_tie_messages="False", # tie ProteinMPNN neighbour features across binder copies (not recommended)
    pmpnn_tie_logits="True", # tie ProteinMPNN logits and sequence updates across binder copies (recommended)
    tile_binder_seqs="True", # copy binder 1's sequence onto all binder copies after sampling (to make sure all copies are identical, recommended)
    # af2 cycler
    use_cycler="True",
    fix_template="True", # parameter for the af_cycler that replaces target seq at every step
    fix_target_coords="False", # parameter for af2_cycler that preserves target coordinates exactly
    af2_cycler_repeats=5,
    af2cycler_paste_golden_target="False", # paste the golden target coords into the design before the FIRST cycler round
    save_af2cycler_PDB="False", # whether to save the cycled structure of every af2_cycler round
    save_cycler_prediction_PDB="False", # additionally save the raw AF2 prediction of every af2_cycler round
    # AF2 prediction / filtering
    AF2_template="golden_coords", # which template to use for AF2 prediction: "golden_coords" (parsed in the beginning) or "pmpnn_result" (= current design)
    ipae_shortcut_threshold=0.35, # distance-restricted ipAE threshold that gates Rosetta
    dist_restricted_ipae_threshold=15, # distance of target CA to binder CA to be considered for distr-ipae calculation
    bindcraft_success_filter="default", # default is just bindcraft standard filters. could add more filters to bindcraft_filter.py if desired
    set_rosetta_intf="all_target_all_binder", # which chains to set the interface between for scoring the interface with Rosetta
    # target bottom mutation
    mutate_target_bottom="True", # whether target bottom (= away from hotspots along symmetry axis) should be mutated to glycine to mask artificial interface
    bottom_threshold=10.0, # Distance in Angstroms from the very bottom to mutate to Glycine
    # output/debug
    save_fail_PDB="all", # whether to save PDB files of failed designs. options: "all", "af2complex_success", "none"
    dry_run="False", # if set to True, only generate backbones and save them (no sequence design, AF2...)
    seed=37, # random seed
)


# options for placing the binder centres around the target (only needed for de novo design)

PLACEMENT_OPTIONS = dict(
    radius=11.0, # distance (in Angstroms) from the target hotspots in which the center of the binder will be initially placed
    coldspot_radius=15.0, # distance (in Angstroms) from the target coldspots that we want to avoid
    clash_radius=8.0, # threshold of distance to the target in which a binder center can be placed
    min_binder_centre_distance=8, # minimum distance of the binder centres after symmetry has been applied to avoid binder clashes
    visualize_centers="True", # if True, a PDB file showing all the valid starting positions for the binder around the target is saved
)

# options for redesigning target interface residues with ProteinMPNN.
TARGET_MUTATION_OPTIONS = dict(
    allow_target_mutations="0", # Number of target interface residues allowed to be redesigned by ProteinMPNN, pass as STR.
                                # int (e.g. "0") or a range (e.g. "0-5" for up to 5 mutations)
    redesign_radius=10, # Target residue distance for redesign in Angstrom (if allow_target_mutations > 0)
)


def symmetry_parameters(symmetry: str):
    # return rot_angle, num_binders and num_target chains for a symmetry setting
    if symmetry == "C2":
        return jnp.pi, 2, 2
    if symmetry == "C3":
        return (2 * jnp.pi) / 3, 3, 3
    raise ValueError(f"Please specify a valid symmetry setting (C2 or C3), got '{symmetry}'.")


##############################################################################
# 2. TARGET SETUP
##############################################################################

def centre_axis(pos, chain_index, num_target_chains):
    """
    Center a symmetric target at the origin and derive its symmetry axis.

    Returns
    pos    : centered positions
    rotate : function rotating coordinates around the symmetry axis
    axis   : the symmetry axis vector
    """
    # center the complex at the origin based on the CA atoms
    pos = pos.copy()
    pos -= pos[:, 1].mean(axis=0)
    ca = pos[:, 1]

    unique_chains = jnp.unique(chain_index)
    if len(unique_chains) != num_target_chains:
        raise ValueError(f"centre_axis expected {num_target_chains} chains, found {len(unique_chains)}.")

    # Calculate the 'average' atom positions across all symmetric chains: Sum the CA coordinates of all chains and divide by the number of chains
    # This creates a set of points that lie exactly on (or very close to) the symmetry axis
    summed_ca = jnp.zeros_like(ca[chain_index == unique_chains[0]]) # empty array of same shape as first target chain
    for c_idx in unique_chains:
        summed_ca += ca[chain_index == c_idx]
    center = summed_ca / num_target_chains
    center -= center.mean(axis=0)

    # Singular Value Decomposition (SVD) to find the first principal component (direction of greatest variance) in the dataset; returns (u, s, vh)
    # Since our center points are all on the axis, the first principal component will be the vector pointing along that axis
    _, _, Vh = jnp.linalg.svd(center)
    axis = Vh[0]

    # rotation matrix to rotate around the axis: cpm = cross-product matrix of the axis vector
    cpm = jnp.array([[0, -axis[2], axis[1]],
                     [axis[2], 0, -axis[0]],
                     [-axis[1], axis[0], 0]])
    outer = axis[:, None] * axis[None, :]
    one = jnp.eye(3)

    # take the points x and the angle and build the final rotation matrix (rot), then apply this rotation matrix to all input points (jnp.einsum)
    def rotate(x, angle):
        rot = jnp.cos(angle)*one + jnp.sin(angle)*cpm + (1-jnp.cos(angle))*outer
        return jnp.einsum("ab,i...a->i...b", rot, x)

    return pos, rotate, axis


def parse_target(c, path, num_aa_binder, num_binders, num_target_chains):
    """Load target PDB and build initialisation arrays for target + N binders.
    Also returns the symmetry axis, the rotation function and the "golden" target coordinates (with side chains).
    The golden target coords are used as the AF2 template if desired to prevent target drift."""
    with open(path, "rt") as f:
        structure = from_pdb_string(f.read())

    resi  = structure.residue_index
    chain = structure.chain_index

    # prepare is_target: full-length array (target + binder residues), True for target residues
    is_target = np.zeros(resi.shape[0] + num_binders * num_aa_binder, dtype=np.bool_)
    is_target[:resi.shape[0]] = True

    # convert AF2's standard 37-atom representation to a more compact 14-atom representation
    atom14 = atom37_to_atom14(
        structure.aatype,
        Vec3Array.from_array(structure.atom_positions),
        structure.atom_mask)[0].to_array()

    # create amino acid array for the full system. binders are masked ("20")
    aa_condition = np.concatenate((structure.aatype, np.array(num_binders * num_aa_binder * [20], dtype=np.int32)))

    # convert atom14 structural coordinates to backbone coordinates only for salad initialization
    target_ncacocb = positions_to_ncacocb(atom14)
    target_pos = np.concatenate((target_ncacocb, np.zeros((target_ncacocb.shape[0], c.augment_size, 3), dtype=np.float32)), axis=1)

    # get the centering/rotation logic based on this backbone
    target_centered, rotation, axis = centre_axis(target_pos, chain, num_target_chains)

    # Calculate the translation vector applied by centre_axis (since centre_axis does pos -= pos[:, 1].mean)
    translation_v = target_pos[:, 1].mean(axis=0)

    # Apply EXACT same transformation to the full atom14 array to create our Golden Reference with side chains to prevent target drift
    golden_atom14 = atom14.copy()
    golden_atom14 -= translation_v  # same translation
    golden_atom14 = np.array(rotation(jnp.array(golden_atom14), 0.0)) # apply rotation frame

    # pad the "golden coordinates" with the extra residue positions for the binders so that alignment later doesn't give broadcasting error
    n_total = resi.shape[0] + num_binders * num_aa_binder
    full_golden_coords = np.zeros((n_total, 14, 3), dtype=np.float32)
    full_golden_coords[is_target] = golden_atom14

    # create full pos array. first binder placeholder for ONE binder, then concatenate centered target with N binder placeholders
    binder_ph = np.zeros((num_aa_binder, 5 + c.augment_size, 3), dtype=np.float32)
    init_pos  = np.concatenate([target_centered] + num_binders * [binder_ph])

    # full resi array: concatenate target indices + N copies of (0..num_aa)
    resi_full  = np.concatenate([resi] + num_binders * [np.arange(num_aa_binder, dtype=np.int32)])

    # build chain index: assign new unique chain IDs for the binders - find the max chain ID of the target and increment:
    max_c = chain.max()
    chain_full = np.concatenate([chain] + [np.full(num_aa_binder, max_c + i + 1, dtype=np.int32) for i in range(num_binders)])

    cyclic_mask = np.zeros_like(chain_full, dtype=np.bool_)
    return init_pos, rotation, aa_condition, resi_full, chain_full, is_target, cyclic_mask, axis, full_golden_coords


def parse_residue_spec(spec, chain_arr, resi_arr):
    """Turn a residue specification like "A127,A130" into a boolean mask over all residues. Returns None if "spec" is "none"."""
    if spec == "none":
        return None
    rs = np.array([
        [CHAIN_LETTERS.index(r.strip()[0]), int(r.strip()[1:])]
        for r in spec.strip().split(",")], dtype=np.int32)
    return ((rs[:, 0] == chain_arr[:, None]) &
            (rs[:, 1] == resi_arr[:, None])).any(axis=1)


def parse_hotspot_mask(spec, chain_arr, resi_arr, is_target_arr):
    """Hotspot mask. If no hotspots are given, the entire target counts as hotspot."""
    mask = parse_residue_spec(spec, chain_arr, resi_arr)
    if mask is None:
        # first chain is hotspot because symmetry is applied later on anyways
        first_chain_id = chain_arr[is_target_arr][0]
        return is_target_arr & (chain_arr == first_chain_id)
    return mask


def perform_bottom_mutation(opt, init_pos, is_target, hotspot_mask, axis):
    """
    Mutate the "bottom" of the protein (all residues within opt.bottom_threshold to the most bottom residue) to Glycine.
    - project all CA and hotspot CA onto the symmetry axis
    - identify the "top" of the protein via the hotspots (where is the hotspot mean position on the axis); thereby find the most bottom residue
    - mutate all residues within opt.bottom_threshold distance to the most bottom residue in Gemmi, remove sidechains and save target_mutated.pdb
    - information about mutated residues is stored in the pdb b-factors for visualization
    """
    # project all CA onto the axis
    target_ca    = init_pos[is_target][:, 1]
    projections  = np.dot(target_ca, axis)
    hotspot_ca   = init_pos[hotspot_mask][:, 1]
    hotspot_proj = np.dot(hotspot_ca, axis)

    # identify top and bottom via the hotspot mean position on the axis
    if np.mean(hotspot_proj) > np.mean(projections):
        bottom_val = np.min(projections)
        is_bottom_zone  = projections < (bottom_val + opt.bottom_threshold)
    else:
        bottom_val = np.max(projections)
        is_bottom_zone  = projections > (bottom_val - opt.bottom_threshold)

    st = gemmi.read_structure(opt.target)

    # use the first CA in original PDB for alignment vector - we need to make sure orientation is the exact same
    model_ca_start = init_pos[0, 1]
    first_ca_orig  = None
    for res in st[0][0]:
        for atom in res:
            if atom.name == "CA":
                first_ca_orig = atom.pos
                break
        if first_ca_orig:
            break

    if first_ca_orig:
        # find translation vector to position target structure exactly like salad structure
        tv = gemmi.Position(*model_ca_start) - first_ca_orig
        for model in st:
            for chain in model:
                for res in chain:
                    for atom in res:
                        atom.pos = atom.pos + tv

    # apply mutations
    backbone_names = ["N", "CA", "C", "O"]
    res_counter    = 0
    for model in st:
        for chain in model:
            for res in chain:
                if res_counter >= len(is_bottom_zone):
                    break
                # b factors will be used to visualize mutations
                for atom in res:
                    atom.b_iso = 0.0
                if is_bottom_zone[res_counter]:
                    res.name = "GLY"
                    for j in range(len(res) - 1, -1, -1):
                        if res[j].name not in backbone_names:
                            del res[j]
                    for atom in res:
                        atom.b_iso = 100.0
                res_counter += 1

    out_path = f"{opt.out_path}/target_mutated.pdb"
    st.write_pdb(out_path)
    print(f"Target bottom mutation: {np.sum(is_bottom_zone)} residues mutated to GLY. Saved {out_path}")
    # also return is_bottom_zone so it can be re-applied to partial diffusion templates
    return out_path, is_bottom_zone


def setup_target(opt, config, num_binders, num_target_chains):
    """
    Parse the target. If opt.mutate_target_bottom is enabled, mutate to GLY and re-parse everything from the 
    mutated structure, also re-set opt.target.
    """
    (init_pos, rotation, aa_condition, resi, chain, is_target, cyclic_mask, axis, golden_target_coords) = parse_target(
        config, opt.target, opt.num_aa, num_binders, num_target_chains)

    hotspot_mask  = parse_hotspot_mask(opt.hotspots, chain, resi, is_target)
    coldspot_mask = parse_residue_spec(opt.coldspots, chain, resi)

    if opt.mutate_target_bottom == "True":
        opt.target, is_bottom_zone = perform_bottom_mutation(
            opt, init_pos, is_target, hotspot_mask, axis)
        (init_pos, rotation, aa_condition, resi, chain, is_target,
         cyclic_mask, axis, golden_target_coords) = parse_target(
            config, opt.target, opt.num_aa, num_binders, num_target_chains)
        hotspot_mask  = parse_hotspot_mask(opt.hotspots, chain, resi, is_target)
        coldspot_mask = parse_residue_spec(opt.coldspots, chain, resi)
    else:
        is_bottom_zone = None

    return (init_pos, rotation, aa_condition, resi, chain, is_target, cyclic_mask,
            axis, golden_target_coords, hotspot_mask, coldspot_mask, is_bottom_zone)


def make_pos_centers(opt, init_pos, is_target, hotspot_mask, coldspot_mask, rotation, rot_angle, num_binders):
    """
    Build the set of valid binder starting positions: construct a sphere of 1000 starting positions with opt.radius around each hotspot.
    Discard positions that clash with the target, are near a coldspot, or are too close to their own symmetric copies.
    """
    target_ca = init_pos[is_target][:, 1]
    hotpos = init_pos[:, 1][hotspot_mask]

    sphere = np.random.randn(hotpos.shape[0], 1000, 3)
    # calculate the length of each 3D vector (origin to point); then divide vectors by their own length
    # now we have a unit sphere around the ori that can be scaled to opt.radius
    sphere /= np.linalg.norm(sphere, axis=-1, keepdims=True)
    sphere *= opt.radius
    # move scaled sphere of points to hotspot CA
    sphere += hotpos[:, None]
    # reshape (num_hotspots, 1000, 3) to (num_hotspots*1000, 3) so we have a full collection of starting positions to filter
    sphere  = sphere.reshape(-1, 3)

    # only keep starting points at a minimum distance (opt.clash_radius) to target CA atoms
    good = (np.linalg.norm(sphere[:, None] - target_ca[None, :], axis=-1) > opt.clash_radius).all(axis=1)

    # remove starting points close to coldspots
    if coldspot_mask is not None:
        coldspot_ca = init_pos[coldspot_mask][:, 1]
        good = good & (np.linalg.norm(sphere[:, None] - coldspot_ca[None, :], axis=-1) > opt.coldspot_radius).all(axis=1)

    pos_centers_jax = jnp.array(sphere[good])

    # only keep centers that have a minimum distance to each other in symmetric binders (-> not too close to axis)
    rot1  = rotation(pos_centers_jax, rot_angle)
    dist1 = jnp.linalg.norm(pos_centers_jax - rot1, axis=-1)
    valid = dist1 >= opt.min_binder_centre_distance
    if num_binders == 3:
        rot2  = rotation(pos_centers_jax, 2 * rot_angle)
        dist2 = jnp.linalg.norm(pos_centers_jax - rot2, axis=-1)
        valid = valid & (dist2 >= opt.min_binder_centre_distance)

    pos_centers = np.array(pos_centers_jax[valid])
    print(f"Found {pos_centers.shape[0]} valid binder starting positions.")
    return pos_centers


def visualize_centers(opt, init_pos, pos_centers):
    # writes a pdb files with all valid binder starting positions as water molecules
    target = gemmi.read_structure(opt.target)
    model  = target[0]
    model_ca_start = init_pos[0, 1]

    # align the gemmi structure to init_pos via the first CA
    first_ca_orig = None
    for gch in model:
        for res in gch:
            for a in res:
                if a.name == "CA":
                    first_ca_orig = a.pos
                    break
            if first_ca_orig: break
        if first_ca_orig: break
    if first_ca_orig:
        tv = gemmi.Position(*model_ca_start) - first_ca_orig
        for gch in model:
            for res in gch:
                for a in res:
                    a.pos = a.pos + tv

    viz_chain = gemmi.Chain("X")
    for i, cp in enumerate(pos_centers):
        r = gemmi.Residue(); r.name = "HOH"; r.seqid = gemmi.SeqId(str(i + 1))
        a = gemmi.Atom(); a.name = "O"; a.pos = gemmi.Position(*cp)
        r.add_atom(a); viz_chain.add_residue(r)
    model.add_chain(viz_chain)

    out_name = f"{opt.out_path}/target_centers.pdb"
    target.write_pdb(out_name)
    print(f"Saved centre visualisation to {out_name}")


##############################################################################
# 3. SALAD MODEL STEP
##############################################################################

def make_model_step(config, rotation, is_target, num_binders, rot_angle, symmetry):
    cfg = deepcopy(config)
    cfg.eval = True

    @hk.transform
    def step(data, prev):
        noise   = si.StructureDiffusionNoise(cfg)
        predict = si.StructureDiffusionPredict(cfg)

        pos      = data["pos"]
        base_pos = pos
        resi     = data["residue_index"]
        chain    = data["chain_index"]
        center   = data["center"]
        t        = data["t_pos"][0]

        binder_size = (pos.shape[0] - cfg.target_size) // num_binders

        ## CORE SYMMETRY LOGIC ##
        # enforce symmetry on the noisy coordinates before guidance potentials (clash, compact, contact) are applied
        # dynamic centering: 
            # in early steps (t > config.fix_center_threshold), the original binder center of mass from "data" is used 
            # so the binder doesn't drift before the structure is sufficiently denoised
            # at later steps (t <= config.fix_center_threshold), the current averaged COM is used to allow binder movement
        if symmetry == "C2":
            # define binder coordinates
            b1 = pos[cfg.target_size:-binder_size]
            b2 = pos[-binder_size:]

            # compute per-binder COMs before centering
            b1_com = b1[:, 1].mean(axis=0)
            b2_com = b2[:, 1].mean(axis=0)

            # rotate b2 COM onto b1 frame and average
            b2_com_rotated = rotation(b2_com[None, None, :], rot_angle)[0, 0]
            avg_com = (b1_com + b2_com_rotated) / 2

            # use averaged COM for later denoising steps (dynamic centering)
            center = jnp.where(t > cfg.fix_center_threshold, center, avg_com)

            # center each binder copy at the origin
            b1 -= b1[:, 1].mean(axis=0)
            b2 -= b2[:, 1].mean(axis=0)

            # average to get symmetric prototype
            proto = (b1 + rotation(b2, rot_angle)) / 2
            b1f   = proto + center[None, None, :]
            b2f   = rotation(b1f, rot_angle)
            pos   = pos.at[cfg.target_size:].set(jnp.concatenate([b1f, b2f]))

        elif symmetry == "C3":
            b1s = cfg.target_size
            b2s = b1s + binder_size
            b3s = b2s + binder_size
            b1 = pos[b1s:b2s]; b2 = pos[b2s:b3s]; b3 = pos[b3s:]

            # compute per-binder COMs before centering
            b1_com = b1[:, 1].mean(axis=0)
            b2_com = b2[:, 1].mean(axis=0)
            b3_com = b3[:, 1].mean(axis=0)

            # rotate b2 and b3 COMs onto b1 frame, then average all three
            b2_com_rotated = rotation(b2_com[None, None, :], 2 * rot_angle)[0, 0]
            b3_com_rotated = rotation(b3_com[None, None, :], rot_angle)[0, 0]
            avg_com = (b1_com + b2_com_rotated + b3_com_rotated) / 3

            # use averaged COM for later denoising steps (dynamic centering)
            center = jnp.where(t > cfg.fix_center_threshold, center, avg_com)

            # center each binder copy at the origin
            b1 -= b1[:, 1].mean(axis=0)
            b2 -= b2[:, 1].mean(axis=0)
            b3 -= b3[:, 1].mean(axis=0)

            # average to get symmetric prototype
            proto = (b1 + rotation(b2, 2 * rot_angle) + rotation(b3, rot_angle)) / 3
            b1f = proto + center[None, None, :]
            b2f = rotation(b1f, rot_angle)
            b3f = rotation(b1f, 2 * rot_angle)
            pos = pos.at[cfg.target_size:].set(jnp.concatenate([b1f, b2f, b3f]))
        else:
            raise ValueError(f"Unsupported symmetry: {symmetry}")

        ## COMPACTNESS: compute compact step to ensure monomer globularity (applied to all chains) ##
        ca = pos[:, 1]
        mean_pos = index_mean(ca, chain, jnp.ones_like(chain, dtype=jnp.bool_)[:, None]) # centre of mass for each chain
        # for each atom, a vector pointing from the atom towards its chain's center -> pulls chains into a compact, globular shape
        compact_step = cfg.compact_lr * (mean_pos[:, None] - pos)

        ## CLASH: move clashing residues further away from each other ##
        clash_step = cfg.clash_lr * si.contacts.clash_step(pos, resi, chain, threshold=8.0)

        ## CONTACT: encourage the binder to touch/be near the target ##
        # contact_mask is True only for pairs where one atom is on the target and the other on a binder
        contact_mask = is_target[:, None] * (~is_target)[None, :]
        def contact_loss(ca_in, d0=4.0, r0=8.0): # d0 is the ideal distance (here: 4A)
            eps = 1e-6
            ca_v = Vec3Array.from_array(ca_in)
            rij  = (ca_v[:, None] - ca_v[None, :]).norm()
            sij  = (1 - ((rij - d0) / r0)**6 + eps) / \
                   (1 - ((rij - d0) / r0)**12 + eps)
            return (sij * contact_mask).mean()
        
        # the gradient points atoms in the direction that most effectively improves the contacts
        contact_step = cfg.contact_lr * jax.grad(contact_loss)(ca)[:, None]

        # apply the three guidance vectors, scaled by t: strong guidance early (high t), less and less later
        pos = pos + t * (compact_step + clash_step + contact_step)
        # center positions prior to noising
        pos = pos - index_mean(pos[:, 1], data["batch_index"],
                               data["mask"][:, None])[:, None]
        data["pos"] = pos
        data.update(noise(data))
        out, prev = predict(data, prev)

        # align output to the input structure, using only target amino acids for alignment
        N = out["pos"].shape[0]
        out["pos"] = index_align(
            out["pos"], base_pos,
            index=jnp.zeros((N,), dtype=jnp.int32),
            mask=data["mask"],
            weight=jnp.array(is_target, dtype=jnp.float32))

        # While t exceeds relax_cutoff, ignore the model's structure prediction for the target and paste the
        # original target coordinates back in, to prevent corrupting the fixed target. In the final, low-noise
        # steps the constraint is relaxed to allow for minor interface adjustments.
        out["pos"] = jnp.where(
            t > cfg.relax_cutoff,
            out["pos"].at[:cfg.target_size, :5].set(base_pos[:cfg.target_size, :5]),
            out["pos"])
        return out, prev
    # return haiku-transformed one-step denoising function
    return step.apply


##############################################################################
# 4. RESIDUE LAYOUT AND SEQUENCE DESIGN
##############################################################################

class SymmetryLayout(NamedTuple):
    """
    Residue layout of one target (num_target_chains copies) plus num_binders symmetric binder copies, together with the ProteinMPNN sequence ties.
    "tied" is False when the tie arrays are the identity, i.e. when pmpnn_tie_logits is turned off.
    """
    is_target: np.ndarray
    num_target_chains: int
    num_binders: int
    target_size: int
    target_monomer_len: int
    binder_monomer_len: int
    tie_index: jnp.ndarray
    tie_weights: jnp.ndarray
    tied: bool


def build_layout(is_target, num_target_chains, num_binders, binder_monomer_len, tie_logits=True):
    """
    Build the residue layout and the ProteinMPNN tie arrays for the full complex.
    - binder copies are tied so they share one sequence (-> symmetric binders!)
    - target is untied to avoid obscuring it for pmpnn seq design
    - if tie_logits=False, the arrays contain unique indices for all binder residues (-> untied!)
    """
    total_len = len(is_target) # is_target has a position for every residue in the complex including binders
    target_size = int(np.sum(is_target)) # target residues are set to True in is_target

    # make unique indices for everything first, then overwrite with tied indices where wanted
    tie_index = np.arange(total_len, dtype=np.int32)
    tie_weights = np.ones(total_len, dtype=np.float32)

    if tie_logits:
        binder_monomer_indices = np.arange(target_size, target_size + binder_monomer_len)
        for b in range(num_binders):
            s = target_size + b * binder_monomer_len
            tie_index[s:s + binder_monomer_len]   = binder_monomer_indices
            tie_weights[s:s + binder_monomer_len] = 1.0 / num_binders

    return SymmetryLayout(
        is_target=is_target,
        num_target_chains=num_target_chains,
        num_binders=num_binders,
        target_size=target_size,
        target_monomer_len=target_size // num_target_chains,
        binder_monomer_len=binder_monomer_len,
        tie_index=jnp.asarray(tie_index),
        tie_weights=jnp.asarray(tie_weights),
        tied=tie_logits)


def make_transform_fn():
    # post-processing of raw pmpnn logits
    return lambda center, do_center, T: transform_logits((
        toggle_transform(center_logits(center), use=do_center), # avoid always predicting the most common amino acids
        scale_by_temperature(T),                                # low T = pick best AA, high T = more explorative
        forbid("C", aas.PMPNN_CODE),                            # forbid cysteines in the binder
        norm_logits,
    ))


def pick_temperature(spec):
    """Pick a random PMPNN sampling temp from the provided list (comma-separated)"""
    return float(random.choice(spec.split(",")))


def get_logit_center(pmpnn, key, design, target_aa, layout):
    pmpnn_input = design.update(aa=target_aa, tie_index=layout.tie_index, tie_weights=layout.tie_weights)
    return pmpnn(key(), pmpnn_input)["logits"][layout.target_size:].mean(axis=0)


def sample_sequence(design, logit_center, target_aa, layout, *,
                    pmpnn, transform_fn, key, temperature,
                    tile_binder_seqs=True, target_was_masked=False):
    """
    Sample one tied PMPNN sequence for the full complex and symmetrise it.
    target_seq and binder-seq are the sequences of ONE target and binder monomer each.
    """
    logit_transform = transform_fn(logit_center, True, temperature)
    pmpnn_sampler   = sample(pmpnn, logit_transform=logit_transform)

    pmpnn_input = design.update(aa=target_aa,
                                tie_index=layout.tie_index,
                                tie_weights=layout.tie_weights)
    res, _ = pmpnn_sampler(key(), pmpnn_input) # actual sequence sampling step
    res = pmpnn_input.update(aa=aas.translate(res["aa"], aas.PMPNN_CODE, aas.AF2_CODE))

    full_seq = np.array(res["aa"]).flatten()

    # enforce target symmetry (only relevant when target redesign was enabled) by tiling first chain
    if target_was_masked:
        full_seq[:layout.target_size] = np.tile(full_seq[:layout.target_monomer_len], layout.num_target_chains)

    # binders should already have same sequences if their design was tied; warn if they differ
    binder_all = full_seq[~np.asarray(layout.is_target)]
    sym_binder = np.tile(binder_all[:layout.binder_monomer_len], layout.num_binders)
    if layout.tied and not np.array_equal(binder_all, sym_binder):
        n_diff = int((binder_all != sym_binder).sum())
        print(f"  WARNING: binder subunits differed at {n_diff} positions before tiling — sequence ties are not being applied correctly.")

    if tile_binder_seqs:
        full_seq[~np.asarray(layout.is_target)] = sym_binder
    else:
        print("  WARNING: Binder tiling not enabled! This will yield different sequences for the binders.")

    res = res.update(aa=full_seq)

    target_seq = "".join([AF2_AA_ORDER[i] if i < 20 else "X"
                          for i in full_seq[:layout.target_monomer_len]])
    binder_seq = "".join([AF2_AA_ORDER[i] if i < 20 else "X"
                          for i in full_seq[layout.target_size:
                                            layout.target_size + layout.binder_monomer_len]])
    return res, full_seq, target_seq, binder_seq


def apply_target_mutation_mask(opt, design, target_aa, layout):
    """
    Mask a symmetric subset of target interface residues so PMPNN can redesign them.
    The same positions are masked on every target monomer, so the target stays symmetric.
    """
    parts = opt.allow_target_mutations.split("-")
    if len(parts) == 1:
        desired = int(parts[0])
    elif len(parts) == 2:
        desired = np.random.randint(int(parts[0]), int(parts[1]) + 1)
    else:
        raise ValueError("allow_target_mutations must be an int passed as a string ('0') or a range ('0-3').")

    if desired <= 0:
        return target_aa, 0

    is_target = layout.is_target
    ca = design["atom_positions"][:, 1]
    # pairwise distance matrix between target and binder CA
    dist_matrix = np.linalg.norm(ca[is_target, None] - ca[None, ~is_target], axis=-1)
    # target residues at the interface (within opt.redesign_radius of any binder residue)
    is_interface_target = (dist_matrix < opt.redesign_radius).any(axis=1)

    global_interface_indices = np.where(np.asarray(is_interface_target))[0]
    # collapse the interface definition from all target chains onto a single canonical monomer
    local_interface_indices  = np.unique(global_interface_indices % layout.target_monomer_len)

    # the number of allowed target mutations is also limited by the size of the interface
    n_mut = min(len(local_interface_indices), desired)
    if n_mut == 0:
        return target_aa, 0

    selected_local = np.random.choice(local_interface_indices, size=n_mut, replace=False)
    # expand the local indices back to global indices for ALL target chains
    symmetric_idx = np.concatenate([selected_local + ti * layout.target_monomer_len
                                    for ti in range(layout.num_target_chains)])
    target_aa = target_aa.at[symmetric_idx].set(20)
    print(f"  Masked {len(symmetric_idx)} target residues (symmetric copies of {n_mut} sites).")
    return target_aa, n_mut


def count_realized_target_mutations(full_seq, aa_condition, layout):
    # how many target residues actually differed from the input? pmpnn may pick same AA again
    native  = np.asarray(aa_condition)[:layout.target_monomer_len]
    sampled = np.asarray(full_seq)[:layout.target_monomer_len]
    return int((native != sampled).sum())


##############################################################################
# 5. GENERATION
##############################################################################

def parse_start_steps(spec):
    """
    Parse a partial diffusion start_steps specification. 
    - either a single number ("100")
    - or a range ("100-150")
    - or a comma-separated list of options ("100,125,150")
    Low start_steps = more noise = broader exploration during partial diffusion. 
    """
    step_range = spec.split("-")
    step_comma = spec.split(",")

    if len(step_range) == 2 and len(step_comma) == 1:
        # range was given; pull random number from range
        start_steps = int(np.random.randint(int(step_range[0]), int(step_range[1]) + 1))
        print(f"start_steps chosen from range: {start_steps}")
    elif len(step_comma) > 1 and len(step_range) == 1:
        # comma-separated list of defined start step options was given; pull one from there
        start_steps = int(np.random.choice(step_comma))
        print(f"start_steps chosen from list: {start_steps}")
    elif len(step_comma) == 1 and len(step_range) == 1:
        start_steps = int(spec)
        print(f"Using provided start_steps: {start_steps}")
    else:
        raise ValueError("Incorrect format for start_steps. Can be comma-separated list of options '100,125,150', range '100-150' or a defined number '100'.")
    return start_steps


def adaptive_start_steps(
    current_ipae: float,
    success_threshold: float = 0.2,
    steps_min: int = 50,    # low start_steps = lots of noise = broad exploration
    steps_max: int = 200,   # high start_steps = little noise = refinement
) -> int:
    """
    Adaptive noise scheduler, maps dist-restricted ipAE to start_steps.
      ipAE >= upper -> steps_min (bad distr-ipae -> high noise -> explore)
      ipAE == success_threshold -> steps_max (near threshold -> min noise -> refine)
    """
    upper      = 0.9
    noise_frac = (current_ipae - success_threshold) / (upper - success_threshold)
    noise_frac = float(np.clip(noise_frac, 0.0, 1.0))
    steps = int(round(steps_max - noise_frac * (steps_max - steps_min)))
    return steps


def run_cycler(design, target_aa, logit_center, layout, *,
               pmpnn, transform_fn, key, cycler, af2_params, af2_cycler_repeats,
               tile_binder_seqs=True,
               save_af2cycler_pdb=False, save_cycler_prediction=False, cycler_save_path="", attempt_id="0",
               golden_target_complex=None, paste_golden_first_round=True):
    # make a "solid" low-temperature sequence from the salad backbone first, to avoid cycling based on the salad sequence logits
    cycled, _, _, _ = sample_sequence(
        design, logit_center, target_aa, layout,
        pmpnn=pmpnn, transform_fn=transform_fn, key=key,
        temperature=0.01, tile_binder_seqs=tile_binder_seqs)

    # Optionally replace the salad target coordinates with the golden target coords before the first cycle,
    # so the cycler does not start from a drifted target. 
    # If fix_target_coords="True", the cycler then keeps those target coords fixed for all cycles.
    # both generally hurt performance; it seems that some target movement (refinement?) helps with success rates
    if paste_golden_first_round and golden_target_complex is not None:
        cycled = paste_golden_target(cycled, golden_target_complex, layout.is_target)

    for idc in range(af2_cycler_repeats):
        cycled, predicted, _ = cycler(af2_params, key, cycled, cycle_mask=~layout.is_target)
        if save_af2cycler_pdb and cycler_save_path:
            cycled.save_pdb(f"{cycler_save_path}/{attempt_id}_update_cycle_{idc}.pdb")
        if save_cycler_prediction and cycler_save_path:
            predicted.save_pdb(f"{cycler_save_path}/{attempt_id}_pred_cycle_{idc}.pdb")

    # make sure the cycled complex is still in the golden target frame
    if golden_target_complex is not None:
        cycled = align_to_golden(cycled, golden_target_complex, layout.is_target)
    return cycled


def generate_denovo(
    *,
    salad_params,
    salad_sampler,
    key,
    init_data: dict,
    init_prev,
    pos_centers: np.ndarray,
    layout: SymmetryLayout,
    aa_condition: np.ndarray,
    pmpnn,
    transform_fn,
    cycler=None,
    use_cycler: bool = True,
    af2_params=None,
    af2_cycler_repeats: int = 5,
    tile_binder_seqs: bool = True,
    save_af2cycler_pdb: bool = False,
    save_cycler_prediction: bool = False,
    cycler_save_path: str = "",
    attempt_pdb_path: str = "",
    attempt_id: str = "0",
    dry_run: bool = False,
    golden_target_complex: np.ndarray = None,
    paste_golden_first_round: bool = True,
) -> tuple[DesignData, dict]:
    """
    Generate one de-novo binder backbone and run the af2-cycler if requested.

    Returns
    design : DesignData
    meta   : dict with keys pos_center, target_aa, logit_center (empty for a dry run)
    """
    is_target = layout.is_target

    # pick a random center from the list of valid centers
    pos_center = pos_centers[np.random.randint(0, pos_centers.shape[0])]
    init_data["center"] = pos_center
    init_data["pos"] = jnp.where(is_target[:, None, None], init_data["pos"], pos_center)
    init_data["aa_condition"] = aa_condition

    design = salad_sampler(salad_params, key(), init_data, init_prev)
    if isinstance(design, list):
        design = design[0]
    design = data_from_protein(si.data.to_protein(design))

    if attempt_pdb_path:
        design.save_pdb(attempt_pdb_path)

    if dry_run:
        return design, {}

    # base input for PMPNN: binders are masked (20), the target is fixed
    target_aa = jnp.where(is_target, aas.translate(aa_condition, aas.AF2_CODE, aas.PMPNN_CODE), 20)

    # get pmpnn logit center for the designed backbone 
    logit_center = get_logit_center(pmpnn, key, design, target_aa, layout)

    if use_cycler and cycler is not None:
        design = run_cycler(
            design, target_aa, logit_center, layout,
            pmpnn=pmpnn, transform_fn=transform_fn, key=key,
            cycler=cycler, af2_params=af2_params,
            af2_cycler_repeats=af2_cycler_repeats,
            tile_binder_seqs=tile_binder_seqs,
            save_af2cycler_pdb=save_af2cycler_pdb,
            save_cycler_prediction=save_cycler_prediction,
            cycler_save_path=cycler_save_path, attempt_id=attempt_id,
            golden_target_complex=golden_target_complex,
            paste_golden_first_round=paste_golden_first_round)

        # Re-center on the final (cycled) backbone
        logit_center = get_logit_center(pmpnn, key, design, target_aa, layout)

    meta = dict(
        pos_center=pos_center,
        target_aa=target_aa,
        logit_center=logit_center,
    )
    return design, meta


def generate_partial_diffusion(
    *,
    template: DesignData,
    start_steps: int,
    salad_params,
    salad_sampler,
    key,
    config,
    layout: SymmetryLayout,
    ext_centered: np.ndarray,
    pmpnn,
    transform_fn,
    cycler=None,
    use_cycler: bool = True,
    af2_params=None,
    af2_cycler_repeats: int = 5,
    tile_binder_seqs: bool = True,
    save_af2cycler_pdb: bool = False,
    save_cycler_prediction: bool = False,
    cycler_save_path: str = "",
    attempt_pdb_path: str = "",
    attempt_id: str = "0",
    dry_run: bool = False,
    golden_target_complex: np.ndarray = None,
    paste_golden_first_round: bool = True,
) -> tuple[DesignData, dict]:
    """
    Partially diffuse "template" for "start_steps" and return the new backbone + metadata.

    "ext_centered" is the centred salad-layout reference the template is aligned onto.
    It describes the same frame as golden_target_complex, but in salad's atom layout
    ([N, 5 + config.augment_size, 3]) rather than atom14, which is why both are needed.

    Returns
    design : DesignData
    meta   : dict with keys pos_center, target_aa, logit_center, start_steps,
             parent_rmsd and parent_binder_rmsd
    """
    is_target = layout.is_target

    # encode template as salad input: NCACOCB plus augment slots seeded with each residue's CA.
    # Leaving the augment atoms at the origin leads to binders that look more de novo than
    # partially diffused. DesignData.to_salad does both steps.
    # Seeding before the alignment below is equivalent to seeding after it, because index_align
    # applies one rigid transform to every atom slot.
    init_pos = template.to_salad(augment_size=config.augment_size)["pos"]

    N = init_pos.shape[0]
    init_pos = index_align(
        init_pos, ext_centered,
        index=jnp.zeros((N,), dtype=jnp.int32),
        mask=jnp.ones((N,), dtype=jnp.bool_),
        weight=jnp.array(is_target, dtype=jnp.float32))

    binder_idx = np.where(~is_target)[0]
    # find binder COM
    pos_center = init_pos[binder_idx[:layout.binder_monomer_len], 1].mean(axis=0)

    init_data, init_prev = si.data.from_config(
        config,
        num_aa=init_pos.shape[0],
        chain_index=template.chain_index,
        residue_index=template.residue_index,
        cyclic_mask=jnp.zeros_like(template.residue_index, dtype=jnp.bool_),
        init_pos=init_pos)

    init_data["center"] = pos_center
    init_data["is_target"] = is_target
    # mask binder sequences
    init_data["aa_condition"] = jnp.where(is_target, template["aa"], 20)

    design = salad_sampler(salad_params, key(), init_data, init_prev, start_steps=start_steps)
    if isinstance(design, list):
        design = design[0]
    design = data_from_protein(si.data.to_protein(design))

    # note that the attempt PDB contains the pasted target coords too
    if attempt_pdb_path:
        design.save_pdb(attempt_pdb_path)

    if dry_run:
        return design, {}

    target_aa = jnp.where(
        is_target,
        aas.translate(init_data["aa_condition"], aas.AF2_CODE, aas.PMPNN_CODE),
        20)

    logit_center = get_logit_center(pmpnn, key, design, target_aa, layout)

    if use_cycler and cycler is not None:
        design = run_cycler(
            design, target_aa, logit_center, layout,
            pmpnn=pmpnn, transform_fn=transform_fn, key=key,
            cycler=cycler, af2_params=af2_params,
            af2_cycler_repeats=af2_cycler_repeats,
            tile_binder_seqs=tile_binder_seqs,
            save_af2cycler_pdb=save_af2cycler_pdb,
            save_cycler_prediction=save_cycler_prediction,
            cycler_save_path=cycler_save_path, attempt_id=attempt_id,
            golden_target_complex=golden_target_complex,
            paste_golden_first_round=paste_golden_first_round)

        # Re-center on the final (cycled) backbone
        logit_center = get_logit_center(pmpnn, key, design, target_aa, layout)
        
    # RMSD of the cycled new design against the template - how "new" is the structure
    parent_rmsd = RMSD()(design, template, weight=is_target)
    parent_binder_rmsd = RMSD()(design, template, weight=is_target, eval_mask=~is_target)

    meta = dict(
        pos_center=pos_center,
        target_aa=target_aa,
        logit_center=logit_center,
        start_steps=start_steps,
        parent_rmsd=parent_rmsd,
        parent_binder_rmsd=parent_binder_rmsd,
    )
    return design, meta


##############################################################################
# 6. AF2 PREDICTION AND METRICS
##############################################################################

def check_af2_template(mode):
    # brief check that AF2 template is given a valid option before starting salad etc etc
    if mode not in ("golden_coords", "pmpnn_result"):
        raise ValueError(f"AF2_template must be 'golden_coords' or 'pmpnn_result', got '{mode}'.")


def predict_complex(res: DesignData, layout: SymmetryLayout, *,
                    af2, af2_params_1, af2_params_2, key,
                    golden_target_coords, af2_template_mode, num_chains):
    """Run both AF2 models on the full symmetric complex. Returns (af_result_1, af_result_2)."""
    if af2_template_mode == "golden_coords":
        # use the golden target coords as af2 template
        template = make_golden_template(res, golden_target_coords, layout.is_target)
    else:
        # use the pmpnn design as the af2 template (introduces some target drift)
        template = res

    af_input = (AFInput.from_data(res)
                .add_template(template, where=layout.is_target)
                .block_diagonal(num_sequences=num_chains))

    return af2(af2_params_1, key(), af_input), af2(af2_params_2, key(), af_input)


def contact_mask_from_af(af_result, is_target: np.ndarray, dist_threshold_angstrom: float):
    """
    Distance-restricted interface mask for distr-ipae, covers "close" target residues (CA within dist_threshold_angstrom of any
    binder CA) and all binder residues. Returns contact_mask, contact_sum for calc_distr_ipae and extract_af2_metrics.
    """
    is_binder = ~is_target
    coords = af_result.atom4[:, 1, :] # (N, 3) CA
    dmat = jnp.sqrt(jnp.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1))
    d2binder = dmat[is_binder, :].min(axis=0) # (N,)
    close_tgt = is_target & (d2binder < dist_threshold_angstrom)
    cmask     = ((is_binder[:, None] & close_tgt[None, :]) |
                 (close_tgt[:, None] & is_binder[None, :]))
    return cmask, cmask.sum()


def calc_distr_ipae(af_res, is_target: np.ndarray,
                    dist_threshold_angstrom: float) -> float:
    """
    Distance-restricted interface pAE = ipAE across binders and close target residues. Returns 1.0 if no target residue is
    within the threshold of the binder, i.e. the binder flew off. Same as dist-rest_i_pAE_global in extract_af2_metrics.
    """
    cmask, csum = contact_mask_from_af(af_res, is_target, dist_threshold_angstrom)
    if csum > 0:
        return float((af_res.pae * cmask).sum() / csum)
    return 1.0


def calc_interface_ipae(af_res, is_target: np.ndarray) -> float:
    """
    Interface pAE over ALL cross-chain (target <-> binder) pairs, no distance threshold.
    Extra calculation because AFResult natively calculates ipae over all chains (including target complex.)
    """
    is_binder = ~is_target
    interface_mask = ((is_binder[:, None] & is_target[None, :]) |
                      (is_target[:, None] & is_binder[None, :]))
    return float((af_res.pae * interface_mask).sum() / jnp.maximum(interface_mask.sum(), 1))


def calc_plddts(af_res, is_target: np.ndarray) -> tuple[float, float]:
    plddt_all    = float(af_res.plddt.mean())
    is_binder    = ~is_target
    plddt_binder = float(
        (af_res.plddt * is_binder).sum() / max(int(is_binder.sum()), 1))
    return plddt_all, plddt_binder


def calc_af2_rmsds(af_res, design, is_target: np.ndarray) -> dict:
    """
    RMSDs of the AF2 prediction against the design.

    AF2_RMSD        : whole complex, aligned on the whole complex
    AF2_target_RMSD : target only, aligned on the target
    AF2_binder_RMSD : binder, aligned based on the TARGET, so this also measures binder PLACEMENT. This is what the AF2 gates use.
    """

    is_binder = ~is_target
    ref   = design["atom_positions"]
    index = design["batch_index"]
    mask  = design["mask"]

    def rmsd(aligned_pos, reference_pos):
        return float(jnp.sqrt(((aligned_pos[:, 1] - reference_pos[:, 1]) ** 2).sum(axis=-1).mean()))

    aligned = index_align(af_res.atom4, ref, index, mask=mask, weight=is_target)

    return {
        "AF2_RMSD":        rmsd(aligned, ref),
        "AF2_target_RMSD": rmsd(aligned[is_target], ref[is_target]),
        "AF2_binder_RMSD": rmsd(aligned[is_binder], ref[is_binder]),
    }


def extract_af2_metrics(
    af_result,
    design,
    is_target: np.ndarray,
    dist_threshold_angstrom: float,
) -> dict:

    result = {}
    is_binder = ~is_target
    pair_is_binder = is_binder[:, None] * is_binder[None, :]

    contact_mask, contact_sum = contact_mask_from_af(af_result, is_target, dist_threshold_angstrom)

    # pLDDT
    plddt_all, plddt_binder = calc_plddts(af_result, is_target)
    result["pLDDT"] = plddt_all
    result["Binder_pLDDT"] = plddt_binder

    # pTM / ipTM
    result["pTM"]   = float(af_result.ptm)
    result["i_pTM"] = float(af_result.iptm)
    result["Binder_pTM"] = float(
        ((pair_is_binder * af_result.ptm_matrix(is_binder.sum()))
         .sum(axis=1) / jnp.maximum(pair_is_binder.sum(), 1)).max(axis=0))

    # pAE
    result["pAE"] = float(af_result.pae.mean())
    result["Binder_pAE"] = float(
        (af_result.pae * pair_is_binder).sum() /
        jnp.maximum(pair_is_binder.sum(), 1))

    # i_pAE (all target chains vs. all binder chains, no distance cut)
    result["i_pAE"] = calc_interface_ipae(af_result, is_target)

    # distance-restricted i_pAE (all close target residues + all binder residues)
    result["dist-rest_i_pAE_global"] = calc_distr_ipae(af_result, is_target, dist_threshold_angstrom)

    # RMSDs of the AF2 prediction vs the design
    result.update(calc_af2_rmsds(af_result, design, is_target))

    return result


def collect_af2_metrics(af_results, design, is_target, dist_threshold) -> dict:
    """
    Build the "1_", "2_" and "Average_" prefixed AF2 metric dict. Uses same prefixes as BindCraftRosettaOnly so rows stay compatible.
    """
    result = {}
    for i, res in enumerate(af_results, 1):
        m = extract_af2_metrics(res, design, is_target, dist_threshold)
        for k, v in m.items():
            if k.startswith("_") or "AAs" in k:
                continue
            result[f"{i}_{k}"] = v
            avg_key = f"Average_{k}"
            result[avg_key] = result.get(avg_key, 0) + v / len(af_results)
    return result


def metric_columns(names, prefix=""):
    """Expand metric names into the "Average_", "1_" and "2_" prefixed CSV columns.
    "prefix" is used for the dual-chain columns ("dual_1_pLDDT" and so on)."""
    return [f"{prefix}{i}_{name}" for i in ("Average", "1", "2") for name in names]


def af2_complex_gate(metrics, ipae_threshold, rmsd_threshold=None):
    """
    AF2 full-complex gate: BOTH models must be below the distance-restricted ipAE
    threshold (and, if a rmsd_threshold is given, below the binder RMSD threshold).

    rmsd_threshold=None skips the binder RMSD check (e.g. for evolution pipelines).
    """
    ipae_fail = (metrics["1_dist-rest_i_pAE_global"] >= ipae_threshold or
                 metrics["2_dist-rest_i_pAE_global"] >= ipae_threshold)
    if rmsd_threshold is None:
        return not ipae_fail
    rmsd_fail = (metrics["1_AF2_binder_RMSD"] > rmsd_threshold or
                 metrics["2_AF2_binder_RMSD"] > rmsd_threshold)
    return not (ipae_fail or rmsd_fail)


def hotspot_proximity(af_res, is_target, hotspot_target_mask):
    """
    Minimum distance between any hotspot CA and any binder CA in the AF2 prediction.
    """
    af2_ca     = np.array(af_res.atom4[:, 1, :])
    hotspot_ca = af2_ca[hotspot_target_mask]
    binder_ca  = af2_ca[~np.asarray(is_target)]
    if hotspot_ca.size == 0 or binder_ca.size == 0:
        return np.inf
    dists = np.linalg.norm(hotspot_ca[:, None, :] - binder_ca[None, :, :], axis=-1)
    return float(dists.min())


##############################################################################
# 7. GOLDEN TARGET HELPERS
##############################################################################

def make_golden_template(reference: DesignData,
                         golden_coords: np.ndarray,
                         is_target: np.ndarray) -> DesignData:
    """
    Copy of "reference" (a DesignData, e.g. the pmpnn output) with the target coords replaced with the "golden target coords".
    Binder rows are left as-is: add_template(..., where=is_target) ignores them.
    """
    ref_pos = np.asarray(reference["atom_positions"])
    if ref_pos.shape[0] != golden_coords.shape[0]:
        raise ValueError(
            f"golden template row mismatch: {ref_pos.shape} vs {golden_coords.shape}")
    n_slots = min(ref_pos.shape[1], golden_coords.shape[1])
    tmpl = ref_pos.copy()
    tmpl[is_target, :n_slots] = golden_coords[is_target, :n_slots]
    if ref_pos.shape[1] > n_slots:
        tmpl[is_target, n_slots:] = 0.0
    return reference.update(atom_positions=jnp.asarray(tmpl))


def align_to_golden(design: DesignData,
                    golden_coords: np.ndarray,
                    is_target: np.ndarray) -> DesignData:
    # align "design" to the "golden target" frame with weight=is_target
    pos = jnp.asarray(design["atom_positions"])
    N = pos.shape[0]
    ref = jnp.asarray(golden_coords[:, :pos.shape[1]])
    aligned = index_align(
        pos, ref,
        index=jnp.zeros((N,), dtype=jnp.int32),
        mask=jnp.ones((N,), dtype=jnp.bool_),
        weight=jnp.array(is_target, dtype=jnp.float32))
    return design.update(atom_positions=aligned)


def paste_golden_target(design: DesignData,
                        golden_coords: np.ndarray,
                        is_target: np.ndarray) -> DesignData:
    """
    Align "design" to the "golden target" frame, then overwrite the TARGET rows with the
    exact golden coordinates (and a matching atom_mask). Binder rows are aligned but not copy-pasted from the goldenr ref.
    """
    design = align_to_golden(design, golden_coords, is_target)

    pos = np.asarray(design["atom_positions"]).copy()
    n_slots = min(pos.shape[1], golden_coords.shape[1])
    gold = golden_coords[:, :n_slots]

    pos[is_target, :n_slots] = gold[is_target]
    # golden target is atom_14. if DesignData has more atom slots (e.g. salad arrays, 5 + config.augment_size), zero the extra atom coords and mask them off
    if pos.shape[1] > n_slots:
        pos[is_target, n_slots:] = 0.0

    # golden_coords carries no mask: absent atoms are encoded as the zero vector
    # (unset atom14 slots, stripped sidechains of bottom-mutated GLY, binder padding).
    # The 1E-6 tolerance matters because centring/rotation may turn zeros into ~1e-8 float noise.
    gold_present = (np.abs(gold) > 1e-6).any(axis=-1)
    mask = np.asarray(design["atom_mask"]).copy()
    mask[is_target, :n_slots] = gold_present[is_target]
    if mask.shape[1] > n_slots:
        mask[is_target, n_slots:] = False

    return design.update(atom_positions=jnp.asarray(pos), atom_mask=jnp.asarray(mask))


def apply_bottom_mutation_to_data(design: DesignData,
                                  is_target: np.ndarray,
                                  is_bottom_zone: np.ndarray) -> DesignData:
    """
    Apply the target bottom mutation (-> GLY, sidechains stripped) directly to a DesignData, e.g. a partial-diffusion template.
    is_bottom_zone : bool array over the TARGET residues as returned by perform_bottom_mutation), in the same residue order as the target rows of "design".
    """
    # np.where(is_target)[0] gives row positions in the array, and is_bottom_zone is a boolean over target rows in array order
    # therefore a mismatch in residue index numbers is not a problem as long as target residues are in the same order overall
    target_idx = np.where(is_target)[0]
    if len(target_idx) != len(is_bottom_zone):
        raise ValueError(
            f"bottom-zone/target length mismatch: {len(is_bottom_zone)} vs {len(target_idx)}")
    mutate_idx = target_idx[np.asarray(is_bottom_zone)]
    if mutate_idx.size == 0:
        return design

    aa = np.asarray(design["aa"]).copy()
    pos = np.asarray(design["atom_positions"]).copy()
    mask = np.asarray(design["atom_mask"]).copy()

    n_changed = int((aa[mutate_idx] != 7).sum())
    if n_changed:
        print(f"  [bottom mutation] {n_changed}/{len(mutate_idx)} target residues were not yet GLY and were mutated.")

    # set to GLY (AF2 index 7), drop sidechain coords (keep ncacocb) and set atom mask of dropped coords to False
    aa[mutate_idx] = 7
    pos[mutate_idx, 4:] = 0.0
    mask[mutate_idx, 4:] = False

    return design.update(aa=jnp.asarray(aa),
                         atom_positions=jnp.asarray(pos),
                         atom_mask=jnp.asarray(mask))


##############################################################################
# 8. OUTPUT DIRECTORIES AND PDB SAVING
##############################################################################

def setup_output_dirs(out_path, extra=()):
    """
    Create the standard output directories:
      attempts            raw backbone structures generated by the diffusion model
      success             successful designs that pass all filters
      fail                designs that were evaluated but failed the AF2 gate
      relaxed             intermediate structures after Rosetta's fastrelax
      cycles              refined structures after af2 cycling
      af2complex_success  full-complex af2 predictions that passed the AF2 gate
    """
    for d in ("attempts", "success", "fail", "relaxed", "cycles", "af2complex_success") + tuple(extra):
        os.makedirs(f"{out_path}/{d}/", exist_ok=True)


def save_af2_pdb(af_res, design_name, gate_pass, save_fail_pdb, out_path):
    """
    AF2 prediction saving logic:
      "all"                -> gate passes to af2complex_success/, gate failures to fail/
      "af2complex_success" -> gate passes only, to af2complex_success/
      "none"               -> nothing
    """
    if save_fail_pdb == "all":
        sub = "af2complex_success" if gate_pass else "fail"
    elif save_fail_pdb == "af2complex_success":
        if not gate_pass:
            return
        sub = "af2complex_success"
    else:
        return
    af_res.save_pdb(f"{out_path}/{sub}/{design_name}.pdb")


def copy_relaxed_to_success(out_path, design_name):
    """Copy the relaxed model 1 of a fully successful design into success/."""
    relaxed_src = f"{out_path}/relaxed/{design_name}_model_1.pdb"
    if os.path.exists(relaxed_src):
        shutil.copyfile(relaxed_src, f"{out_path}/success/{design_name}.pdb")
