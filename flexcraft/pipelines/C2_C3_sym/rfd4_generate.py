"""
RFD4 (rfd4fx) backbone generation for the C2/C3 symmetric binder pipelines, replaces evo_common.generate_denovo.
Due to RFD4s flow-matching (vs. salad's diffusion), the symmetry logic is not perfectly preserved: 
- RFD4 native sequences cannot be made symmetric -> choose first binder and tile
- as before, binder copies are rotated on top of each other, averaged and rotated back
Note that two things cannot be implemented in RFD4: 
- per-step target paste: RFD4 conditions the target through cond_coords features, the target cannot be preserved
rigidly during sampling. Instead, we use paste_golden_target to re-set it at the very end of backbone generation. 
target_axis_deviation() records if the generated target drifted a lot. 
- dynamic centering: in RFD4, the binder position comes from the hotspot conditioning. The averaged binder COM is 
just used throughout here. 
"""

import numpy as np
import jax.numpy as jnp
import equinox as eqx

from rfd4fx.flow_matching import RFD4Result, RFD4Sampler, THINKING_HIGH, vf_to_score
from rfd4fx.model import RFD4
from rfd4fx.rfd4_input import RFD4Input

import flexcraft.sequence.aa_codes as aas
from flexcraft.data.data import DesignData

from flexcraft.pipelines.C2_C3_sym.evo_common import (
    AF2_AA_ORDER, SymmetryLayout, get_logit_center, run_cycler, paste_golden_target,
)

# RFD4/AtomWorks residue tokens are AF2 codes shifted by one (0 and 21 are the unknowntoken), matching _RFD4_AA_VOCAB = "X" + AF2_CODE + "X" in flexcraft.pipelines.rfd4.common.
RFD4_AA_OFFSET = 1


##############################################################################
# 1. OPTIONS
##############################################################################

RFD4_OPTIONS = dict(
    rfd4_nsteps=60, # number of Euler integration steps for the flow
    rfd4_score_native_sequence="True", # additionally score the tiled native RFD4 sequence alongside the solmpnn ones
    rfd4_max_axis_deviation=2.0, # discard a backbone if the generated target's symmetry axis drifted further than this (in Angstroms, 0 disables)
)


##############################################################################
# 2. INPUT CONSTRUCTION
##############################################################################

def rfd4_hotspot_spec(spec):
    """
    Translate our hotspot format into RFD4's.
    Ours is comma-separated ("A127,A130"), RFD4's is semicolon-separated and additionally
    allows an atom list ("A45;A47@N,CA,C"), so a comma would be read as an atom separator.
    """
    if spec == "none" or not spec.strip():
        return None
    return ";".join(r.strip() for r in spec.strip().split(","))


def build_rfd4_input(opt, layout: SymmetryLayout):
    """
    Compile the RFD4 input for num_binders de-novo binder chains plus the target motif.

    Cysteines are deliberately NOT forbidden: RFD4 degrades when an amino acid is forbidden
    on a chain that also carries a motif, so no forbid_amino_acids call is made here. The
    solmpnn sequences designed later still exclude C through make_transform_fn().

    Returns the compiled input and the binder token offset.
    """
    target = {"pdb": str(opt.target)}
    hotspot = rfd4_hotspot_spec(opt.hotspots)
    if hotspot is not None:
        target["hotspot"] = hotspot

    # one de-novo chain per binder copy, then the target motif (one RFD4 chain per target chain)
    chains = layout.num_binders * [layout.binder_monomer_len] + [target]
    inp = RFD4Input.from_chains(*chains)
    binder_start = check_rfd4_token_layout(inp, layout)
    return inp, binder_start


def check_rfd4_token_layout(inp: RFD4Input, layout: SymmetryLayout) -> int:
    """
    Verify that the compiled token layout is the one the symmetrization assumes: all real
    tokens in a contiguous prefix, the binder copies first as num_binders chains of
    binder_monomer_len each, the target chains after them.

    from_chains is free to regroup chains, and a layout we guessed wrong would silently
    produce asymmetric designs, so this fails loudly instead. Returns the binder offset.
    """
    if inp.padding_mask is None or inp.chain_iid is None:
        raise ValueError("compiled RFD4Input has no padding_mask/chain_iid to check the layout against.")

    padding = np.asarray(inp.padding_mask[0], dtype=bool)
    n_real = int(padding.sum())
    n_binder = layout.num_binders * layout.binder_monomer_len
    expected = n_binder + layout.target_size
    if n_real != expected:
        raise ValueError(
            f"RFD4 compiled {n_real} real tokens, expected {expected} "
            f"({layout.num_binders} x {layout.binder_monomer_len} binder + {layout.target_size} target). "
            "Check that the target PDB holds exactly the residues parse_target loaded.")
    if not padding[:n_real].all():
        raise ValueError("RFD4 real tokens are not a contiguous prefix of the token axis.")

    # chain run-lengths in token order
    chain_iid = np.asarray(inp.chain_iid[0])[:n_real]
    boundaries = np.flatnonzero(np.diff(chain_iid) != 0) + 1
    run_lengths = np.diff(np.concatenate(([0], boundaries, [n_real])))

    binder_runs = layout.num_binders * [layout.binder_monomer_len]
    if list(run_lengths[:layout.num_binders]) != binder_runs:
        raise ValueError(
            f"unexpected RFD4 token layout: chain run-lengths are {list(run_lengths)}, "
            f"expected the binder copies first as {binder_runs} followed by the target chains. "
            "from_chains regrouped the chains; the symmetrization in make_rfd4_step indexes "
            "the binder block directly and would otherwise symmetrize the wrong tokens.")
    return 0


##############################################################################
# 3. SYMMETRIC DENOISING STEP
##############################################################################

def make_rfd4_step(jax_model: RFD4, rotation, rot_angle, layout: SymmetryLayout, binder_start: int):
    """
    Wrap RFD4's denoising step so the binder copies stay C2/C3 symmetric.

    RFD4Sampler integrates the velocity it reads back off the returned batch, so it is not
    enough to symmetrize the state: x_t, the clean prediction x_pred, and the velocity and
    score derived from them all have to agree, or the very next x_t + dx walks straight back
    out of the symmetric subspace. v and s are therefore recomputed from the symmetrized
    quantities, as both flexcraft's surface_peptides pipeline and rfd4fx's own
    generate_symmetric_c3_jax.py do.

    The flow state is CA only and in nanometres; "rotation" is a pure rotation about the
    target's symmetry axis through the origin, and RFD4 centres the conditioned target atoms
    on the origin, so the axis passes through the origin in this frame too and the rotation
    applies unchanged.
    """
    base_step = jax_model.step()

    num_binders = layout.num_binders
    L = layout.binder_monomer_len
    b0 = binder_start
    b1 = b0 + num_binders * L

    def symmetrize_binders(ca):
        """ca: (n_tokens, 3) CA coordinates in nm. Only the binder block is rewritten."""
        copies = [ca[b0 + i * L: b0 + (i + 1) * L] for i in range(num_binders)]
        coms = [c.mean(axis=0) for c in copies]

        # rotate copy i back onto the frame of copy 0 (copy i sits at i * rot_angle, so the
        # inverse is (num_binders - i) * rot_angle; i = 0 rotates by 0 and is left alone)
        back = [((num_binders - i) % num_binders) * rot_angle for i in range(num_binders)]

        # average the per-copy COMs in copy 0's frame -> where the prototype is placed
        rot_coms = [rotation(coms[i][None, None, :], back[i])[0, 0] for i in range(num_binders)]
        centre = sum(rot_coms) / num_binders

        # centre each copy at the origin, average into the symmetric prototype, place it,
        # then re-expand the prototype into every copy
        proto = sum(rotation(copies[i] - coms[i], back[i]) for i in range(num_binders)) / num_binders
        first = proto + centre[None, :]
        out = [rotation(first, i * rot_angle) for i in range(num_binders)]
        return ca.at[b0:b1].set(jnp.concatenate(out))

    def symmetric_step(model: RFD4, key, data):
        x_t_sym = symmetrize_binders(data.x_t_bb_ca[0])[None]
        data_in = eqx.tree_at(lambda b: b.x_t_bb_ca, data, x_t_sym)

        out = base_step(model, key, data_in)

        x1_sym = symmetrize_binders(out.x_pred[0])[None]
        denom = jnp.maximum(1.0 - data.t_bb_ca[:, None, None], 1e-5)
        v_bb = (x1_sym - x_t_sym) / denom
        s_bb = vf_to_score(x_t_sym, v_bb, data.t_bb_ca)

        return eqx.tree_at(
            lambda b: (b.x_pred, b.v_pred, b.s_pred),
            out,
            (x1_sym, {**out.v_pred, "bb_ca": v_bb}, {**out.s_pred, "bb_ca": s_bb}),
            is_leaf=lambda x: x is None,
        )

    return symmetric_step


##############################################################################
# 4. RESULT -> DesignData
##############################################################################

def target_axis_deviation(atom24_coords, layout: SymmetryLayout, binder_start: int,
                          rotation, rot_angle) -> float:
    """
    How far the generated target is from being symmetric about the axis we symmetrized the
    binders around, as a CA RMSD (in Angstroms) between target chain 1 and the rotated
    target chain 2. RFD4 conditions on the target rather than pinning it, so this is the
    diagnostic for whether the binder's symmetry axis still matches the realized target.
    """
    t0 = binder_start + layout.num_binders * layout.binder_monomer_len
    tm = layout.target_monomer_len
    ca = np.asarray(atom24_coords)[t0:t0 + layout.target_size, 1]
    ca = ca - ca.mean(axis=0)

    first = ca[:tm]
    second = ca[tm:2 * tm]
    rotated = np.asarray(rotation(jnp.asarray(second), rot_angle))
    return float(np.sqrt(((first - rotated) ** 2).sum(axis=-1).mean()))


def rfd4_result_to_design(atom24, layout: SymmetryLayout, binder_start: int,
                          aa_condition, resi, chain) -> tuple[DesignData, str]:
    """
    Turn an RFD4Result into a DesignData in OUR residue order (target first, then the binder
    copies), and read off the native binder sequence.

    Takes the decoded Atom24 of the result. RFD4 emits the binder tokens first and the
    target after them, the opposite of our is_target convention, so the rows are reordered here. The native sequence is taken from
    binder copy 1: the latents are left asymmetric on purpose, which makes the trunk's
    sequence readout degenerate at many positions of the other copies, so copy 1 is the
    representative and its sequence is tiled across the copies.
    """
    coords = np.asarray(atom24.coords)
    mask = np.asarray(atom24.mask)
    restype = np.asarray(atom24.restype)

    n_binder = layout.num_binders * layout.binder_monomer_len
    b0 = binder_start
    t0 = b0 + n_binder

    # native sequence of binder copy 1, tiled across all copies
    copy1 = restype[b0:b0 + layout.binder_monomer_len] - RFD4_AA_OFFSET
    n_undecoded = int(((copy1 < 0) | (copy1 > 19)).sum())
    if n_undecoded:
        # the asymmetric latents make the trunk's sequence readout degenerate at some
        # positions; those fall back to alanine and solmpnn designs over them anyway
        print(f"  WARNING: RFD4 emitted {n_undecoded} undecodable residue(s) in binder copy 1.")
    copy1 = np.clip(copy1, 0, 19).astype(np.int32)
    native_binder_seq = "".join(aas.AF2_CODE[int(i)] for i in copy1)

    # reorder into target-first order
    order = np.concatenate([
        np.arange(t0, t0 + layout.target_size),
        np.arange(b0, b0 + n_binder),
    ])
    positions = coords[order]
    atom_mask = mask[order]

    # amino acids: the target is the conditioned sequence, the binders carry the tiled native one
    aa = np.asarray(aa_condition).copy().astype(np.int32)
    aa[layout.target_size:] = np.tile(copy1, layout.num_binders)

    design = DesignData.from_dict(dict(
        aa=aa,
        atom_positions=positions.astype(np.float32),
        atom_mask=atom_mask,
        residue_index=np.asarray(resi, dtype=np.int32),
        chain_index=np.asarray(chain, dtype=np.int32),
        batch_index=np.zeros_like(np.asarray(chain, dtype=np.int32)),
        tie_index=np.arange(aa.shape[0], dtype=np.int32),
        tie_weights=np.ones((aa.shape[0],), dtype=np.float32),
        mask=atom_mask.any(axis=1),
    ))
    return design, native_binder_seq


##############################################################################
# 5. GENERATION
##############################################################################

def generate_rfd4fx(
    *,
    sampler: RFD4Sampler,
    batch,
    key,
    layout: SymmetryLayout,
    binder_start: int,
    rotation,
    rot_angle,
    aa_condition: np.ndarray,
    resi: np.ndarray,
    chain: np.ndarray,
    golden_target_complex: np.ndarray,
    pmpnn,
    transform_fn,
    nsteps: int = 60,
    max_axis_deviation: float = 2.0,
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
    paste_golden_first_round: bool = True,
) -> tuple[DesignData, dict]:
    """
    Generate one C2/C3 symmetric binder backbone with RFD4 and run the af2-cycler if requested.

    Returns
    design : DesignData, in our residue order and in the golden-target frame
    meta   : dict with keys target_aa, logit_center, native_binder_seq, target_axis_deviation
             (empty for a dry run, or when the backbone fails the axis-deviation check)
    """
    is_target = layout.is_target

    rfd4_result: RFD4Result = sampler.sample(
        batch, key=key(), nsteps=nsteps, recycle_schedule=THINKING_HIGH)
    atom24 = rfd4_result.to_atom24()

    design, native_binder_seq = rfd4_result_to_design(
        atom24, layout, binder_start, aa_condition, resi, chain)

    # how far the generated target drifted out of symmetry (see the module docstring)
    axis_deviation = target_axis_deviation(
        atom24.coords, layout, binder_start, rotation, rot_angle)

    # restore the exact target and move the complex into the golden-target frame. salad pastes
    # the target every step, RFD4 cannot, so this single paste at the hand-off takes its place.
    design = paste_golden_target(design, golden_target_complex, is_target)

    if attempt_pdb_path:
        design.save_pdb(attempt_pdb_path)

    if dry_run:
        return design, {}

    if max_axis_deviation > 0 and axis_deviation > max_axis_deviation:
        print(f"  Backbone discarded: generated target symmetry axis deviation "
              f"{axis_deviation:.2f} A > {max_axis_deviation:.2f} A.")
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
        target_aa=target_aa,
        logit_center=logit_center,
        native_binder_seq=native_binder_seq,
        target_axis_deviation=axis_deviation,
    )
    return design, meta


def native_sequence_res(design: DesignData, layout: SymmetryLayout,
                        native_binder_seq: str, aa_condition: np.ndarray):
    """
    Build the scoring input for the native RFD4 binder sequence, tiled across the copies.

    Mirrors what sample_sequence returns, so evaluate_single_full_complex scores it exactly
    like a solmpnn sequence. The target keeps its wild-type sequence: target redesign is a
    ProteinMPNN feature and does not apply to the native readout. Note that the native
    sequence may contain cysteines (they are not forbidden for RFD4), while the solmpnn
    sequences never do.
    """
    full_seq = np.asarray(aa_condition).copy().astype(np.int32)
    binder_aa = np.array([aas.AF2_CODE.index(c) for c in native_binder_seq], dtype=np.int32)
    full_seq[layout.target_size:] = np.tile(binder_aa, layout.num_binders)

    res = design.update(aa=jnp.asarray(full_seq),
                        tie_index=layout.tie_index,
                        tie_weights=layout.tie_weights)

    target_seq = "".join([AF2_AA_ORDER[i] if i < 20 else "X"
                          for i in full_seq[:layout.target_monomer_len]])
    return res, full_seq, target_seq, native_binder_seq
