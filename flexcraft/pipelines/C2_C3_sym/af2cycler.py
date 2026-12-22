import jax
import jax.numpy as jnp
from flexcraft.data.data import DesignData
from flexcraft.utils.rng import Keygen
from flexcraft.structure.af import AFResult, AFInput
import flexcraft.sequence.aa_codes as aas
from flexcraft.sequence.sample import tie_logits
from salad.modules.utils.geometry import index_align

def symmetrize_data(values, num_subunits, best_idx=0, rotation_fn=None, rot_angle=0.0, is_coord=False):
    """
    Replicates the 'best' subunit's data across all other symmetric subunits.
    - values: The array to symmetrize (logits, alpha, or positions) - important that this is JUST the binder
    - num_subunits: C2=2, C3=3
    - rotation_fn: function from main script to rotate coordinates.
    - is_coord: Boolean, set to True if processing 3D coordinates.
    Rotation/coordinates are no longer used for binder design because AF2 output with symmetric input is also symmetric,
    but kept in place for now in case I revert this.
    """

    reshaped = values.reshape(num_subunits, -1, *values.shape[1:])
    # extract the data from the "best" subunit
    prototype = reshaped[best_idx]

    if not is_coord:
        # For logits, alpha, noise: copy and paste the best binder's values
        return jnp.tile(prototype, (num_subunits, *([1] * (values.ndim - 1))))
    
    else:
        # for coordinates: rotate the best binder back to the canonical (binder 1) frame
        inv_angle = -best_idx * rot_angle
        canonical_prototype = rotation_fn(prototype, inv_angle)
        
        # reconstruct the full symmetric set from this prototype
        results = []
        for i in range(num_subunits):
            results.append(rotation_fn(canonical_prototype, i * rot_angle))
            
        return jnp.concatenate(results, axis=0)

def af_cycler(af_model, mpnn_model, is_target, 
              num_subunits=1, rotation_fn=None, rot_angle=0.0, confidence=None, fix_template=False, fix_target_coords=False, tie_index=None, tie_weights=None):
    """
    Args:
    - confidence: confidence function to prescribe amount of noise added to the recycled sequence.
    - fix_template: fix the template sequence of all residues not in the cycle_mask.
    - fix_target_coords: fix the template positions of all residues not in cycle_mask.
    - tie_index, tie_weights: ProteinMPNN sequence ties of the calling script.
    """
    if confidence is None:
        confidence = contact_confidence

    def cycle(af_params, key: Keygen, data: DesignData, cycle_mask=None): 

        if cycle_mask is None:
            cycle_mask = jnp.ones_like(data["batch_index"], dtype=jnp.bool_)
            
        # set up af2 input
        template_aa = jnp.zeros_like(data["aa"])
        if fix_template:
            template_aa = jnp.where(cycle_mask, template_aa, data["aa"]) #jnp.where(condition, if_true, if_false) -> mask the residues of the binder, keep the target
        
        af_input: AFInput = (
            AFInput.from_data(data)
            .add_template(data.update(aa=template_aa))
            .add_guess(data)
            .add_pos(data)
        )

        af_result: AFResult = af_model(af_params, key(), af_input)

        # align prediction to reference (weight=is_target)
        prediction = af_result.to_data()
        prediction_pos = prediction["atom_positions"]
        N = prediction_pos.shape[0]
        align_mask = data["mask"]
        align_weight = jnp.array(is_target, dtype=jnp.float32)
        prediction_pos = index_align(
            prediction_pos, data["atom_positions"], 
            index=jnp.zeros((N,), dtype=jnp.int32),
            mask=align_mask, weight=align_weight)
        prediction = prediction.update(atom_positions=prediction_pos)

        alpha = confidence(af_result)
        # get best binder by contact probability with the target
        best_idx, contact_score = get_best_binder_by_contact(af_result, is_target, num_subunits)
        # copy and paste the confidence, noise, pmpnn logits of the "best" binder to others
        sym_alpha = symmetrize_data(alpha[cycle_mask], num_subunits, best_idx)
        alpha = alpha.at[cycle_mask].set(sym_alpha)

        # pmpnn logits
        mpnn_input = prediction.update(aa=aas.translate(prediction["aa"], aas.AF2_CODE, aas.PMPNN_CODE))
        mpnn_input = mpnn_input.drop_aa(where=cycle_mask)
        if tie_index is not None:
            mpnn_input = mpnn_input.update(tie_index=tie_index, tie_weights=tie_weights)

        mpnn_result = mpnn_model(key(), mpnn_input)
        logits = mpnn_result["logits"] 
        # if desired, tie the logits across binder copies (makes logit symmetrizing redundant)
        logits = tie_logits(logits, mpnn_input)

        logits = aas.translate_onehot(logits, aas.PMPNN_CODE, aas.AF2_CODE)
        logits -= logits.mean(axis=0)
        logits = logits[:, :20]
        if num_subunits > 1: 
            sym_logits = symmetrize_data(logits[cycle_mask], num_subunits, best_idx)
            logits = logits.at[cycle_mask].set(sym_logits)

        # noise
        full_noise = jax.random.gumbel(key(), logits.shape)
        sym_noise = symmetrize_data(full_noise[cycle_mask], num_subunits, best_idx)
        full_noise = full_noise.at[cycle_mask].set(sym_noise)
        
        ### sequence update ###
        start_aa = jax.nn.one_hot(data["aa"], 20, axis=-1)
        update_logits = alpha[:, None] * logits + (1 - alpha)[:, None] * full_noise
        new_aa = jnp.argmax(start_aa + update_logits, axis=-1)

        if fix_target_coords:
            update = data.update(
                aa=jnp.where(cycle_mask, new_aa, data["aa"]),
                atom_positions=jnp.where(
                    cycle_mask[:, None, None],
                    prediction_pos,
                    data["atom_positions"]),
                atom_mask=prediction["atom_mask"].at[:, 6:].set(False)) #unchanged
        else:
            update = data.update(
            aa=jnp.where(cycle_mask, new_aa, data["aa"]),
            atom_positions=prediction_pos, # updated: we want the aligned positions
            atom_mask=prediction["atom_mask"].at[:, 6:].set(False))
            
        return update, prediction, contact_score
    return cycle

def contact_confidence(af_result: AFResult):
    '''
    Calculates the the mean of the two highest long-range contact probability scores per residue. 
    '''
    p_contact = af_result.contact_probability()
    resi = af_result.inputs["residue_index"]
    distance = abs(resi[:, None] - resi[None, :]) # absolute values of SEQUENCE distances between residues -> we only want to look at AA contact probabilities that are not local
    pair_mask = distance > 9
    p_contact = jnp.where(pair_mask, p_contact, 0.0) # contact probabilities for amino acid pairs that are at least 9 AA away from each other in the primary sequence
    score = jnp.sort(p_contact, axis=1)[:, -2:].mean(axis=1) # pick the two highest contact probabilities and get the mean value
    return score

def get_best_binder_by_contact(af_result: AFResult, is_target, num_subunits):
    '''
    Identifies the binder subunit with the highest total contact probability with the target.
    '''
    p_contact = af_result.contact_probability() # Shape: (N, N)
    is_binder = ~is_target
    
    # Slice matrix to get only binder x target residue pairs, shape: (total binder length, target length)
    interface_p = p_contact[is_binder, :][:, is_target]
    
    # reshape to separate the binder subunits, shape: (num_subunits, monomer_len, target_len)
    target_len = interface_p.shape[1]
    reshaped_interface = interface_p.reshape(num_subunits, -1, target_len)
    
    # calculate the score per binder as the sum of contact probabilities with the target
    subunit_scores = reshaped_interface.sum(axis=(1, 2))
    
    # return the index of the binder with the best score
    best_idx = jnp.argmax(subunit_scores)
    
    return best_idx, subunit_scores[best_idx]

def get_best_binder_by_RMSD(prediction_pos, cycle_mask, data, num_subunits):
    '''
    Identifies the binder subunit with the lowest RMSD compared to reference data (initial design).
    '''
    binder_pos = prediction_pos[cycle_mask]
    ref_binder_pos = data["atom_positions"][cycle_mask]
        
    # reshape to calculate RMSD per subunit
    reshaped_actual = binder_pos.reshape(num_subunits, -1, 14, 3)
    reshaped_ref = ref_binder_pos.reshape(num_subunits, -1, 14, 3)
        
    rmsds = []
    for i in range(num_subunits):
        diff = reshaped_actual[i, :, 1] - reshaped_ref[i, :, 1]
        rmsds.append(jnp.sqrt(jnp.mean(jnp.sum(diff**2, axis=-1))))
        
    best_idx = jnp.argmin(jnp.array(rmsds))
    return best_idx