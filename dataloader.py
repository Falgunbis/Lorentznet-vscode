
import numpy as np
import awkward as ak
import uproot
import vector

vector.register_awkward()


def read_file(
    filepath,
    max_num_particles=128,
    particle_features=None,
    jet_features=None,
    labels=None,
    entry_start=0,
    entry_stop=None
):
    """
    Read a selected range of jets from a JetClass ROOT file.

    entry_start: first jet index
    entry_stop: last jet index (exclusive)

    Returns:
        x_particles: (num_jets, num_features, max_num_particles)
        x_jets:      (num_jets, num_jet_features)
        y:           (num_jets, num_classes)
    """

    if particle_features is None:
        particle_features = [
            'part_pt', 'part_eta', 'part_phi', 'part_energy'
        ]

    if jet_features is None:
        jet_features = [
            'jet_pt', 'jet_eta', 'jet_phi', 'jet_energy'
        ]

    if labels is None:
        labels = [
            'label_QCD', 'label_Hbb', 'label_Hcc', 'label_Hgg',
            'label_H4q', 'label_Hqql', 'label_Zqq',
            'label_Wqq', 'label_Tbqq', 'label_Tbl'
        ]

    # Four-vector branches required for derived features
    p4_branches = [
        'part_px', 'part_py', 'part_pz', 'part_energy'
    ]

    derived_features = ['part_pt', 'part_eta', 'part_phi']

    # Determine which branches must be read
    branches = set(jet_features + labels)

    for feature in particle_features:
        if feature in derived_features:
            branches.update(p4_branches)
        else:
            branches.add(feature)

    # Read only the requested jet range
    with uproot.open(filepath) as root_file:
        tree = root_file['tree']

        table = tree.arrays(
            expressions=list(branches),
            entry_start=entry_start,
            entry_stop=entry_stop,
            library='ak'
        )

    # Construct particle four-vectors
    p4 = vector.zip({
        'px': table['part_px'],
        'py': table['part_py'],
        'pz': table['part_pz'],
        'energy': table['part_energy']
    })

    # Calculate derived kinematic features
    table['part_pt'] = p4.pt
    table['part_eta'] = p4.eta
    table['part_phi'] = p4.phi

    # Pad or truncate particles to a fixed number
    def pad_particles(array, max_particles):
        array = ak.fill_none(
            ak.pad_none(array, max_particles, clip=True),
            0
        )
        return ak.values_astype(array, np.float32)

    x_particles = np.stack([
        ak.to_numpy(pad_particles(table[name], max_num_particles))
        for name in particle_features
    ], axis=1)

    x_jets = np.stack([
        ak.to_numpy(table[name]).astype(np.float32)
        for name in jet_features
    ], axis=1)

    y = np.stack([
        ak.to_numpy(table[name]).astype(np.int64)
        for name in labels
    ], axis=1)

    return x_particles, x_jets, y
