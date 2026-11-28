# Changes with respect to the original warp repository

- `warp.sim` no longer shows a deprecation warning on import.
- `Model.gravity` and `Model.up_vector` are `np.float32` arrays. (the dtype argument was just wrong before)
- Took the Featherstone integrator from rewarped. The mass matrix and its helpers (M, J, P, H, L) and the other values
  of a step are now stored as attributes of the states, not of the integrator. This means that we no longer override
  them each step, and gradients for those can flow correctly through a rollout are correct. Values that depend only on
  the model, such as the spatial inertia, are stored on the model (`model.fs_*`).
- Featherstone: `update_mass_matrix_every` counts steps along "the chain of states", no longer calls to `simulate`. The
  previous implementation didn't work for multiple rollouts with different models.
- Featherstone: the gradient of `body_q`, which each step computes twice (in `eval_fk` and `eval_rigid_fk`), is no
  longer added to `joint_q` twice.
- `ModelBuilder` stores/keeps `shape_density` (one entry per shape) and `body_armature` (one entry per body), also
  when builders are combined with `add_builder`. Originally, they were used to compute mass and inertia and then thrown
  away.
- New option: Mesh-vs-plane contacts can be limited to the K deepest vertices of each mesh.
- New option: a pressure-field contact law for mesh vertex contacts, set by `ModelBuilder.contact_smoothing` and
  `ModelBuilder.contact_area_ref` (off if either is 0, the default). Each vertex pushes with a force that is smooth in
  its distance and weighted by its area, so the total force does not depend on how fine the mesh is.
