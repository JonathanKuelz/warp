# Changes with respect to the original warp repository

## General

- `warp.sim` no longer shows a deprecation warning on import.

## New features and options

- Mesh-vs-plane contacts can be limited to the K deepest vertices of each mesh.
- A new pressure-field contact law for mesh vertex contacts. If active, the contact force between a mesh and
  another shape is weighted by the area a mesh vertex "covers" on its mesh. It also acts "at a distance", i.e., it is
  a smooth function over the signed distance between vertex and shape. This results in a normal force that is
  differentiable w.r.t. the signed distance (up to `rigid_contact_margin`) AND does (approximately) not depend on how
  fine a mesh is. Friction is evaluated on the contact surface, so a rolling body doesn't feel an artificial rolling
  resistance.
- `SemiImplicitIntegrator(detach_contact_geometry=True)` changes the gradients of the default contact law, but not its
  forces: If active, there are no gradients for the penetration depth and the contact normal. A contact point the only
  gets the gradient of where the force acts, and only along the contact normal. The intuition behind: A gradient along
  the penetration depth is an artifact from the penalty model used here. Gradients orthogonal to the normal only change
  mesh parameterization, but not the shape itself.
- `ModelBuilder` stores/keeps `shape_density` (one entry per shape) and `body_armature` (one entry per body), also
  when builders are combined with `add_builder`. Originally, they were used to compute mass and inertia and then thrown
  away.

## Gradient fixes

- Took the Featherstone integrator from rewarped. The mass matrix and its helpers (M, J, P, H, L) and the other values
  of a step are now stored as attributes of the states, not of the integrator. This means that we no longer overwrite
  them each step, so gradients flow correctly through a rollout. Values that depend only on the model, such as the
  spatial inertia, are stored on the model (`model.fs_*`).
- Featherstone: the gradient of `body_q`, which each step computes twice (in `eval_fk` and `eval_rigid_fk`), is no
  longer added to `joint_q` twice.

## Bugfixes

- The backward pass of the Euler contact kernel no longer adds the contact forces to `body_f` again (once more with the
  default contact law, twice more with the pressure-field law). The gradients were correct.
- `Model.gravity` and `Model.up_vector` are `np.float32` arrays. (the dtype argument was just wrong before)
- Featherstone: `update_mass_matrix_every` counts steps along "the chain of states", no longer calls to `simulate`. The
  previous implementation didn't work for a new rollout on new states, even with the same model.
- Adapt the Featherstone integrator to simulate each articulation in a frame centered at its root body, not at the world
  origin. In world coordinates, the mass matrix loses float32 precision far from the origin (the Cholesky decomposition
  fails beyond about 250 m). `State.joint_qd` keeps its meaning, but an armature on a floating base now acts about the
  root body.
