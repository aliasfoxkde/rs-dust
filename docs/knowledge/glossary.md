# Glossary

- **Draw:** one set of activation perturbations scored by token losses at selected
  sites; distinct from one independent full model evaluation per weight-space ES
  candidate.
- **Population:** in this repository, the number of direct-loss draws per update;
  attention-internal and head draws are additional (see `Recipe` and README).
- **Virtual population:** the interpretation that activation noise at each token
  yields many local perturbation members from one forward evaluation.
- **Direct error:** reward-weighted activation noise estimated from the change in
  token loss after perturbation.
- **Local attention credit:** scoring attention-internal perturbations against
  estimated attention-output targets over causal future positions.
- **Reassembly:** conversion of estimated activation errors to parameter updates
  via input/error outer products or embedding scatter-add.
- **End-to-end speedup:** wall-clock improvement for the complete training task
  under a stated quality and compute protocol.
