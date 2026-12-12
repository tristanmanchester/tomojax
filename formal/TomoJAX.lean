import TomoJAX.Projector
import TomoJAX.Bounds
import TomoJAX.Slabs
import TomoJAX.Majorizer
import TomoJAX.Alignment
import TomoJAX.Steps
import Lean.Util.CollectAxioms

open TomoJAX

-- Check the transitive dependencies of each result, including the proof
-- carried by the spline level constructor. Reject sorryAx and new axioms.
run_cmd do
  for result in [``Projector.clipped, ``Bounds.boxed, ``Slabs.covers, ``Majorizer.majorizes,
      ``Alignment.eliminate, ``Alignment.jump,
      ``Alignment.gauge, ``Alignment.join, ``Alignment.root, ``Steps.automatic] do
    for ax in ← Lean.collectAxioms result do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "{result} depends on unexpected axiom {ax}"
