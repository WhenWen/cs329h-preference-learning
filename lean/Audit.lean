import PreferenceLearning
import Lean.Util.CollectAxioms

open Lean Elab Command

/- Check every exported proof in the package, including nested namespaces. -/
run_cmd do
  let env ← getEnv
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut count := 0
  for (name, info) in env.constants.toList do
    if `PreferenceLearning |>.isPrefixOf name then
      if info.isTheorem then
        for axiomName in ← collectAxioms name do
          unless allowed.contains axiomName do
            throwError "{name} depends on unexpected axiom {axiomName}"
        count := count + 1
  unless count > 0 do throwError "No preference-learning theorems found"
  logInfo m!"Audited the transitive axiom dependencies of {count} exported theorems."
