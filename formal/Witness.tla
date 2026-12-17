----------------------------- MODULE Witness ----------------------------
EXTENDS Naturals, FiniteSets, TLC
P == 1..4
H == 1..3
Q == {s \in SUBSET P : Cardinality(s)=3}
\* Ignore additional acceptances and extra entries, which can only grow unions.
\* The two observations of sender 4 may disagree arbitrarily.
(* --algorithm CheckWitness
variables u = {}, v = {};
begin
Collect:
  with a \in Q, b \in Q, honest \in [H -> Q], left \in Q, right \in Q do
    u := UNION {IF i=4 THEN left ELSE honest[i] : i \in a};
    v := UNION {IF i=4 THEN right ELSE honest[i] : i \in b};
  end with;
Check:
  assert Cardinality(u \cap v) >= 3;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "e8c172d7" /\ chksum(tla) = "1ab307c3")
VARIABLES u, v, pc

vars == << u, v, pc >>

Init == (* Global variables *)
        /\ u = {}
        /\ v = {}
        /\ pc = "Collect"

Collect == /\ pc = "Collect"
           /\ \E a \in Q:
                \E b \in Q:
                  \E honest \in [H -> Q]:
                    \E left \in Q:
                      \E right \in Q:
                        /\ u' = UNION {IF i=4 THEN left ELSE honest[i] : i \in a}
                        /\ v' = UNION {IF i=4 THEN right ELSE honest[i] : i \in b}
           /\ pc' = "Check"

Check == /\ pc = "Check"
         /\ Assert(Cardinality(u \cap v) >= 3,
                   "Failure of assertion at line 17, column 3.")
         /\ pc' = "Done"
         /\ UNCHANGED << u, v >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Collect \/ Check
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION
==========================================================================
