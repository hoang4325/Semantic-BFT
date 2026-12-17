--------------------------- MODULE Anchored --------------------------
EXTENDS Integers, FiniteSets, TLC
\* n=4, f=1. A rooted path with four edges. Faulty sender 4.
H == 1..3
P == 1..4
V == 0..4
Q == {s \in SUBSET P : Cardinality(s)>=3}
Hull(S) == {z \in V : (\E a \in S : a<=z) /\ (\E b \in S : b>=z)}
Vals(m,s) == {m[i] : i \in s}
Safe(m,s) == {z \in V : /\ Cardinality({i \in s : m[i]<=z})>=2
                       /\ Cardinality({i \in s : m[i]>=z})>=2}
Min(s) == CHOOSE a \in s : \A b \in s : a<=b
Max(s) == CHOOSE a \in s : \A b \in s : a>=b
D(s) == Max(s)-Min(s)
Center(s) == (Max(s)+Min(s)) \div 2
Plus(m,b) == [i \in P |-> IF i=4 THEN b ELSE m[i]]
VARIABLES x, y, r
vars == <<x,y,r>>
\* Symmetric honest inputs up to initial permutation
Init == /\ x \in [H -> V] /\ x[1]<=x[2] /\ x[2]<=x[3]
        /\ y=x /\ r=0
Local(i) == UNION {Hull(Safe(Plus(x,b),q) \cup {x[i]}) : b \in V,q \in Q}
Refine == /\ r=0 /\ r'=1 /\ UNCHANGED x
          /\ \E a \in Local(1), b \in Local(2), c \in Local(3) : y' = <<a,b,c>>
\* The common honest witness for each pair gives >=3 shared IDs.
\* With four IDs all admitted sets thus contain a common quorum.
Round == /\ r \in 1..2 /\ r'=r+1 /\ UNCHANGED x
         /\ \E b \in V, q \in Q :
             LET m == Plus(y,b)
                 out == {Center(Safe(m,s)) : s \in {q,P}}
             IN y' \in [H -> out]
Next == Refine \/ Round
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Valid == Vals(y,H) \subseteq Hull(Vals(x,H))
Bound == r<=1 \/ D(Vals(y,H)) <= (IF r=2 THEN 2 ELSE 1)
Done == <>(r=3)
======================================================================
