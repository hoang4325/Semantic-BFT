------------------------- MODULE Broadcast --------------------------
EXTENDS Naturals, FiniteSets
CONSTANT HonestSource
H == 1..3
V == {1,2}
VARIABLES echo, ready, delivered
vars == <<echo,ready,delivered>>
Zero == [i \in H |-> 0]
Init == echo=Zero /\ ready=Zero /\ delivered=Zero
Count(m,v) == Cardinality({i \in H : m[i]=v})
\* Arbitrary Byzantine contribution of up to one, independently per guard.
Echo(i,v) == /\ echo[i]=0 /\ (~HonestSource \/ v=1)
             /\ echo'=[echo EXCEPT ![i]=v] /\ UNCHANGED <<ready,delivered>>
Ready(i,v,b) == /\ ready[i]=0
                /\ (Count(echo,v)+b>=3 \/ Count(ready,v)+b>=2)
                /\ ready'=[ready EXCEPT ![i]=v] /\ UNCHANGED <<echo,delivered>>
Deliver(i,v,b) == /\ delivered[i]=0 /\ Count(ready,v)+b>=3
                  /\ delivered'=[delivered EXCEPT ![i]=v] /\ UNCHANGED <<echo,ready>>
Next == \E i \in H, v \in V : Echo(i,v) \/ Ready(i,v,1) \/ Deliver(i,v,1)
Fair == \A i \in H, v \in V :
          /\ WF_vars(Ready(i,v,0)) /\ WF_vars(Deliver(i,v,0))
          /\ (HonestSource => WF_vars(Echo(i,1)))
Spec == Init /\ [][Next]_vars /\ Fair
Consistent == Cardinality({delivered[i] : i \in H} \ {0})<=1
Integrity == HonestSource => \A i \in H : delivered[i] # 2
Totality == \A v \in V : (\E i \in H : delivered[i]=v) ~> (\A i \in H : delivered[i]=v)
Validity == HonestSource => <>(\A i \in H : delivered[i]=1)
=====================================================================
