--------------------------- MODULE Drain ---------------------------
EXTENDS Naturals, FiniteSets
\* One correct broadcaster, n=6 f=1, silent fault. Sets compress arrivals.
H == 1..5
VARIABLES echo, ready, delivered, cut
vars == <<echo,ready,delivered,cut>>
Cost(e,r) == 6*(1+Cardinality(e)+Cardinality(r))
Init == /\ echo={} /\ ready={} /\ delivered={} /\ cut=0
Echo(i) == /\ i \notin echo /\ echo'=echo \cup {i}
           /\ UNCHANGED <<ready,delivered,cut>>
Ready(i) == /\ i \notin ready
            /\ (Cardinality(echo)>=4 \/ Cardinality(ready)>=2)
            /\ ready'=ready \cup {i} /\ UNCHANGED <<echo,delivered,cut>>
Deliver(i) == /\ i \notin delivered /\ Cardinality(ready)>=3
              /\ delivered'=delivered \cup {i}
              /\ UNCHANGED <<echo,ready,cut>>
Cut == /\ delivered=H /\ cut=0 /\ cut'=Cost(echo,ready)
       /\ UNCHANGED <<echo,ready,delivered>>
Next == Cut \/ \E i \in H : Echo(i) \/ Ready(i) \/ Deliver(i)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Budget == /\ cut<=Cost(echo,ready) /\ Cost(echo,ready)<=66
          /\ (delivered#{} => Cardinality(echo)>=4)
Drained == cut > 0 /\ echo = H /\ ready = H
Progress == <>Drained
====================================================================
