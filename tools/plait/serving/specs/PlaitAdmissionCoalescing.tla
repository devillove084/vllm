---- MODULE PlaitAdmissionCoalescing ----
EXTENDS Naturals

CONSTANTS Attempts, SnapshotBound
VARIABLES active, registered, selected, observation, latest

vars == <<active, registered, selected, observation, latest>>
Pending == {r \in Attempts : registered[r] # 0 /\ selected[r] = 0}
Idle == [step |-> "Idle", members |-> {}, epoch |-> 0]

Init ==
    /\ active = 1
    /\ registered = [r \in Attempts |-> 0]
    /\ selected = [r \in Attempts |-> 0]
    /\ observation = Idle
    /\ latest = [members |-> {}, epoch |-> 0]

Activate ==
    /\ active = 1
    /\ active' = 2
    /\ UNCHANGED <<registered, selected, observation, latest>>

Register(r) ==
    /\ registered[r] = 0
    /\ registered' = [registered EXCEPT ![r] = active]
    /\ UNCHANGED <<active, selected, observation, latest>>

\* Under the observation lock, snapshot all registered, unresolved attempts.
BeginObservation ==
    /\ observation = Idle
    /\ observation' = [step |-> "Requested", members |-> Pending, epoch |-> 0]
    /\ UNCHANGED <<active, registered, selected, latest>>

OrderObservation(epoch) ==
    /\ observation.step = "Requested"
    /\ epoch \in {0, active}
    /\ observation' = [observation EXCEPT !.step = "Ordered", !.epoch = epoch]
    /\ UNCHANGED <<active, registered, selected, latest>>

Publish ==
    /\ observation.step = "Ordered"
    /\ observation' = Idle
    /\ latest' = [members |-> IF SnapshotBound THEN observation.members ELSE Pending,
                  epoch |-> observation.epoch]
    /\ UNCHANGED <<active, registered, selected>>

Select(r) ==
    /\ observation = Idle
    /\ r \in Pending \cap latest.members
    /\ latest.epoch # 0
    /\ selected' = [selected EXCEPT ![r] = latest.epoch]
    /\ UNCHANGED <<active, registered, observation, latest>>

Next == Activate \/ BeginObservation \/ Publish
    \/ (\E epoch \in 0..2 : OrderObservation(epoch))
    \/ (\E r \in Attempts : Register(r) \/ Select(r))
Spec == Init /\ [][Next]_vars

FreshAtArrival == \A r \in Attempts :
    selected[r] # 0 => selected[r] >= registered[r]
====
