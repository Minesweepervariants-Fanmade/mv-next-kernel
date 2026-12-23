% A layout is input, not a choice left to a solver looking for a counterexample.
#defined slot/1.
#defined value/2.
#defined answer/1.
#defined unsupported/3.
#project answer/1.
{ active(S) } :- slot(S).
:- active(S), #count { V : value(S,V) } != 1.
