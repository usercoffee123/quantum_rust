OPENQASM 3.0;
include "stdgates.inc";
qubit[8] q;

// Two rounds of MaxCut QAOA on a cycle. CX-RZ-CX implements RZZ.
h q;
cx q[0:2:6], q[1:2:7];
rz(-0.64) q[1:2:7];
cx q[0:2:6], q[1:2:7];
cx q[1:2:5], q[2:2:6];
rz(-0.64) q[2:2:6];
cx q[1:2:5], q[2:2:6];
cx q[7], q[0];
rz(-0.64) q[0];
cx q[7], q[0];
rx(0.52) q;
cx q[0:2:6], q[1:2:7];
rz(-0.39) q[1:2:7];
cx q[0:2:6], q[1:2:7];
cx q[1:2:5], q[2:2:6];
rz(-0.39) q[2:2:6];
cx q[1:2:5], q[2:2:6];
cx q[7], q[0];
rz(-0.39) q[0];
cx q[7], q[0];
rx(0.81) q;
