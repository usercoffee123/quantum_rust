OPENQASM 3.0;
include "stdgates.inc";
qubit[28] q;

// Two rounds of MaxCut QAOA on a cycle. CX-RZ-CX implements RZZ.
h q;
cx q[0:2:26], q[1:2:27];
rz(-0.64) q[1:2:27];
cx q[0:2:26], q[1:2:27];
cx q[1:2:25], q[2:2:26];
rz(-0.64) q[2:2:26];
cx q[1:2:25], q[2:2:26];
cx q[27], q[0];
rz(-0.64) q[0];
cx q[27], q[0];
rx(0.52) q;
cx q[0:2:26], q[1:2:27];
rz(-0.39) q[1:2:27];
cx q[0:2:26], q[1:2:27];
cx q[1:2:25], q[2:2:26];
rz(-0.39) q[2:2:26];
cx q[1:2:25], q[2:2:26];
cx q[27], q[0];
rz(-0.39) q[0];
cx q[27], q[0];
rx(0.81) q;
